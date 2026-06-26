import argparse
import json
import os

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from inference_outputs import (
    build_inference_output_dir,
    build_summary,
    case_sample_paths,
    ensure_output_tree,
    metrics_file_paths,
    sample_identity,
    save_overview_figure,
    write_csv,
    write_summary_files,
)
import tomo_dataset as dataset
from models import GPRTransNetPro


SOURCE_ROOT = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1"
DATA_ROOT = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9"
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "gprtransnet_pro_paths.json")


def load_path_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


PATH_CONFIG = load_path_config()
DEFAULT_VALID_ROOT = PATH_CONFIG.get("valid_root", f"{DATA_ROOT}/valid")
DEFAULT_TEST_ROOT = PATH_CONFIG.get("test_root", DEFAULT_VALID_ROOT)
MIN_EPS = 0.0
MAX_EPS = 17.0
MIN_OBS = -0.06
MAX_OBS = 0.02
METRICS_FIELDNAMES = [
    "index",
    "case_name",
    "sample_id",
    "data_path",
    "label_path",
    "predict_mat_path",
    "truth_mat_path",
    "figure_path",
    "mse",
    "pred_shape",
]
FAILED_FIELDNAMES = ["index", "case_name", "sample_id", "data_path", "expected_label_path", "error"]


class ObserveOnlyDataset(Dataset):
    """Inference dataset that never requires model1/geology labels."""

    def __init__(self, root, norm=True):
        self.root = root
        self.norm = norm
        self.obs_names = self._get_observe_paths(os.path.join(root, "data"))
        if not self.obs_names:
            raise RuntimeError(f"No .mat observe files found under {os.path.join(root, 'data')}")

    def _get_observe_paths(self, path):
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Observe data directory not found: {path}")
        data_list = [
            os.path.join(path, name)
            for name in sorted(os.listdir(path))
            if dataset.is_mat_file(name)
        ]
        groups = [
            name
            for name in sorted(os.listdir(path))
            if os.path.isdir(os.path.join(path, name))
        ]
        for group in groups:
            group_path = os.path.join(path, group)
            data_list.extend(
                os.path.join(group_path, name)
                for name in sorted(os.listdir(group_path))
                if dataset.is_mat_file(name)
            )
        return data_list

    def _load_observe(self, observe_path):
        mat_data = dataset.mat_loader(observe_path)
        if mat_data is None or "E_obs" not in mat_data:
            raise RuntimeError(f"Cannot find E_obs in observe file: {observe_path}")

        observe = torch.from_numpy(mat_data["E_obs"]).float()
        if observe.shape[0] == 1200 and observe.shape[1] == 99:
            observe = observe.transpose(0, 1)
        elif observe.shape[0] == 99 and observe.shape[1] == 1200:
            pass
        else:
            raise ValueError(f"Unexpected E_obs shape: {observe.shape}")

        observe = observe.unsqueeze(0)
        if self.norm:
            observe = 2 * (observe - MIN_OBS) / (MAX_OBS - MIN_OBS) - 1
        return observe

    def __getitem__(self, index):
        observe_path = self.obs_names[index]
        return self._load_observe(observe_path), observe_path

    def __len__(self):
        return len(self.obs_names)


def parse_args():
    parser = argparse.ArgumentParser(description="Run GPRTransNet-Pro baseline inference.")
    parser.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output-dir", default="predictions/gprtransnet_pro")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--decoder-steps",
        type=int,
        default=0,
        help="Autoregressive output columns. Default 0 decodes one column per input A-scan.",
    )
    parser.add_argument(
        "--with-labels",
        action="store_true",
        help="Also load model1 labels for MSE reporting. Labels are not passed to model forward.",
    )
    parser.add_argument(
        "--save-mat",
        nargs="?",
        const=1,
        default=1,
        type=int,
        choices=[0, 1],
        help="Save per-sample .mat files. Default 1; use --save-mat 0 to disable.",
    )
    parser.add_argument("--save-figures", type=int, default=20, help="Save overview PNG figures for first N successful samples.")
    parser.add_argument("--save-images", dest="save_figures", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def denorm_eps(eps_norm):
    return eps_norm * (MAX_EPS - MIN_EPS) + MIN_EPS


def load_bscan(observe_path):
    mat_data = dataset.mat_loader(observe_path)
    if mat_data is None or "E_obs" not in mat_data:
        raise RuntimeError(f"Cannot find E_obs in observe file: {observe_path}")
    bscan = np.asarray(mat_data["E_obs"], dtype=np.float32)
    if bscan.shape[0] == 1200 and bscan.shape[1] == 99:
        bscan = bscan.T
    return bscan


def expected_label_path(observe_path):
    observe_path = str(observe_path)
    replacements = (
        ("/data/", "/model/"),
        ("\\data\\", "\\model\\"),
    )
    for marker, replacement in replacements:
        if marker in observe_path:
            return observe_path.replace(marker, replacement, 1)

    parts = os.path.normpath(observe_path).split(os.sep)
    if "data" not in parts:
        raise ValueError(f"Cannot infer model1 label path from observe path: {observe_path}")
    data_index = parts.index("data")
    parts[data_index] = "model"
    return os.path.join(*parts)


def load_geology_label(label_path):
    if not os.path.exists(label_path):
        raise FileNotFoundError(f"model1 label file not found: {label_path}")
    mat_data = dataset.mat_loader(label_path)
    if mat_data is None or "model1" not in mat_data:
        raise RuntimeError(f"Cannot find model1 in label file: {label_path}")
    geology = torch.from_numpy(mat_data["model1"])[10:-10, 11:110].unsqueeze(0).float()
    geology = (geology - MIN_EPS) / (MAX_EPS - MIN_EPS)
    return geology


def update_decoder_steps_record(current, value):
    value = int(value)
    if current is None:
        return value
    if current == value:
        return current
    return "mixed"


def main():
    args = parse_args()
    device = torch.device(args.device)
    output_dir = build_inference_output_dir(args.output_dir, args.ckpt, args.test_root)
    os.makedirs(output_dir, exist_ok=True)
    output_paths = metrics_file_paths(output_dir)
    ensure_output_tree(output_paths)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = GPRTransNetPro(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    ds = ObserveOnlyDataset(args.test_root, norm=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    rows = []
    failed_rows = []
    mse_values = []
    decoder_steps_record = None
    seen_count = 0
    with torch.no_grad():
        for step, batch in enumerate(loader):
            observe, observe_paths = batch
            observe_paths = list(observe_paths)
            batch_size = observe.size(0)
            batch_start = seen_count
            seen_count += batch_size

            if args.with_labels:
                valid_indices = []
                valid_observe_paths = []
                valid_geology_paths = []
                valid_global_indices = []
                labels = []
                for local_idx, observe_path in enumerate(observe_paths):
                    global_idx = batch_start + local_idx
                    label_path = ""
                    try:
                        label_path = expected_label_path(observe_path)
                        label = load_geology_label(label_path)
                        if observe[local_idx].shape[1] != label.shape[2]:
                            raise ValueError(
                                "E_obs A-scan count must match model1 label columns: "
                                f"E_obs shape={tuple(observe[local_idx].shape)}, "
                                f"label shape={tuple(label.shape)}"
                            )
                    except Exception as exc:
                        case_name, sample_id = sample_identity(global_idx, observe_path)
                        failed_rows.append(
                            {
                                "index": global_idx,
                                "case_name": case_name,
                                "sample_id": sample_id,
                                "data_path": observe_path,
                                "expected_label_path": label_path,
                                "error": str(exc),
                            }
                        )
                        continue
                    valid_indices.append(local_idx)
                    valid_observe_paths.append(observe_path)
                    valid_geology_paths.append(label_path)
                    valid_global_indices.append(global_idx)
                    labels.append(label)

                if not valid_indices:
                    continue
                observe = observe[valid_indices]
                observe_paths = valid_observe_paths
                geology_paths = valid_geology_paths
                global_indices = valid_global_indices
                geology = torch.stack(labels, dim=0).to(device)
            else:
                geology = None
                geology_paths = [""] * observe.size(0)
                global_indices = list(range(batch_start, batch_start + batch_size))

            observe = observe.to(device)
            decode_steps = int(args.decoder_steps) if args.decoder_steps > 0 else int(observe.shape[2])
            decoder_steps_record = update_decoder_steps_record(decoder_steps_record, decode_steps)
            pred = model(
                observe,
                target=None,
                teacher_forcing_ratio=0.0,
                max_decode_steps=decode_steps,
            )
            if geology is not None:
                if tuple(pred.shape) != tuple(geology.shape):
                    for idx, observe_path in enumerate(observe_paths):
                        case_name, sample_id = sample_identity(global_indices[idx], observe_path)
                        failed_rows.append(
                            {
                                "index": global_indices[idx],
                                "case_name": case_name,
                                "sample_id": sample_id,
                                "data_path": observe_path,
                                "expected_label_path": geology_paths[idx],
                                "error": (
                                    f"Prediction shape {tuple(pred[idx].shape)} does not match "
                                    f"geology shape {tuple(geology[idx].shape)}"
                                ),
                            }
                        )
                    continue
                sample_mse = ((pred - geology) ** 2).mean(dim=(1, 2, 3))
                mse_batch = [float(value.item()) for value in sample_mse]
                true_eps_np = denorm_eps(geology).cpu().numpy()
            else:
                mse_batch = [None] * observe.size(0)
                true_eps_np = None

            pred_np = pred.cpu().numpy()
            pred_eps_np = denorm_eps(pred).cpu().numpy()

            for idx in range(observe.size(0)):
                case_name, sample_id = sample_identity(global_indices[idx], observe_paths[idx])
                paths = case_sample_paths(output_paths, case_name, sample_id)
                mse_value = mse_batch[idx]
                if mse_value is not None:
                    mse_values.append(mse_value)
                predict_mat_path = ""
                truth_mat_path = ""
                if int(args.save_mat):
                    os.makedirs(paths["predict_case_dir"], exist_ok=True)
                    predict_mat_path = paths["predict_mat_path"]
                    predict_payload = {
                        "pred_eps": np.asarray(pred_eps_np[idx, 0]),
                        "mse": np.asarray([] if mse_value is None else mse_value),
                        "data_path": observe_paths[idx],
                        "label_path": geology_paths[idx],
                        "bscan_path": observe_paths[idx],
                        "pred_shape": np.asarray(pred_np[idx].shape),
                        "test_root": args.test_root,
                        "checkpoint": args.ckpt,
                        "sample_index": int(global_indices[idx]),
                        "case_name": case_name,
                        "sample_id": sample_id,
                    }
                    sio.savemat(predict_mat_path, predict_payload)
                    if true_eps_np is not None:
                        os.makedirs(paths["truth_case_dir"], exist_ok=True)
                        truth_mat_path = paths["truth_mat_path"]
                        sio.savemat(
                            truth_mat_path,
                            {
                                "true_eps": np.asarray(true_eps_np[idx, 0]),
                                "data_path": observe_paths[idx],
                                "label_path": geology_paths[idx],
                                "case_name": case_name,
                                "sample_id": sample_id,
                            },
                        )

                figure_path = ""
                if int(args.save_figures) > 0 and len(rows) < int(args.save_figures):
                    try:
                        bscan = load_bscan(observe_paths[idx])
                    except Exception:
                        bscan = observe[idx, 0].detach().cpu().numpy()
                    save_overview_figure(
                        figure_path=paths["figure_path"],
                        metadata_path=paths["figure_metadata_path"],
                        bscan=bscan,
                        index=global_indices[idx],
                        case_name=case_name,
                        sample_id=sample_id,
                        eps_pred=np.asarray(pred_eps_np[idx, 0]),
                        eps_true=None if true_eps_np is None else np.asarray(true_eps_np[idx, 0]),
                        mse=mse_value,
                    )
                    figure_path = paths["figure_path"]
                rows.append(
                    {
                        "index": global_indices[idx],
                        "case_name": case_name,
                        "sample_id": sample_id,
                        "data_path": observe_paths[idx],
                        "label_path": geology_paths[idx],
                        "predict_mat_path": predict_mat_path,
                        "truth_mat_path": truth_mat_path,
                        "figure_path": figure_path,
                        "mse": mse_value,
                        "pred_shape": list(pred_np[idx].shape),
                    }
                )

    write_csv(output_paths["metrics_per_sample"], METRICS_FIELDNAMES, rows)
    write_csv(output_paths["failed_samples"], FAILED_FIELDNAMES, failed_rows)
    summary = build_summary(
        args,
        output_dir,
        decoder_steps_record,
        mse_values,
        seen_count,
        len(rows),
        len(failed_rows),
    )
    write_summary_files(
        output_paths,
        summary,
        args,
        extra_config={
            "model_config": ckpt.get("model_config", {}),
            "loss_config": {
                "loss_total": "MSE(eps_pred, eps_true) + (1 - MSSSIM(eps_pred, eps_true))",
                "lambda_eps": 1.0,
            },
        },
    )
    print(f"output_dir={output_dir}")
    print(f"summary_metrics.csv={output_paths['summary_csv']}")
    print(f"summary_metrics.json={output_paths['summary_json']}")
    print(
        "mean_mse={} rmse={} num_samples={}".format(
            summary["mean_mse"],
            summary["rmse"],
            summary["num_samples"],
        )
    )

    if args.with_labels and not rows:
        raise RuntimeError(
            f"All labeled inference samples failed. See failed_samples.csv: {output_paths['failed_samples']}"
        )


if __name__ == "__main__":
    main()
