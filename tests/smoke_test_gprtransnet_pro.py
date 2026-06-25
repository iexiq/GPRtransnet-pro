import argparse
import json
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import tomo_dataset as dataset
from models import GPRTransNetPro


SOURCE_ROOT = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1"
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "gprtransnet_pro_paths.json")
TRAIN_CASE_FILTER = os.path.join(PROJECT_ROOT, "configs/train_cases_smoke.txt")


def load_path_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke test GPRTransNet-Pro.")
    parser.add_argument(
        "--data-root",
        default="",
        help="DatasetFolder root override. If omitted, configs/gprtransnet_pro_paths.json train_root is used.",
    )
    return parser.parse_args()


def shape_text(tensor):
    return "x".join(str(v) for v in tensor.shape)


def main():
    args = parse_args()
    path_config = load_path_config()
    dataset_root = args.data_root or path_config["train_root"]

    torch.manual_seed(666)
    criterion = nn.MSELoss()

    random_model = GPRTransNetPro(scan_length=1200, output_depth=90)
    random_observe = torch.randn(2, 1, 99, 1200)
    random_target = torch.rand(2, 1, 90, 100)
    random_pred = random_model(
        random_observe,
        target=random_target,
        teacher_forcing_ratio=0.5,
        max_decode_steps=random_target.shape[-1],
    )
    assert tuple(random_pred.shape) == tuple(random_target.shape)
    print(f"random_forward observe={shape_text(random_observe)} pred={shape_text(random_pred)} ok")

    print(f"dataset_root={dataset_root}")
    print(f"case_filter={TRAIN_CASE_FILTER}")
    ds = dataset.DatasetFolder(
        dataset_root,
        flip=False,
        norm=True,
        case_filter_file=TRAIN_CASE_FILTER,
    )
    print(f"dataset_size={len(ds)}")
    if len(ds) == 0:
        raise RuntimeError(
            "Smoke dataset is empty. Check that configs/train_cases_smoke.txt "
            "matches the first-level directories under dataset_root/data."
        )
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0, drop_last=False)
    observe, geology, *_ = next(iter(loader))
    print(f"real_batch observe={shape_text(observe)} geology={shape_text(geology)}")
    if observe.shape[2] != geology.shape[3]:
        raise ValueError(
            "E_obs A-scan count must match model1 label columns: "
            f"E_obs shape={tuple(observe.shape)}, label shape={tuple(geology.shape)}"
        )

    model = GPRTransNetPro(scan_length=observe.shape[-1], output_depth=geology.shape[2])
    pred = model(
        observe,
        target=geology,
        teacher_forcing_ratio=0.5,
        max_decode_steps=geology.shape[-1],
    )
    loss = criterion(pred, geology)
    loss.backward()
    grad_norm = model.wave_embedding[0].weight.grad.norm().item()
    assert tuple(pred.shape) == tuple(geology.shape)
    assert grad_norm > 0
    print(
        f"real_forward_backward pred={shape_text(pred)} "
        f"loss={loss.item():.8f} wave_embedding_grad_norm={grad_norm:.8f} ok"
    )


if __name__ == "__main__":
    main()
