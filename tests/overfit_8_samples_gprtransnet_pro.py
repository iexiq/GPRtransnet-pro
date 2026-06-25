import argparse
import csv
import json
import os
import random
import socket
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import tomo_dataset as dataset
from models import GPRTransNetPro


SOURCE_ROOT = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1"
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "gprtransnet_pro_paths.json")
MIN_EPS = 0.0
MAX_EPS = 17.0


def load_path_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args():
    parser = argparse.ArgumentParser(description="Overfit GPRTransNet-Pro on exactly 8 fixed samples.")
    parser.add_argument(
        "--data-root",
        default="",
        help="DatasetFolder root override. If omitted, configs/gprtransnet_pro_paths.json train_root is used.",
    )
    parser.add_argument("--case-filter", default="")
    parser.add_argument("--output-root", default="runs/gprtransnet_pro_overfit8")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--teacher-forcing-ratio", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-interval", type=int, default=50)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def denorm_eps(eps_norm):
    return eps_norm * (MAX_EPS - MIN_EPS) + MIN_EPS


def load_fixed_8_samples(dataset_root, case_filter):
    if not os.path.isdir(dataset_root):
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    data_dir = os.path.join(dataset_root, "data")
    model_dir = os.path.join(dataset_root, "model")
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Observe data directory not found: {data_dir}")
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Geology label directory not found: {model_dir}")

    ds = dataset.DatasetFolder(
        dataset_root,
        flip=False,
        norm=True,
        case_filter_file=case_filter or None,
    )
    if len(ds) < 8:
        raise RuntimeError(f"Need at least 8 samples, found {len(ds)} in {dataset_root}")

    samples = [ds[index] for index in range(8)]
    observe = torch.stack([sample[0] for sample in samples], dim=0)
    geology = torch.stack([sample[1] for sample in samples], dim=0)
    observe_paths = [sample[2] for sample in samples]
    geology_paths = [sample[3] for sample in samples]
    return observe, geology, observe_paths, geology_paths


def save_eps_image(array_norm, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    array_eps = denorm_eps(array_norm)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(array_eps, aspect="auto", origin="upper", cmap="viridis", vmin=MIN_EPS, vmax=MAX_EPS)
    ax.set_title(title)
    ax.set_xlabel("column")
    ax.set_ylabel("depth")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="epsilon")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_comparison(pred_norm, label_norm, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred_eps = denorm_eps(pred_norm)
    label_eps = denorm_eps(label_norm)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, array, title in [
        (axes[0], pred_eps, "prediction"),
        (axes[1], label_eps, "label"),
    ]:
        im = ax.imshow(array, aspect="auto", origin="upper", cmap="viridis", vmin=MIN_EPS, vmax=MAX_EPS)
        ax.set_title(title)
        ax.set_xlabel("column")
    axes[0].set_ylabel("depth")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.046, pad=0.04, label="epsilon")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate(model, observe, geology, criterion, decoder_steps):
    model.eval()
    with torch.inference_mode():
        pred_tf = model(
            observe,
            target=geology,
            teacher_forcing_ratio=1.0,
            max_decode_steps=decoder_steps,
        )
        tf_mse = criterion(pred_tf, geology).item()
        pred_ar = model(
            observe,
            target=None,
            teacher_forcing_ratio=0.0,
            max_decode_steps=decoder_steps,
        )
        ar_mse = criterion(pred_ar, geology).item()
    return tf_mse, ar_mse, pred_tf, pred_ar


def main():
    args = parse_args()
    if args.epochs > 1000:
        raise ValueError("--epochs must be <= 1000 for this bounded overfit check")

    path_config = load_path_config()
    dataset_root = args.data_root or path_config["train_root"]
    set_seed(args.seed)
    device = torch.device(args.device)

    print(f"dataset_root={dataset_root}")
    observe_cpu, geology_cpu, observe_paths, geology_paths = load_fixed_8_samples(
        dataset_root,
        args.case_filter,
    )
    observe = observe_cpu.to(device)
    geology = geology_cpu.to(device)
    decoder_steps = int(geology.shape[-1])

    model = GPRTransNetPro(
        scan_length=observe.shape[-1],
        output_depth=geology.shape[2],
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + socket.gethostname()
    run_dir = os.path.abspath(os.path.join(args.output_root, run_id))
    os.makedirs(run_dir, exist_ok=True)

    best = {
        "epoch": 0,
        "teacher_forcing_mse": float("inf"),
        "autoregressive_mse": float("inf"),
        "pred_ar": None,
    }
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = model(
            observe,
            target=geology,
            teacher_forcing_ratio=args.teacher_forcing_ratio,
            max_decode_steps=decoder_steps,
        )
        loss = criterion(pred, geology)
        loss.backward()
        optimizer.step()

        tf_mse, ar_mse, _pred_tf, pred_ar = evaluate(
            model,
            observe,
            geology,
            criterion,
            decoder_steps,
        )
        row = {
            "epoch": epoch,
            "teacher_forcing_mse": tf_mse,
            "autoregressive_mse": ar_mse,
            "train_update_mse": float(loss.item()),
        }
        history.append(row)

        if ar_mse < best["autoregressive_mse"]:
            best = {
                "epoch": epoch,
                "teacher_forcing_mse": tf_mse,
                "autoregressive_mse": ar_mse,
                "pred_ar": pred_ar.detach().cpu(),
            }

        if epoch == 1 or epoch == args.epochs or (args.log_interval and epoch % args.log_interval == 0):
            print(
                f"epoch={epoch}/{args.epochs} "
                f"teacher_forcing_mse={tf_mse:.8f} autoregressive_mse={ar_mse:.8f}"
            )

    history_path = os.path.join(run_dir, "history.csv")
    with open(history_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "teacher_forcing_mse", "autoregressive_mse", "train_update_mse"],
        )
        writer.writeheader()
        writer.writerows(history)

    label_cpu = geology.detach().cpu()
    best_pred_cpu = best["pred_ar"]
    pred_image = os.path.join(run_dir, "best_prediction_sample0.png")
    label_image = os.path.join(run_dir, "label_sample0.png")
    comparison_image = os.path.join(run_dir, "best_prediction_vs_label_sample0.png")
    save_eps_image(best_pred_cpu[0, 0].numpy(), pred_image, "best autoregressive prediction sample 0")
    save_eps_image(label_cpu[0, 0].numpy(), label_image, "label sample 0")
    save_comparison(best_pred_cpu[0, 0].numpy(), label_cpu[0, 0].numpy(), comparison_image)

    summary = {
        "data_root": path_config.get("data_root", ""),
        "dataset_root": dataset_root,
        "num_samples": 8,
        "observe_shape": list(observe_cpu.shape),
        "geology_shape": list(geology_cpu.shape),
        "decoder_steps": decoder_steps,
        "epochs": args.epochs,
        "best_epoch_by_autoregressive_mse": best["epoch"],
        "best_teacher_forcing_mse": best["teacher_forcing_mse"],
        "best_autoregressive_mse": best["autoregressive_mse"],
        "history_csv": history_path,
        "prediction_image": pred_image,
        "label_image": label_image,
        "comparison_image": comparison_image,
        "checkpoint_written": False,
        "observe_paths": observe_paths,
        "geology_paths": geology_paths,
        "elapsed_seconds": time.time() - t0,
    }
    summary_path = os.path.join(run_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        "overfit8_result "
        f"best_epoch={best['epoch']} "
        f"teacher_forcing_mse={best['teacher_forcing_mse']:.8f} "
        f"autoregressive_mse={best['autoregressive_mse']:.8f} "
        f"run_dir={run_dir}"
    )
    print(f"prediction_image={pred_image}")
    print(f"label_image={label_image}")
    print(f"comparison_image={comparison_image}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
