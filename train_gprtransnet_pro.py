import argparse
import json
import os
import random
import socket
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

import tomo_dataset as dataset
from models import GPRTransNetPro
from reconstruction_losses import EpsReconstructionLoss


SOURCE_ROOT = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1"
DATA_ROOT = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9"
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "gprtransnet_pro_paths.json")


def load_path_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


PATH_CONFIG = load_path_config()
DEFAULT_TRAIN_ROOT = PATH_CONFIG.get("train_root", f"{DATA_ROOT}/train")
DEFAULT_VALID_ROOT = PATH_CONFIG.get("valid_root", f"{DATA_ROOT}/valid")


def parse_args():
    parser = argparse.ArgumentParser(description="Train the GPRTransNet-Pro baseline.")
    parser.add_argument("--train-root", default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--valid-root", default=DEFAULT_VALID_ROOT)
    parser.add_argument("--train-case-filter", default="")
    parser.add_argument("--valid-case-filter", default="")
    parser.add_argument("--output-root", default="runs/gprtransnet_pro")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--teacher-forcing-ratio", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--max-valid-steps", type=int, default=0)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def describe_shapes(observe, geology):
    return {
        "observe": list(observe.shape),
        "geology": list(geology.shape),
        "num_ascans": int(observe.shape[2]),
        "scan_length": int(observe.shape[3]),
        "output_depth": int(geology.shape[2]),
        "label_width": int(geology.shape[3]),
    }


def _first_item(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return value[0] if value else ""
    return value


def validate_alignment(observe, geology, observe_paths=None, geology_paths=None):
    num_ascans = int(observe.shape[2])
    label_width = int(geology.shape[3])
    if num_ascans == label_width:
        return "aligned"

    raise ValueError(
        "E_obs A-scan count must match model1 label columns: "
        f"observe_path='{_first_item(observe_paths)}', "
        f"geology_path='{_first_item(geology_paths)}', "
        f"E_obs shape={tuple(observe.shape)}, label shape={tuple(geology.shape)}"
    )


def check_alignment(shape_info, observe_paths=None, geology_paths=None):
    num_ascans = shape_info["num_ascans"]
    label_width = shape_info["label_width"]
    if num_ascans == label_width:
        return "aligned"

    raise ValueError(
        "E_obs A-scan count must match model1 label columns: "
        f"observe_path='{_first_item(observe_paths)}', "
        f"geology_path='{_first_item(geology_paths)}', "
        f"E_obs shape={shape_info['observe']}, label shape={shape_info['geology']}"
    )


def make_loader(root, case_filter, flip, batch_size, num_workers, shuffle):
    ds = dataset.DatasetFolder(
        root,
        flip=flip,
        norm=True,
        case_filter_file=case_filter or None,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def run_epoch(loader, model, criterion, optimizer, device, teacher_forcing_ratio, max_steps=0):
    is_train = optimizer is not None
    model.train(is_train)
    totals = {
        "loss_total": 0.0,
        "loss_eps": 0.0,
        "loss_eps_mse": 0.0,
        "loss_eps_msssim": 0.0,
    }
    total_count = 0

    for step, (observe, geology, *_rest) in enumerate(loader):
        observe_paths = _rest[0] if len(_rest) > 0 else None
        geology_paths = _rest[1] if len(_rest) > 1 else None
        validate_alignment(observe, geology, observe_paths, geology_paths)

        observe = observe.to(device)
        geology = geology.to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
            pred = model(
                observe,
                target=geology,
                teacher_forcing_ratio=teacher_forcing_ratio,
                max_decode_steps=geology.shape[-1],
            )
            losses = criterion(pred, geology)
            loss = losses["loss_eps"]
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                pred = model(
                    observe,
                    target=None,
                    teacher_forcing_ratio=0.0,
                    max_decode_steps=geology.shape[-1],
                )
                losses = criterion(pred, geology)
                loss = losses["loss_eps"]

        losses["loss_total"] = loss
        for key in ["loss_total", "loss_eps", "loss_eps_mse", "loss_eps_msssim"]:
            totals[key] += float(losses[key].item()) * observe.size(0)
        total_count += observe.size(0)
        if max_steps and step + 1 >= max_steps:
            break

    return {key: value / max(total_count, 1) for key, value in totals.items()}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    train_loader = make_loader(
        args.train_root,
        args.train_case_filter,
        flip=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
    )
    valid_loader = make_loader(
        args.valid_root,
        args.valid_case_filter,
        flip=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )

    first_observe, first_geology, first_observe_paths, first_geology_paths, *_ = next(iter(train_loader))
    shape_info = describe_shapes(first_observe, first_geology)
    alignment_status = check_alignment(shape_info, first_observe_paths, first_geology_paths)
    print(
        "first_train_sample "
        f"observe_path={_first_item(first_observe_paths)} "
        f"geology_path={_first_item(first_geology_paths)} "
        f"E_obs_shape={list(first_observe[0].shape)} "
        f"label_shape={list(first_geology[0].shape)} "
        f"alignment={alignment_status}"
    )

    model = GPRTransNetPro(
        scan_length=shape_info["scan_length"],
        output_depth=shape_info["output_depth"],
    ).to(device)
    criterion = EpsReconstructionLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + socket.gethostname()
    run_dir = os.path.abspath(os.path.join(args.output_root, run_id))
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "args": vars(args),
                "shape_info": shape_info,
                "alignment_status": alignment_status,
                "model_config": model.config,
                "loss": "loss_eps = MSE(eps_pred, eps_true) + (1 - MSSSIM(eps_pred, eps_true)) on normalized epsilon",
            },
            handle,
            indent=2,
        )

    best_valid = float("inf")
    for epoch in range(args.epochs):
        t0 = time.time()
        train_metrics = run_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            device,
            args.teacher_forcing_ratio,
            max_steps=args.max_train_steps,
        )
        valid_metrics = run_epoch(
            valid_loader,
            model,
            criterion,
            None,
            device,
            0.0,
            max_steps=args.max_valid_steps,
        )
        elapsed = time.time() - t0
        print(
            f"epoch={epoch + 1}/{args.epochs} "
            f"train_total={train_metrics['loss_total']:.8f} "
            f"valid_total={valid_metrics['loss_total']:.8f} "
            f"train_eps={train_metrics['loss_eps']:.8f} "
            f"valid_eps={valid_metrics['loss_eps']:.8f} "
            f"train_mse={train_metrics['loss_eps_mse']:.8f} "
            f"valid_mse={valid_metrics['loss_eps_mse']:.8f} "
            f"train_msssim={train_metrics['loss_eps_msssim']:.8f} "
            f"valid_msssim={valid_metrics['loss_eps_msssim']:.8f} "
            f"time={elapsed:.1f}s"
        )
        checkpoint = {
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": model.config,
            "shape_info": shape_info,
            "alignment_status": alignment_status,
        }
        torch.save(checkpoint, os.path.join(run_dir, "last_checkpoint.pth.tar"))
        if valid_metrics["loss_total"] < best_valid:
            best_valid = valid_metrics["loss_total"]
            torch.save(checkpoint, os.path.join(run_dir, "best_mse_checkpoint.pth.tar"))

    print(f"saved run to {run_dir}")


if __name__ == "__main__":
    main()
