import csv
import json
import math
import os
from datetime import datetime


SUMMARY_FIELDNAMES = [
    "test_root",
    "test_name",
    "checkpoint",
    "checkpoint_run_name",
    "decoder_steps",
    "num_samples",
    "mean_mse",
    "std_mse",
    "median_mse",
    "min_mse",
    "max_mse",
    "rmse",
    "num_failed",
]


def checkpoint_run_name_from_path(ckpt_path):
    parent = os.path.basename(os.path.dirname(str(ckpt_path).rstrip("/\\")))
    return parent or "unknown_checkpoint"


def test_name_from_root(test_root):
    name = os.path.basename(str(test_root).rstrip("/\\"))
    return name or "unknown_test"


def current_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def build_inference_output_dir(base_output_dir, ckpt_path, test_root, timestamp=None):
    timestamp = timestamp or current_timestamp()
    checkpoint_run_name = checkpoint_run_name_from_path(ckpt_path)
    test_name = test_name_from_root(test_root)
    return os.path.join(base_output_dir, checkpoint_run_name, f"{test_name}_{timestamp}")


def metrics_file_paths(output_dir):
    return {
        "metrics_per_sample": os.path.join(output_dir, "metrics_per_sample.csv"),
        "summary_csv": os.path.join(output_dir, "summary_metrics.csv"),
        "summary_json": os.path.join(output_dir, "summary_metrics.json"),
        "failed_samples": os.path.join(output_dir, "failed_samples.csv"),
    }


def _clean_csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def write_csv(path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _clean_csv_value(row.get(key)) for key in fieldnames})


def mse_statistics(values):
    finite = []
    for value in values:
        if value is None:
            continue
        value = float(value)
        if math.isfinite(value):
            finite.append(value)

    if not finite:
        return {
            "mean_mse": None,
            "std_mse": None,
            "median_mse": None,
            "min_mse": None,
            "max_mse": None,
            "rmse": None,
        }

    finite = sorted(finite)
    count = len(finite)
    mean_mse = sum(finite) / count
    variance = sum((value - mean_mse) ** 2 for value in finite) / count
    middle = count // 2
    if count % 2:
        median_mse = finite[middle]
    else:
        median_mse = (finite[middle - 1] + finite[middle]) / 2.0
    return {
        "mean_mse": mean_mse,
        "std_mse": math.sqrt(variance),
        "median_mse": median_mse,
        "min_mse": finite[0],
        "max_mse": finite[-1],
        "rmse": math.sqrt(mean_mse),
    }


def build_summary(args, decoder_steps, mse_values, num_samples, num_failed):
    summary = {
        "test_root": args.test_root,
        "test_name": test_name_from_root(args.test_root),
        "checkpoint": args.ckpt,
        "checkpoint_run_name": checkpoint_run_name_from_path(args.ckpt),
        "decoder_steps": decoder_steps,
        "num_samples": int(num_samples),
        "num_failed": int(num_failed),
    }
    summary.update(mse_statistics(mse_values))
    return summary


def write_summary_files(paths, summary, args, extra_config=None):
    write_csv(paths["summary_csv"], SUMMARY_FIELDNAMES, [summary])
    payload = {
        "summary": summary,
        "inference_args": vars(args),
    }
    if extra_config:
        payload.update(extra_config)
    with open(paths["summary_json"], "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
