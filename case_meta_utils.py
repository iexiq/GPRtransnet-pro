import math
import os
from pathlib import Path

import numpy as np
import scipy.io as sio


REQUIRED_K_META_FIELDS = ["w", "Gs", "rho_w", "rho_dmax", "eps_w", "eps_s"]


def _to_python_scalar(value):
    arr = np.array(value)
    if arr.size != 1:
        raise ValueError(f"Expected scalar value, got shape {arr.shape}")
    return arr.squeeze().item()


def load_mat_meta(mat_path):
    mat = sio.loadmat(mat_path, verify_compressed_data_integrity=False)
    if "meta" not in mat:
        raise KeyError(f"'meta' not found in {mat_path}")

    meta = mat["meta"][0, 0]
    meta_dict = {}
    for field in meta.dtype.names:
        field_value = meta[field]
        arr = np.array(field_value)
        if arr.size == 1:
            meta_dict[field] = _to_python_scalar(arr)
        else:
            meta_dict[field] = arr
    return meta_dict


def compute_k_from_meta(meta_dict):
    missing = [field for field in REQUIRED_K_META_FIELDS if field not in meta_dict]
    if missing:
        raise KeyError(f"Missing required meta fields: {missing}")

    w = float(meta_dict["w"])
    gs = float(meta_dict["Gs"])
    rho_w = float(meta_dict["rho_w"])
    rho_dmax = float(meta_dict["rho_dmax"])
    eps_w = float(meta_dict["eps_w"])
    eps_s = float(meta_dict["eps_s"])

    denominator = rho_dmax * (
        w * gs * (math.sqrt(eps_w) - 1.0) + (math.sqrt(eps_s) - 1.0)
    )
    if abs(denominator) < 1e-12:
        raise ZeroDivisionError("Denominator is too small when computing K from meta.")

    return 100.0 * gs * rho_w / denominator


def extract_optional_shape(meta_dict):
    for key in ["shape", "shape_type", "target_shape", "anomaly_shape"]:
        if key in meta_dict:
            value = meta_dict[key]
            if isinstance(value, np.ndarray):
                return str(value.tolist())
            return str(value)
    return ""


def list_case_directories(dataset_root):
    data_root = Path(dataset_root) / "data"
    if not data_root.exists():
        raise FileNotFoundError(f"data root not found: {data_root}")
    return sorted([p for p in data_root.iterdir() if p.is_dir()])


def get_case_files(case_dir):
    return sorted([p for p in case_dir.iterdir() if p.suffix.lower() == ".mat"])


def load_case_metadata(dataset_root, case_id):
    case_dir = Path(dataset_root) / "data" / case_id
    case_files = get_case_files(case_dir)
    if not case_files:
        raise FileNotFoundError(f"No .mat files found under {case_dir}")

    meta = load_mat_meta(str(case_files[0]))
    k_true = compute_k_from_meta(meta)
    return {
        "case_id": case_id,
        "source_path": str(case_dir),
        "num_files": len(case_files),
        "meta": meta,
        "K_true": float(k_true),
        "K_true_source": "derived_from_meta",
        "shape": extract_optional_shape(meta),
    }


def scan_dataset_cases(dataset_root):
    cases = []
    failures = []
    for case_dir in list_case_directories(dataset_root):
        case_id = case_dir.name
        try:
            cases.append(load_case_metadata(dataset_root, case_id))
        except Exception as exc:
            failures.append({"case_id": case_id, "error": str(exc), "source_path": str(case_dir)})
    return cases, failures


def summarize_k_stats(case_records):
    k_values = np.array([rec["K_true"] for rec in case_records], dtype=np.float64)
    if k_values.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None, "std": None}
    return {
        "count": int(k_values.size),
        "min": float(k_values.min()),
        "max": float(k_values.max()),
        "mean": float(k_values.mean()),
        "std": float(k_values.std()),
    }


def shape_distribution(case_records):
    stats = {}
    for rec in case_records:
        shape = rec.get("shape", "") or "unknown"
        stats[shape] = stats.get(shape, 0) + 1
    return stats
