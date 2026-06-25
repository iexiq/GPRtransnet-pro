import os
from collections import defaultdict

import numpy as np


def get_case_name_from_path(path: str):
    parts = os.path.normpath(path).split(os.sep)
    for part in parts:
        if "case_" in part:
            return part
    return "unknown_case"


def limit_dataset_folder_per_case(dataset_obj, max_mats_per_case=None, seed=666):
    if max_mats_per_case is None:
        return {
            "enabled": False,
            "max_mats_per_case": None,
            "num_cases": 0,
            "num_samples_before": len(dataset_obj.obs_names),
            "num_samples_after": len(dataset_obj.obs_names),
        }

    max_mats_per_case = int(max_mats_per_case)
    if max_mats_per_case <= 0:
        raise ValueError("max_mats_per_case must be a positive integer.")

    grouped_indices = defaultdict(list)
    for idx, obs_path in enumerate(dataset_obj.obs_names):
        grouped_indices[get_case_name_from_path(obs_path)].append(idx)

    rng = np.random.default_rng(seed)
    selected_indices = []
    for case_name in sorted(grouped_indices):
        indices = grouped_indices[case_name]
        if len(indices) <= max_mats_per_case:
            chosen = indices
        else:
            chosen = sorted(rng.choice(indices, size=max_mats_per_case, replace=False).tolist())
        selected_indices.extend(chosen)

    selected_indices = sorted(selected_indices)
    dataset_obj.obs_names = [dataset_obj.obs_names[idx] for idx in selected_indices]
    dataset_obj.geo_names = [dataset_obj.geo_names[idx] for idx in selected_indices]
    dataset_obj.compactness_names = [dataset_obj.compactness_names[idx] for idx in selected_indices]

    return {
        "enabled": True,
        "max_mats_per_case": max_mats_per_case,
        "num_cases": len(grouped_indices),
        "num_samples_before": sum(len(v) for v in grouped_indices.values()),
        "num_samples_after": len(selected_indices),
    }
