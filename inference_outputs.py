import csv
import json
import math
import os
from datetime import datetime

import numpy as np
try:
    import cv2
except Exception:
    cv2 = None
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


SUMMARY_FIELDNAMES = [
    "test_root",
    "test_name",
    "checkpoint",
    "checkpoint_run_name",
    "decoder_steps",
    "num_samples",
    "num_success",
    "num_failed",
    "mean_mse",
    "std_mse",
    "median_mse",
    "min_mse",
    "max_mse",
    "rmse",
    "output_dir",
    "predict_mat_root",
    "truth_mat_root",
    "figures_root",
    "save_figures",
    "save_mat",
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
        "predict_mat_dir": os.path.join(output_dir, "predict_mat"),
        "truth_mat_dir": os.path.join(output_dir, "truth_mat"),
        "figures_dir": os.path.join(output_dir, "figures"),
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


def ensure_output_tree(paths):
    for key in ["predict_mat_dir", "truth_mat_dir", "figures_dir"]:
        os.makedirs(paths[key], exist_ok=True)


def sample_identity(index, data_path):
    case_name = os.path.basename(os.path.dirname(str(data_path))) or "root"
    sample_id = os.path.splitext(os.path.basename(str(data_path)))[0] or f"sample_{index}"
    return case_name, sample_id


def safe_name(value):
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(value))


def case_sample_paths(paths, case_name, sample_id):
    case_safe = safe_name(case_name)
    sample_safe = safe_name(sample_id)
    predict_case_dir = os.path.join(paths["predict_mat_dir"], case_safe)
    truth_case_dir = os.path.join(paths["truth_mat_dir"], case_safe)
    figure_case_dir = os.path.join(paths["figures_dir"], case_safe)
    return {
        "predict_case_dir": predict_case_dir,
        "truth_case_dir": truth_case_dir,
        "figure_case_dir": figure_case_dir,
        "predict_mat_path": os.path.join(predict_case_dir, f"{sample_safe}.mat"),
        "truth_mat_path": os.path.join(truth_case_dir, f"{sample_safe}.mat"),
        "figure_path": os.path.join(figure_case_dir, f"{sample_safe}.png"),
        "figure_metadata_path": os.path.join(figure_case_dir, f"{sample_safe}_render_metadata.json"),
    }


def build_summary(args, output_dir, decoder_steps, mse_values, num_samples, num_success, num_failed, extra=None):
    summary = {
        "test_root": args.test_root,
        "test_name": test_name_from_root(args.test_root),
        "checkpoint": args.ckpt,
        "checkpoint_run_name": checkpoint_run_name_from_path(args.ckpt),
        "decoder_steps": decoder_steps,
        "num_samples": int(num_samples),
        "num_success": int(num_success),
        "num_failed": int(num_failed),
        "output_dir": output_dir,
        "predict_mat_root": os.path.join(output_dir, "predict_mat"),
        "truth_mat_root": os.path.join(output_dir, "truth_mat"),
        "figures_root": os.path.join(output_dir, "figures"),
        "save_figures": int(args.save_figures),
        "save_mat": int(args.save_mat),
    }
    summary.update(mse_statistics(mse_values))
    if extra:
        summary.update(extra)
    return summary


def write_summary_files(paths, summary, args, extra_config=None):
    fieldnames = list(SUMMARY_FIELDNAMES)
    for key in summary:
        if key not in fieldnames:
            fieldnames.append(key)
    write_csv(paths["summary_csv"], fieldnames, [summary])
    payload = {
        "summary": summary,
        "inference_args": vars(args),
    }
    if extra_config:
        payload.update(extra_config)
    with open(paths["summary_json"], "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def shared_vrange(pred, truth=None):
    values = [float(pred.min()), float(pred.max())]
    if truth is not None:
        values.extend([float(truth.min()), float(truth.max())])
    vmin = min(values)
    vmax = max(values)
    if math.isclose(vmin, vmax):
        vmax = vmin + 1e-6
    return vmin, vmax


def _colorize_array(array, vmin, vmax, title, cmap="viridis"):
    data = np.asarray(array, dtype=np.float32)
    if cv2 is None:
        raise RuntimeError("OpenCV is required for overview figure composition.")

    scaled = np.clip((data - vmin) / (vmax - vmin), 0.0, 1.0)
    gray = (scaled * 255).astype(np.uint8)
    colormap = cv2.COLORMAP_VIRIDIS if cmap == "viridis" else cv2.COLORMAP_TURBO
    heat = cv2.applyColorMap(gray, colormap)
    heat = cv2.resize(heat, (240, 180), interpolation=cv2.INTER_AREA)

    bar = np.linspace(255, 0, heat.shape[0], dtype=np.uint8).reshape(-1, 1)
    bar = np.repeat(bar, 24, axis=1)
    bar = cv2.applyColorMap(bar, colormap)
    canvas = np.full((heat.shape[0] + 48, heat.shape[1] + 58, 3), 255, dtype=np.uint8)
    panel_end = 42 + heat.shape[0]
    canvas[42:panel_end, : heat.shape[1], :] = heat
    canvas[42:panel_end, heat.shape[1] + 10 : heat.shape[1] + 34, :] = bar
    cv2.putText(canvas, title[:120], (4, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{vmax:.3g}", (heat.shape[1] + 2, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
    cv2.putText(
        canvas,
        f"{vmin:.3g}",
        (heat.shape[1] + 2, heat.shape[0] + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (0, 0, 0),
        1,
    )
    return canvas


def _text_panel(lines, width=298, height=228):
    if cv2 is None:
        raise RuntimeError("OpenCV is required for overview figure composition.")
    panel = np.full((height, width, 3), 255, dtype=np.uint8)
    y = 26
    for line in lines:
        for chunk_start in range(0, len(str(line)), 42):
            chunk = str(line)[chunk_start : chunk_start + 42]
            cv2.putText(panel, chunk, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 1, cv2.LINE_AA)
            y += 20
            if y > height - 10:
                return panel
    return panel


def _blank_panel(label, width=298, height=228):
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    cv2.putText(panel, label, (20, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 80, 80), 1, cv2.LINE_AA)
    return panel


def _stack_panels(rows):
    normalized_rows = []
    for row in rows:
        max_h = max(panel.shape[0] for panel in row)
        padded = []
        for panel in row:
            if panel.shape[0] < max_h:
                pad = np.full((max_h - panel.shape[0], panel.shape[1], 3), 255, dtype=np.uint8)
                panel = np.vstack([panel, pad])
            padded.append(panel)
        normalized_rows.append(np.hstack(padded))
    max_w = max(row.shape[1] for row in normalized_rows)
    padded_rows = []
    for row in normalized_rows:
        if row.shape[1] < max_w:
            pad = np.full((row.shape[0], max_w - row.shape[1], 3), 255, dtype=np.uint8)
            row = np.hstack([row, pad])
        padded_rows.append(row)
    return np.vstack(padded_rows)


def save_overview_figure(
    figure_path,
    metadata_path,
    bscan,
    index,
    case_name,
    sample_id,
    eps_pred,
    eps_true=None,
    compactness_pred=None,
    compactness_true=None,
    mse=None,
    compactness_mse=None,
    k_eff=None,
    region_means_pred=None,
    region_means_true=None,
):
    os.makedirs(os.path.dirname(figure_path), exist_ok=True)
    if cv2 is None:
        if plt is None:
            raise RuntimeError("Saving overview figures requires either OpenCV or matplotlib.")
        return _save_overview_figure_matplotlib(
            figure_path=figure_path,
            metadata_path=metadata_path,
            bscan=bscan,
            index=index,
            case_name=case_name,
            sample_id=sample_id,
            eps_pred=eps_pred,
            eps_true=eps_true,
            compactness_pred=compactness_pred,
            compactness_true=compactness_true,
            mse=mse,
            compactness_mse=compactness_mse,
            k_eff=k_eff,
            region_means_pred=region_means_pred,
            region_means_true=region_means_true,
        )

    meta = {}
    label = f"{case_name}/{sample_id}"

    bscan_array = np.asarray(bscan)
    bscan_vis = np.rot90(bscan_array, k=-1)
    bscan_vmin, bscan_vmax = shared_vrange(bscan_vis)
    eps_vmin, eps_vmax = shared_vrange(eps_pred, eps_true)
    bscan_panel = _colorize_array(bscan_vis, bscan_vmin, bscan_vmax, f"B-Scan {label}", cmap="turbo")
    pred_eps_panel = _colorize_array(eps_pred, eps_vmin, eps_vmax, f"pred_eps {label}")
    true_eps_panel = (
        _colorize_array(eps_true, eps_vmin, eps_vmax, f"true_eps {label}") if eps_true is not None else None
    )
    panels = ["bscan", "pred_eps"]
    if true_eps_panel is not None:
        panels.insert(1, "true_eps")

    meta["bscan_vmin"] = bscan_vmin
    meta["bscan_vmax"] = bscan_vmax
    meta["bscan_input_shape"] = list(bscan_array.shape)
    meta["bscan_display_shape"] = list(bscan_vis.shape)
    meta["bscan_rotation"] = "np.rot90(k=-1)"
    meta["eps_vmin"] = eps_vmin
    meta["eps_vmax"] = eps_vmax

    if compactness_pred is not None:
        comp_vmin, comp_vmax = shared_vrange(compactness_pred, compactness_true)
        meta["compactness_vmin"] = comp_vmin
        meta["compactness_vmax"] = comp_vmax
        pred_comp_panel = _colorize_array(compactness_pred, comp_vmin, comp_vmax, f"pred_compactness {label}")
        true_comp_panel = (
            _colorize_array(compactness_true, comp_vmin, comp_vmax, f"true_compactness {label}")
            if compactness_true is not None
            else None
        )
        panels.append("pred_compactness")
        if true_comp_panel is not None:
            panels.append("true_compactness")
        info = [
            f"case_name: {case_name}",
            f"sample_id: {sample_id}",
            f"index: {index}",
            f"K_eff: {k_eff}" if k_eff is not None else "K_eff:",
            f"mse: {mse}" if mse is not None else "mse:",
            f"compactness_mse: {compactness_mse}" if compactness_mse is not None else "compactness_mse:",
            f"region_pred: {region_means_pred}" if region_means_pred is not None else "region_pred:",
            f"region_true: {region_means_true}" if region_means_true is not None else "region_true:",
        ]
        text_panel = _text_panel(info)
        if true_eps_panel is not None:
            row1 = [bscan_panel, true_eps_panel, pred_eps_panel]
            row2 = [true_comp_panel if true_comp_panel is not None else _blank_panel("true_compactness unavailable"),
                    pred_comp_panel, text_panel]
        else:
            row1 = [bscan_panel, pred_eps_panel, pred_comp_panel]
            row2 = [text_panel]
        figure = _stack_panels([row1, row2])
    else:
        if true_eps_panel is not None:
            figure = _stack_panels([[bscan_panel, true_eps_panel, pred_eps_panel]])
        else:
            figure = _stack_panels([[bscan_panel, pred_eps_panel]])

    meta["panels"] = panels
    cv2.imwrite(figure_path, figure)
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    return figure_path


def _save_overview_figure_matplotlib(
    figure_path,
    metadata_path,
    bscan,
    index,
    case_name,
    sample_id,
    eps_pred,
    eps_true=None,
    compactness_pred=None,
    compactness_true=None,
    mse=None,
    compactness_mse=None,
    k_eff=None,
    region_means_pred=None,
    region_means_true=None,
):
    label = f"{case_name}/{sample_id}"
    bscan_array = np.asarray(bscan)
    bscan_vis = np.rot90(bscan_array, k=-1)
    bscan_vmin, bscan_vmax = shared_vrange(bscan_vis)
    eps_vmin, eps_vmax = shared_vrange(eps_pred, eps_true)
    meta = {
        "bscan_vmin": bscan_vmin,
        "bscan_vmax": bscan_vmax,
        "bscan_input_shape": list(bscan_array.shape),
        "bscan_display_shape": list(bscan_vis.shape),
        "bscan_rotation": "np.rot90(k=-1)",
        "eps_vmin": eps_vmin,
        "eps_vmax": eps_vmax,
        "panels": ["bscan", "pred_eps"],
    }
    has_comp = compactness_pred is not None
    if eps_true is not None:
        meta["panels"].insert(1, "true_eps")
    if has_comp:
        comp_vmin, comp_vmax = shared_vrange(compactness_pred, compactness_true)
        meta["compactness_vmin"] = comp_vmin
        meta["compactness_vmax"] = comp_vmax
        meta["panels"].append("pred_compactness")
        if compactness_true is not None:
            meta["panels"].append("true_compactness")

    if has_comp:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), dpi=120)
        axes = axes.reshape(2, 3)
        image = axes[0, 0].imshow(bscan_vis, vmin=bscan_vmin, vmax=bscan_vmax, aspect="auto", cmap="turbo")
        axes[0, 0].set_title(f"B-Scan {label}")
        fig.colorbar(image, ax=axes[0, 0])
        if eps_true is not None:
            image = axes[0, 1].imshow(eps_true, vmin=eps_vmin, vmax=eps_vmax, aspect="auto")
            axes[0, 1].set_title(f"true_eps {label}")
            fig.colorbar(image, ax=axes[0, 1])
            pred_eps_ax = axes[0, 2]
        else:
            axes[0, 1].axis("off")
            pred_eps_ax = axes[0, 2]
        image = pred_eps_ax.imshow(eps_pred, vmin=eps_vmin, vmax=eps_vmax, aspect="auto")
        pred_eps_ax.set_title(f"pred_eps {label}")
        fig.colorbar(image, ax=pred_eps_ax)
        if compactness_true is not None:
            image = axes[1, 0].imshow(compactness_true, vmin=comp_vmin, vmax=comp_vmax, aspect="auto")
            axes[1, 0].set_title(f"true_compactness {label}")
            fig.colorbar(image, ax=axes[1, 0])
        else:
            axes[1, 0].axis("off")
        image = axes[1, 1].imshow(compactness_pred, vmin=comp_vmin, vmax=comp_vmax, aspect="auto")
        axes[1, 1].set_title(f"pred_compactness {label}")
        fig.colorbar(image, ax=axes[1, 1])
        axes[1, 2].axis("off")
        axes[1, 2].text(
            0.02,
            0.98,
            "\n".join(
                [
                    f"case_name: {case_name}",
                    f"sample_id: {sample_id}",
                    f"index: {index}",
                    f"K_eff: {k_eff}",
                    f"mse: {mse}",
                    f"compactness_mse: {compactness_mse}",
                    f"region_pred: {region_means_pred}",
                    f"region_true: {region_means_true}",
                ]
            ),
            va="top",
        )
    else:
        ncols = 3 if eps_true is not None else 2
        fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 3.5), dpi=120)
        axes = np.atleast_1d(axes)
        image = axes[0].imshow(bscan_vis, vmin=bscan_vmin, vmax=bscan_vmax, aspect="auto", cmap="turbo")
        axes[0].set_title(f"B-Scan {label}")
        fig.colorbar(image, ax=axes[0])
        offset = 1
        if eps_true is not None:
            image = axes[1].imshow(eps_true, vmin=eps_vmin, vmax=eps_vmax, aspect="auto")
            axes[1].set_title(f"true_eps {label}")
            fig.colorbar(image, ax=axes[1])
            offset = 2
        image = axes[offset].imshow(eps_pred, vmin=eps_vmin, vmax=eps_vmax, aspect="auto")
        axes[offset].set_title(f"pred_eps {label}")
        fig.colorbar(image, ax=axes[offset])
    fig.tight_layout()
    fig.savefig(figure_path)
    plt.close(fig)
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    return figure_path
