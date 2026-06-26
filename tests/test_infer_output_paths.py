import os
import sys
import tempfile
import json

import numpy as np
import scipy.io as sio


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference_outputs import (
    build_inference_output_dir,
    case_sample_paths,
    checkpoint_run_name_from_path,
    ensure_output_tree,
    metrics_file_paths,
    sample_identity,
    save_overview_figure,
    test_name_from_root,
)


def test_inference_output_path_helpers():
    ckpt = "runs/gprtransnet_pro/20260624_211126_node01/best_mse_checkpoint.pth.tar"
    test_root = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test8"
    output_dir = build_inference_output_dir(
        "predictions/gprtransnet_pro",
        ckpt,
        test_root,
        timestamp="20260625_123456",
    )
    assert checkpoint_run_name_from_path(ckpt) == "20260624_211126_node01"
    assert test_name_from_root(test_root) == "test8"
    expected = os.path.join(
        "predictions/gprtransnet_pro",
        "20260624_211126_node01",
        "test8_20260625_123456",
    )
    assert output_dir == expected

    paths = metrics_file_paths(output_dir)
    assert os.path.basename(paths["metrics_per_sample"]) == "metrics_per_sample.csv"
    assert os.path.basename(paths["summary_csv"]) == "summary_metrics.csv"
    assert os.path.basename(paths["summary_json"]) == "summary_metrics.json"
    assert os.path.basename(paths["failed_samples"]) == "failed_samples.csv"
    assert os.path.basename(paths["predict_mat_dir"]) == "predict_mat"
    assert os.path.basename(paths["truth_mat_dir"]) == "truth_mat"
    assert os.path.basename(paths["figures_dir"]) == "figures"


def test_case_sample_outputs_and_overview_figure():
    with tempfile.TemporaryDirectory() as tmp_dir:
        paths = metrics_file_paths(tmp_dir)
        ensure_output_tree(paths)
        data_path = "/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test8/data/hill_1/674.mat"
        case_name, sample_id = sample_identity(13, data_path)
        out_paths = case_sample_paths(paths, case_name, sample_id)
        os.makedirs(out_paths["predict_case_dir"], exist_ok=True)
        os.makedirs(out_paths["truth_case_dir"], exist_ok=True)
        sio.savemat(out_paths["predict_mat_path"], {"pred_eps": np.ones((90, 99), dtype=np.float32)})
        sio.savemat(out_paths["truth_mat_path"], {"true_eps": np.ones((90, 99), dtype=np.float32)})
        assert case_name == "hill_1"
        assert sample_id == "674"
        assert out_paths["predict_mat_path"].endswith(os.path.join("predict_mat", "hill_1", "674.mat"))
        assert out_paths["truth_mat_path"].endswith(os.path.join("truth_mat", "hill_1", "674.mat"))
        assert out_paths["figure_path"].endswith(os.path.join("figures", "hill_1", "674.png"))
        assert "00013_hill_1_674" not in out_paths["predict_mat_path"]
        assert "0_hill_1_674" not in out_paths["predict_mat_path"]

        bscan = np.random.randn(99, 1200).astype(np.float32)
        pred_eps = np.linspace(0.0, 1.0, 90 * 99, dtype=np.float32).reshape(90, 99)
        true_eps = pred_eps + 1.0
        figure_path = save_overview_figure(
            figure_path=out_paths["figure_path"],
            metadata_path=out_paths["figure_metadata_path"],
            bscan=bscan,
            index=0,
            case_name=case_name,
            sample_id=sample_id,
            eps_pred=pred_eps,
            eps_true=true_eps,
            mse=0.1,
        )
        assert os.path.exists(figure_path)
        assert os.path.exists(out_paths["figure_metadata_path"])
        with open(out_paths["figure_metadata_path"], "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        assert {"bscan", "true_eps", "pred_eps"} <= set(meta["panels"])
        assert meta["bscan_input_shape"] == [99, 1200]
        assert meta["bscan_display_shape"] == [1200, 99]
        assert meta["bscan_rotation"] == "np.rot90(k=-1)"
        assert meta["eps_vmin"] == float(pred_eps.min())
        assert meta["eps_vmax"] == float(true_eps.max())
        for root, _dirs, files in os.walk(paths["figures_dir"]):
            for name in files:
                lowered = name.lower()
                assert "error" not in lowered
                assert "abs_error" not in lowered
                assert "diff" not in lowered
                assert lowered not in {"pred_eps.png", "true_eps.png", "pred_compactness.png", "true_compactness.png"}


if __name__ == "__main__":
    test_inference_output_path_helpers()
    test_case_sample_outputs_and_overview_figure()
    print("infer_output_paths ok")
