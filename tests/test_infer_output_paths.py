import os
import sys


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference_outputs import (
    build_inference_output_dir,
    checkpoint_run_name_from_path,
    metrics_file_paths,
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


if __name__ == "__main__":
    test_inference_output_path_helpers()
    print("infer_output_paths ok")
