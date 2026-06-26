import csv
import os
import subprocess
import sys
import tempfile

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models import GPRTransNetPro
from reconstruction_losses import EpsReconstructionLoss


def shape_text(tensor):
    return "x".join(str(v) for v in tensor.shape)


def assert_architecture(model):
    assert model.hidden_size == 128
    assert model.num_layers == 2
    assert isinstance(model.encoder, nn.GRU)
    assert model.encoder.num_layers == 2
    assert model.encoder.hidden_size == 128
    assert model.encoder.bidirectional is True
    assert isinstance(model.decoder, nn.GRU)
    assert model.decoder.num_layers == 2
    assert model.decoder.hidden_size == 128
    assert model.decoder.bidirectional is False
    print("architecture encoder=2-layer-bidir-GRU decoder=2-layer-unidir-GRU hidden_size=128 ok")


def test_label_leakage_and_attention():
    torch.manual_seed(666)
    model = GPRTransNetPro(scan_length=1200, output_depth=90)
    model.eval()
    observe = torch.randn(2, 1, 99, 1200)
    label_a = torch.rand(2, 1, 90, 100)
    label_b = 1.0 - label_a

    with torch.inference_mode():
        pred_a, attn = model(
            observe,
            target=label_a,
            teacher_forcing_ratio=0.0,
            max_decode_steps=100,
            return_attention=True,
        )
        pred_b = model(
            observe,
            target=label_b,
            teacher_forcing_ratio=0.0,
            max_decode_steps=100,
        )
        pred_none = model(
            observe,
            target=None,
            teacher_forcing_ratio=0.0,
            max_decode_steps=100,
        )

    assert torch.equal(pred_a, pred_b), "eval output changed when only geology label changed"
    assert torch.equal(pred_a, pred_none), "eval output changed when geology label was omitted"
    assert tuple(attn.shape) == (2, 100, 99)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 100), atol=1e-6)
    print(
        "label_leakage eval_same_observe_two_labels=max_abs_diff=0 "
        f"attention_shape={shape_text(attn)} ok"
    )


def test_dynamic_decoder_steps():
    torch.manual_seed(667)
    model = GPRTransNetPro(scan_length=1200, output_depth=90)
    model.eval()
    cases = [
        ((2, 1, 64, 1200), 64, (2, 1, 90, 64)),
        ((2, 1, 99, 1200), 100, (2, 1, 90, 100)),
        ((2, 1, 160, 1200), 160, (2, 1, 90, 160)),
    ]
    with torch.inference_mode():
        for observe_shape, decoder_steps, expected_shape in cases:
            observe = torch.randn(*observe_shape)
            pred = model(
                observe,
                target=None,
                teacher_forcing_ratio=0.0,
                max_decode_steps=decoder_steps,
            )
            assert tuple(pred.shape) == expected_shape
            print(
                "dynamic_forward "
                f"observe={shape_text(observe)} decoder_steps={decoder_steps} "
                f"pred={shape_text(pred)} ok"
            )


def test_eps_reconstruction_loss():
    torch.manual_seed(669)
    pred = torch.rand(2, 1, 90, 99)
    true = torch.rand(2, 1, 90, 99)
    loss_fn = EpsReconstructionLoss()
    losses = loss_fn(pred, true)
    assert set(losses.keys()) == {"loss_eps", "loss_eps_mse", "loss_eps_msssim"}
    assert torch.allclose(losses["loss_eps_mse"], F.mse_loss(pred, true), atol=1e-7)
    assert torch.allclose(losses["loss_eps"], losses["loss_eps_mse"] + losses["loss_eps_msssim"], atol=1e-7)
    assert "loss_block" not in losses
    assert "loss_k" not in losses
    assert "loss_horizontal" not in losses
    print("eps_reconstruction_loss MSE_plus_1_minus_MSSSIM baseline_only ok")


def test_observe_only_inference_entry():
    torch.manual_seed(668)
    with tempfile.TemporaryDirectory() as tmp_dir:
        data_dir = os.path.join(tmp_dir, "observe_root", "data", "case_00001")
        output_dir = os.path.join(tmp_dir, "pred")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        observe_path = os.path.join(data_dir, "sample_00001.mat")
        sio.savemat(observe_path, {"E_obs": np.random.randn(1200, 99).astype(np.float32)})

        model = GPRTransNetPro(scan_length=1200, output_depth=90)
        ckpt_path = os.path.join(tmp_dir, "random_checkpoint.pth.tar")
        torch.save(
            {
                "epoch": 0,
                "state_dict": model.state_dict(),
                "model_config": model.config,
            },
            ckpt_path,
        )

        infer_script = os.path.join(PROJECT_ROOT, "infer_gprtransnet_pro.py")
        cmd = [
            sys.executable,
            infer_script,
            "--ckpt",
            ckpt_path,
            "--test-root",
            os.path.join(tmp_dir, "observe_root"),
            "--output-dir",
            output_dir,
            "--decoder-steps",
            "7",
            "--batch-size",
            "1",
        ]
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
            check=True,
        )
        metrics_paths = []
        for root, _dirs, files in os.walk(output_dir):
            if "metrics_per_sample.csv" in files:
                metrics_paths.append(os.path.join(root, "metrics_per_sample.csv"))
        assert len(metrics_paths) == 1, result.stdout
        metrics_path = metrics_paths[0]
        assert os.path.exists(os.path.join(os.path.dirname(metrics_path), "summary_metrics.csv"))
        assert os.path.exists(os.path.join(os.path.dirname(metrics_path), "summary_metrics.json"))
        run_output_dir = os.path.dirname(metrics_path)
        with open(metrics_path, newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert rows[0]["label_path"] == ""
        assert rows[0]["mse"] == ""
        assert rows[0]["pred_shape"] == "[1, 90, 7]"
        assert rows[0]["case_name"] == "case_00001"
        assert rows[0]["sample_id"] == "sample_00001"
        assert rows[0]["predict_mat_path"].endswith(os.path.join("predict_mat", "case_00001", "sample_00001.mat"))
        assert os.path.exists(rows[0]["predict_mat_path"])
        assert rows[0]["truth_mat_path"] == ""
        assert rows[0]["figure_path"].endswith(os.path.join("figures", "case_00001", "sample_00001.png"))
        assert os.path.exists(rows[0]["figure_path"])
        assert os.path.exists(os.path.join(os.path.dirname(rows[0]["figure_path"]), "sample_00001_render_metadata.json"))
        forbidden = ["error", "abs_error", "diff"]
        for root, _dirs, files in os.walk(os.path.join(run_output_dir, "figures")):
            for name in files:
                lowered = name.lower()
                assert all(token not in lowered for token in forbidden)
                assert lowered not in {"pred_eps.png", "true_eps.png", "pred_compactness.png", "true_compactness.png"}
        print("observe_only_inference no_model1_required pred_shape=1x90x7 ok")


def main():
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    model = GPRTransNetPro(scan_length=1200, output_depth=90)
    assert_architecture(model)
    test_label_leakage_and_attention()
    test_dynamic_decoder_steps()
    test_eps_reconstruction_loss()
    test_observe_only_inference_entry()


if __name__ == "__main__":
    main()
