# GPRTransNet-Pro Baseline

This is an independent baseline project created from:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1`

The source project was not modified. This directory keeps only lightweight code,
configs, and documentation. Dataset, `.mat` files, checkpoints, TensorBoard
logs, and historical training outputs are intentionally not copied.

## Directory Structure

- `models/gprtransnet_pro.py`: GPRTransNet-Pro baseline model.
- `train_gprtransnet_pro.py`: training entry.
- `infer_gprtransnet_pro.py`: inference entry.
- `tests/smoke_test_gprtransnet_pro.py`: random forward smoke test plus real-batch forward/backward test.
- `tests/baseline_validity_tests.py`: label-leakage, dynamic decoder length, and observe-only inference checks.
- `tests/overfit_8_samples_gprtransnet_pro.py`: bounded 8-sample overfit check without checkpoint writes.
- `tomo_dataset.py`: copied data reader from `gprinvnet1`.
- `basic_function.py`, `case_meta_utils.py`, `sample_budget_utils.py`: copied lightweight helpers.
- `configs/gprtransnet_pro_paths.json`: source project and default data paths.
- `configs/*_cases_smoke.txt`: small case filters copied from the source split.
- `README_gprinvnet1_source.md`, `README_multik_usage_source.md`: source documentation snapshots.

## Environment

The source project has no `requirements.txt` or `environment.yml` in its root.
Use the existing conda environment:

```bash
conda activate gprinvnet
```

Or call the interpreter directly:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python
```

Verified packages in that environment:

- `numpy 2.0.1`
- `scipy 1.13.1`
- `torch 2.5.1`

## Actual Tensor Shapes

The current data roots are:

- `data_root`: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9`
- `train_root`: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/train`
- `valid_root`: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/valid`
- `test_root`: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/valid`

There is no independent test directory at the moment. Labeled test/inference
temporarily reuses `valid_root`; do not pass `my_tomo_data9` itself as a
`DatasetFolder` root.

Previously checked with a real batch from the earlier split root:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_93/train`

Observed raw `.mat` fields:

- `E_obs`: `(1200, 99)` in `.mat`.
- `model1`: `(110, 120)` in `.mat`.
- `model3`: `(110, 120)` in `.mat`.

After `tomo_dataset.DatasetFolder`:

- `observe`: `[B, 1, 99, 1200]`.
- `geology` / normalized dielectric label: `[B, 1, 90, 99]`.
- `compactness_truth`: `[B, 1, 90, 99]`.

Axis meaning used by this baseline:

- `observe[:, 0, :, :]`: B-scan sequence.
- `99`: lateral A-scan sequence length.
- `1200`: time samples in one A-scan.
- `90`: dielectric depth rows, from `model1[10:-10, 11:110]`.
- `99`: dielectric lateral columns, MATLAB original `model1` columns 12:110.

Normalization is kept from the source project:

- dielectric: `(model1 - 0.0) / 17.0`.
- observation: `2 * (E_obs - (-0.06)) / (0.02 - (-0.06)) - 1`.

## Horizontal Alignment Status

The previous 99-to-100 mismatch has been removed:

- input has `99` lateral A-scans.
- label now has `99` lateral columns after the crop.

The forward data records the 99 received A-scans at MATLAB lateral positions
12:110. `tomo_dataset.DatasetFolder` keeps the same MATLAB `model1` columns
12:110 using Python slice `[11:110]`; `E_obs` is not cropped, interpolated, or
padded.

Training now enforces strict horizontal alignment:

- encoder consumes all `99` A-scans;
- decoder emits `99` label columns by default during training/validation;
- any mismatch raises `ValueError` with sample paths and tensor shapes.

## Model Baseline

Implemented in `models/gprtransnet_pro.py`:

- input is the original B-scan waveform sequence, not a grayscale image;
- wave embedding maps each A-scan vector of length `1200` to an embedding;
- encoder is a 2-layer bidirectional GRU, `hidden_size=128`, `batch_first=True`;
- additive attention uses the previous decoder hidden state and all encoder states;
- target embedding maps the previous dielectric column to decoder input;
- decoder is a 2-layer unidirectional GRU, `hidden_size=128`;
- output head emits one normalized dielectric depth column per decoder step;
- training supports teacher forcing;
- validation and inference use autoregressive decoding;
- loss is dielectric MSE only.

Not included yet:

- parallel decoding;
- lateral continuity loss;
- compactness conversion `K`;
- compactness/block losses;
- K prediction or K supervision.

## Commands

Smoke test:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python tests/smoke_test_gprtransnet_pro.py
```

Baseline validity checks:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python tests/baseline_validity_tests.py
```

Short training command:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python train_gprtransnet_pro.py \
  --train-case-filter configs/train_cases_smoke.txt \
  --valid-case-filter configs/valid_cases_smoke.txt \
  --epochs 1 \
  --batch-size 2 \
  --num-workers 0 \
  --max-train-steps 2 \
  --max-valid-steps 1
```

Fixed-root training entry:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python train_gprtransnet_pro.py \
  --train-root /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/train \
  --valid-root /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/valid
```

Observe-only inference:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python infer_gprtransnet_pro.py \
  --ckpt runs/gprtransnet_pro/<run_id>/best_mse_checkpoint.pth.tar \
  --test-root /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/valid \
  --output-dir predictions/gprtransnet_pro
```

Optional inference with labels for MSE reporting only:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python infer_gprtransnet_pro.py \
  --ckpt runs/gprtransnet_pro/<run_id>/best_mse_checkpoint.pth.tar \
  --test-root /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/valid \
  --output-dir predictions/gprtransnet_pro \
  --with-labels
```

Eight-sample overfit check:

```bash
/home/xsq/miniconda3/envs/gprinvnet/bin/python tests/overfit_8_samples_gprtransnet_pro.py \
  --data-root /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_data9/train \
  --epochs 1000
```

## Smoke Test Result

Executed on this server:

```text
random_forward observe=2x1x99x1200 pred=2x1x90x100 ok
real_batch observe=2x1x99x1200 geology=2x1x90x99
real_forward_backward pred=2x1x90x99 loss=<value> wave_embedding_grad_norm=<value> ok
```

## Difference From gprinvnet1

- `gprinvnet1` uses a CNN-style encoder/decoder with neighbor feature extraction,
  optional compactness/K heads, MSSSIM, compactness losses, and several training
  branches.
- This project uses a sequence-to-sequence GRU baseline and only dielectric MSE.
- This project treats each A-scan as a sequence time step.
- This project writes outputs under its own `runs/` and `predictions/` folders.
- Source data remains in `gprinvnet1`; no large data or checkpoint files are
  copied here.

## Future Parallel Decoder Change Points

To replace the autoregressive decoder with a parallel decoder, edit:

- `models/gprtransnet_pro.py`
  - replace the loop in `GPRTransNetPro.forward`;
  - add positional/lateral query embeddings for all output columns;
  - make attention compute all decoder steps in parallel;
  - keep output orientation `[B, 1, depth, width]`.
- `train_gprtransnet_pro.py`
  - remove or disable teacher forcing arguments;
  - keep MSE target shape checks and alignment reporting.
- `infer_gprtransnet_pro.py`
  - call the parallel forward path without autoregressive decode steps.
- `tests/smoke_test_gprtransnet_pro.py`
  - update shape tests to cover the parallel decoder path and keep the real
    batch backward check.

The current crop aligns the 99 A-scans with MATLAB `model1` columns 12:110 for
strict one-A-scan-to-one-label-column training.
