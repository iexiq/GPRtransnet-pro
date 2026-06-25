# Multi-K Usage

## Default Checkpoint

Current default checkpoint:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_full/Mar17_09-01-48_node01/stageB_finetune_multik/best_block_checkpoint.pth.tar`

This is the current default in:

- `tomo_inference_vanila.py`
- `test1111.py`
- `analyze_k_recoverability.py`

## Default Evaluation

Run the default inference / evaluation with the current default checkpoint:

```bash
conda run -n gprinvnet python tomo_inference_vanila.py
```

Run the current recoverability analysis:

```bash
conda run -n gprinvnet python analyze_k_recoverability.py
```

Run the case-level search / analysis script:

```bash
conda run -n gprinvnet python test1111.py
```

## Switch Checkpoint

For `tomo_inference_vanila.py` and `test1111.py`, override the default with `GPRINVNET_CKPT`:

```bash
GPRINVNET_CKPT=/path/to/other_checkpoint.pth.tar \
conda run -n gprinvnet python tomo_inference_vanila.py
```

```bash
GPRINVNET_CKPT=/path/to/other_checkpoint.pth.tar \
conda run -n gprinvnet python test1111.py
```

For `analyze_k_recoverability.py`, use `--ckpt`:

```bash
conda run -n gprinvnet python analyze_k_recoverability.py \
  --ckpt /path/to/other_checkpoint.pth.tar
```

## Recommended Training Configuration

Current recommended multi-condition fine-tuning weights:

- `lambda_eps = 1.0`
- `lambda_block = 1.0`
- `lambda_k = 0.02`

Recommended data roles:

- 40 multi-condition cases: main `train/val` source
- old fixed-K dataset: epsilon pretraining / auxiliary data
- final test: newly generated independent cases only
