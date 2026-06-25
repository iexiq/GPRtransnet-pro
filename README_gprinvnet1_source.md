# GPRInvNet Multi-K Handoff README

## Purpose

This README is the primary handoff document for future conversations.

Goal:

- let a new conversation quickly understand the current project state
- avoid re-explaining the full history each time
- keep one place that records the latest useful decisions, defaults, and entry points

## Maintenance Rule

After every meaningful operation, update this README.

Typical operations that should trigger an update:

- model training or checkpoint changes
- default inference / evaluation changes
- new dataset split or new test-set policy
- new analysis scripts or changed conclusions
- final recommendations being revised

If the README and code disagree, the README must be updated immediately.

## Project Summary

This is a GPR inversion project.

Current model behavior:

- input: B-scan observation after direct-wave removal
- outputs:
  - `eps_pred`: predicted dielectric map
  - `K_pred`: predicted scalar K
- compactness prediction is computed by the project formula:
  `C = (sqrt(eps_eff) - 1) * K`

Current project formula for meta-derived `K_true`:

`K = 100 * Gs * rho_w / ( rho_dmax * ( w * Gs * (sqrt(eps_w) - 1) + (sqrt(eps_s) - 1) ) )`

Important constraint:

- keep using the current project formula unless there is an explicit decision to migrate

## Current Default Model

Current default checkpoint:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_full_92_100ep/Mar25_09-59-40_node01/stageB_finetune_multik/best_k_checkpoint.pth.tar`

This is now the default in:

- `tomo_inference_vanila.py`
- `test1111.py`
- `analyze_k_recoverability.py`

Override methods:

- `tomo_inference_vanila.py` / `test1111.py`:
  use environment variable `GPRINVNET_CKPT=/path/to/other_checkpoint.pth.tar`
- `analyze_k_recoverability.py`:
  use `--ckpt /path/to/other_checkpoint.pth.tar`

## Why This Checkpoint Is Default

Three checkpoints were compared on the same evaluation set:

- `best_total_checkpoint`
- `best_block_checkpoint`
- `best_k_checkpoint`

Current decision:

- default main model: `best_k_checkpoint`
- block-priority model: `best_block_checkpoint`
- K-analysis-priority model: `best_k_checkpoint`

Reason:

- selected by the final `test12` side-by-side comparison on the latest 92-case formal long run
- best `L_eps`
- best `MSSSIM`
- best mean `|K_pred - K_true|`
- strong `K_corr`
- best overall default tradeoff under the current test12 ranking

Comparison outputs:

- `test_0/test12/checkpoint_comparison_final_92/checkpoint_summary.csv`
- `test_0/test12/checkpoint_comparison_final_92/checkpoint_case_comparison.csv`
- `test_0/test12/checkpoint_comparison_final_92/comparison_summary.json`

## Training Traceability

Training records are now tracked in two places:

- per-run manifest:
  `run_manifest.json` inside each run directory
- global registry:
  `model_registry.csv` in the project root

Use these to answer:

- when a run was created
- which train / valid / test roots were used
- which case files were used
- which checkpoint it resumed from
- which hyperparameters were used
- which checkpoint is recorded as the recommended default for that run

Current default model source:

- run:
  `model_multik_full_92_100ep/Mar25_09-59-40_node01`
- checkpoint:
  `model_multik_full_92_100ep/Mar25_09-59-40_node01/stageB_finetune_multik/best_k_checkpoint.pth.tar`

If you want to know where a checkpoint came from, check:

1. the run directory's `run_manifest.json`
2. the project-root `model_registry.csv`

## Test Traceability

Test results are now tracked in two places:

- per-test manifest:
  `test_manifest.json` inside each test output directory
- global test registry:
  `test_registry.csv` in the project root

Use these to answer:

- when a checkpoint comparison was run
- which test root was used
- which checkpoints were compared
- which training run each checkpoint came from
- which checkpoint was recommended by that test comparison

Latest final test12 comparison:

- output:
  `test_0/test12/checkpoint_comparison_final_92`
- manifest:
  `test_0/test12/checkpoint_comparison_final_92/test_manifest.json`
- readable summary:
  `test_0/test12/checkpoint_comparison_final_92/summary_readable.txt`
- registry:
  `test_registry.csv`

Latest case sample budget analysis for the default `best_k` model:

- output:
  `test_0/test12/sample_budget_analysis_best_k`
- readable summary:
  `test_0/test12/sample_budget_analysis_best_k/sample_budget_readable.txt`
- recommendation:
  `test_0/test12/sample_budget_analysis_best_k/sampling_recommendation.md`
- current takeaway:
  metrics become roughly stable from about `80` mat files per case, and `n≈80` is the current best cost-performance budget estimate

Practical sampling modes:

- quick debug: `20 mat / case`
- daily default: `80 mat / case`
- final rigorous evaluation: `220 mat / case`

Inference / test entry points now support an optional sampling cap without changing the default full-budget behavior:

- `python tomo_inference_vanila.py --max-mats-per-case 80`
- `python test1111.py --max-mats-per-case 80`

There is also a separate export entry for per-sample test12 outputs under multiple sample budgets without touching the comparison script:

- script:
  `export_test12_predictions.py`
- default checkpoint:
  current default `best_k_checkpoint`
- default test root:
  current official `test12`
- default budgets:
  `20 / 30 / 40 / 60 / 80 / 120 / 220`
- output pattern:
  `test_0/test12/best_k_export_YYYYmmdd_HHMMSS/mats_20|30|40|60|80|120|220/...`
- each budget now also writes:
  `global_metrics.json`
  `global_metrics.txt`
- the export root also writes:
  `budget_global_metrics.csv`

Latest test12 recommendation:

- default main model recommendation: `best_k_checkpoint`
- block-priority recommendation: `best_block_checkpoint`
- K-priority recommendation: `best_k_checkpoint`

Important note:

- this is the latest evaluation recommendation from the final test12 comparison
- inference / evaluation defaults have now been switched to `best_k_checkpoint`

## Current Training Conclusion

The main experimental conclusion so far is:

- once multi-condition `K_true` supervision is introduced, the current framework can learn non-collapsed `K_pred` without a major structural redesign

This was verified by:

- short finetune runs
- lambda scan
- formal long finetune with early stopping

Observed outcome:

- `K_pred` no longer collapses near a constant
- `corr(K_pred, K_true)` becomes high and stable
- block error can be kept stable and improved under the right weight setting

## Recommended Training Configuration

Current recommended fine-tuning weights:

- `lambda_eps = 1.0`
- `lambda_block = 1.0`
- `lambda_k = 0.02`

Why:

- this was the best balance found between
  - stable K learning
  - good epsilon reconstruction
  - good block compactness performance

Formal long finetune result summary:

- early stopping used with patience `10`
- best total checkpoint: epoch `16`
- best K checkpoint: epoch `16`
- best block checkpoint: epoch `23`

## Current Data Organization

Data roles:

- old fixed-K dataset:
  epsilon pretraining / auxiliary data only
- current 40 multi-condition cases:
  main `train/val` source for K learning
- final test:
  must be newly generated independent cases, not reused from the current 40 cases

## Current Official Roots

Current official roots are:

- `train_root = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_93/train`
- `valid_root = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_93/valid`
- `test_root = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test12`

The default multi-condition training and evaluation entry points have been switched to these formal roots, while command-line overrides are still preserved.

## Default Formal Training Entry

The default formal 92-case training entry is now:

```bash
python tomo_main_multik_minimal.py
```

This now defaults to formal multi-condition finetuning with:

- `run_stage = finetune`
- `multik_train_root = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_93/train`
- `multik_valid_root = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_93/valid`
- `multik_test_root = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test12`
- `resume = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_full/Mar17_09-01-48_node01/stageB_finetune_multik/best_block_checkpoint.pth.tar`
- `lambda_eps = 1.0`
- `lambda_block = 1.0`
- `lambda_k = 0.02`
- `finetune_epochs = 100`
- `early_stop_patience = 200`
- `output_root = /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_full_92_100ep`

Examples of overriding defaults:

```bash
python tomo_main_multik_minimal.py --resume /path/to/other_checkpoint.pth.tar
```

```bash
python tomo_main_multik_minimal.py \
  --multik-train-root /path/to/other_train_root \
  --multik-valid-root /path/to/other_valid_root
```

```bash
python tomo_main_multik_minimal.py \
  --lambda-k 0.05 \
  --finetune-epochs 50 \
  --output-root /path/to/other_output_dir
```

If we want a minimal “shape-aware” finetune without changing the network structure, the training entry now also supports optional epsilon-loss mix weights:

- `--eps-mse-weight`
- `--eps-msssim-weight`
- `--eps-l1-weight`
- `--eps-grad-weight`

Defaults preserve the old behavior:

- `eps_mse_weight = 1.0`
- `eps_msssim_weight = 1.0`
- `eps_l1_weight = 0.0`
- `eps_grad_weight = 0.0`

A recommended starting point for shape-oriented finetuning is:

```bash
python tomo_main_multik_minimal.py \
  --resume /home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_full_92_100ep/Mar25_09-59-40_node01/stageB_finetune_multik/best_k_checkpoint.pth.tar \
  --finetune-lr 5e-5 \
  --finetune-epochs 20 \
  --early-stop-patience 10 \
  --eps-l1-weight 1.0 \
  --eps-mse-weight 0.2 \
  --eps-msssim-weight 0.5 \
  --eps-grad-weight 0.2
```

Current 40-case split artifacts:

- `test_0/test11/case_split/train_cases.txt`
- `test_0/test11/case_split/val_cases.txt`
- `test_0/test11/case_split/split_summary.csv`
- `test_0/test11/case_split/split_summary.json`

## Meta / K Truth Policy

Do not infer `K_true` from directory names.

Current rule:

- `K_true` must come from `meta`
- `meta` must contain at least:
  `w`, `Gs`, `rho_w`, `rho_dmax`, `eps_w`, `eps_s`
- shared helper logic is in:
  `case_meta_utils.py`

Key helper functions:

- `load_mat_meta`
- `compute_k_from_meta`
- `scan_dataset_cases`

## Main Entry Points

Default inference:

```bash
conda run -n gprinvnet python tomo_inference_vanila.py
```

Recoverability analysis:

```bash
conda run -n gprinvnet python analyze_k_recoverability.py
```

Case-level search / analysis:

```bash
conda run -n gprinvnet python test1111.py
```

Checkpoint comparison:

```bash
conda run -n gprinvnet python compare_multik_checkpoints.py
```

Independent test-set validation:

```bash
conda run -n gprinvnet python validate_independent_test_set.py \
  --test-root /path/to/new_independent_test_root
```

## Independent Final Test Policy

The repository currently does not contain the actual physical data generator for new independent final-test cases.

What exists now:

- a generation policy/spec
- a validation/manifest entry script for a newly generated dataset

Relevant files:

- `independent_test_set_spec.md`
- `validate_independent_test_set.py`
- `future_test_generation_template.md`

Independent final test must:

- use newly sampled cases
- keep the same parameter ranges / formula / noise / shape / sampling rules
- use new case IDs
- avoid file reuse from the current 40-case pool

## Files Added / Updated In This Stage

Important files introduced or updated during the current multi-K stage:

- `case_meta_utils.py`
- `make_case_split.py`
- `analyze_k_recoverability.py`
- `organize_dataset_mult_split.py`
- `tomo_dataset.py`
- `tomo_main_multik_minimal.py`
- `compare_multik_checkpoints.py`
- `validate_independent_test_set.py`
- `README_multik_usage.md`
- `multik_model_release_notes.md`
- `independent_test_set_spec.md`

## Next Likely Work

Most likely next tasks:

- define the external or internal generator for truly independent final-test cases
- validate a newly generated final-test root
- run final inference/evaluation on that independent test set

## Latest Dataset-Mult Split Status

Latest data-preparation result for:

- source: `datasets/dataset_mult`
- target: `my_data/my_tomo_multik_93`

Generated artifacts:

- `my_data/my_tomo_multik_93/case_inventory.csv`
- `my_data/my_tomo_multik_93/train_cases.txt`
- `my_data/my_tomo_multik_93/valid_cases.txt`
- `my_data/my_tomo_multik_93/split_summary.csv`
- `my_data/my_tomo_multik_93/split_summary.json`

Current result:

- total cases found: `92`
- usable cases: `92`
- numbering gap:
  - `case_00063` does not exist in `dataset_mult`
  - this is why the dataset currently contains `92` cases instead of the expected `93`
- excluded cases:
- none in the latest split run
- train cases: `74`
- valid cases: `9`
- test cases: `9`
- global `K_true` stats:
  - min `25.7115`
  - max `78.7721`
  - mean `44.9611`
  - std `13.3226`

Directory organization:

- `my_data/my_tomo_multik_93/train/data|model|truth1/case_xxxxx`
- `my_data/my_tomo_multik_93/valid/data|model|truth1/case_xxxxx`
- `test_0/test12/data|model|truth1/case_xxxxx`

These are symlinks back to `datasets/dataset_mult/.../hill_1/case_xxxxx`, so disk duplication is avoided.

Dataset readability check:

- `DatasetFolder(train_root, return_case_meta=True)` can read the organized train root
- `DatasetFolder(valid_root, return_case_meta=True)` can read the organized valid root
- `DatasetFolder(test_root, return_case_meta=True)` can read the organized test root
- current observed lengths:
  - train samples: `16280`
  - valid samples: `1980`
  - test samples: `1980`

Important caveat:

- some `truth1` files do not contain `model3`
- current `tomo_dataset.py` falls back to a zero placeholder and prints a warning in that case
- this does not block directory reading, but it is important to remember before later training/evaluation

## Latest Smoke Test

A short smoke test was run after switching the official roots.

Scope:

- training script: `tomo_main_multik_minimal.py`
- stage: `finetune`
- weights: `lambda_eps=1.0`, `lambda_block=1.0`, `lambda_k=0.02`
- resume checkpoint:
  `model_multik_full/Mar17_09-01-48_node01/stageB_finetune_multik/best_block_checkpoint.pth.tar`
- smoke subset:
  4 train cases + 2 valid cases from the official split
- full-root readability also verified for train / valid / test

Smoke test output:

- output root:
  `model_multik_smoketest_92_small/Mar24_21-37-59_node01/stageB_finetune_multik`
- generated successfully:
  - `baseline_before_finetune.json`
  - `history.json`
  - `training_summary.json`
  - `best_total_checkpoint.pth.tar`
  - `best_block_checkpoint.pth.tar`
  - `best_k_checkpoint.pth.tar`
  - `last_checkpoint.pth.tar`
  - `k_scatter/*.png`
  - `k_scatter/*.csv`

Smoke test result:

- data reading: passed
- `K_true` entered training correctly
- `L_eps / L_block / L_K` were computed normally
- checkpoint/history/visualization generation: passed
- no new path or field compatibility issue was found

Observed smoke metrics:

- baseline val:
  - `val_loss_eps = 0.2524`
  - `val_loss_block = 0.0246`
  - `val_loss_k = 2.6336`
  - `K_corr = 0.4654`
- after 1 epoch:
  - train:
    - `train_loss_eps = 0.1147`
    - `train_loss_block = 0.0142`
    - `train_loss_k = 0.6497`
    - `train_K_corr = 0.9976`
  - val:
    - `val_loss_eps = 0.3052`
    - `val_loss_block = 0.0301`
    - `val_loss_k = 7.9050`
    - `val_K_corr = 0.3662`

Interpretation:

- the smoke test was for pipeline validation, not performance judgment
- current formal roots are usable
- the project can proceed to formal long training on the 92-case official split

Independent test note:

- `test_0/test12` is now the formal test split root
- `test_cases.txt` is saved under `test_0/test12/test_cases.txt`

## Recent Stage Closure: Shape Data And Mixed Training

This section records the Apr 2026 stage closure. Do not treat these notes as a request to keep training. The current decision is to stop this stage and keep only the recommended branches below.

### Old-data branch conclusion

Current old-data recommendations:

- keep `baseline` as the default mainline reference
- keep `old_shape_best_total` as the strongest enhanced branch on the old data system
- stop further small-patch experiments in this stage

Best old-data enhanced branch:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_shape_finetune_10ep/Apr11_16-00-22_node01`

Best checkpoint:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_shape_finetune_10ep/Apr11_16-00-22_node01/stageB_finetune_multik/best_total_checkpoint.pth.tar`

Old `test12` export used as one reference:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test12/shape_visual_old_shape_best_total_skip_compare/best_k_export_20260413_232149`

Reference metrics on old `test12`:

| model | L2 | MSSSIM | block_mae | K_abs_err |
|---|---:|---:|---:|---:|
| old_shape_best_total | 0.006647 | 0.914597 | 0.024348 | 0.674667 |

Small modification directions tried but not kept as the best branch:

- Dice original / Dice A
- neighbor norm route
- single-path skip / gated skip
- multi-scale residual skip

These routes had local signals in some cases, but none consistently surpassed `old_shape_best_total` across quantitative metrics and manual comparison.

### New-shape data

Raw new-shape data root:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/datasets/dataset_mult_new_shapes_100`

Final split policy:

- `train / valid / test = 80 / 10 / 10`
- each case has 220 samples
- `data / model / truth1` are aligned
- required fields are readable:
  - `data/*.mat`: `E_obs`, `meta`
  - `model/*.mat`: `model1`
  - `truth1/*.mat`: `model3`
  - `K_true` can be recovered from `meta`

Split roots:

- train: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_new_shapes_100/train`
- valid: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_new_shapes_100/valid`
- test: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test_new_shapes_100`

The new-shape-only finetune confirmed that the new data can be learned by the current model.

New-shape-only run:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_new_shapes_100_finetune_round1/Apr16_14-52-30_node01`

New-shape-only export:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test_new_shapes_100/new_shapes_round1_best_total_export/best_k_export_20260416_163525`

Metrics on `test_new_shapes_100`:

| model | L2 | MSSSIM | block_mae | K_abs_err |
|---|---:|---:|---:|---:|
| new_shapes_round1 best_total | 0.007121 | 0.856907 | 0.024811 | 0.683391 |

Conclusion:

- expanding the shape distribution is a valid direction
- the new-shape dataset is readable, learnable, and useful for mixed training

### Mixed old+new data

Mixed data root:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/my_data/my_tomo_multik_mix_round1`

Mixed organization:

- old cases are linked as `old_case_xxxxx`
- new cases are linked as `new_case_xxxxx`
- symlinks are used; raw large files are not copied
- `data / model / truth1` names are aligned

Case counts:

| split | old cases | new cases | total cases |
|---|---:|---:|---:|
| train | 74 | 80 | 154 |
| valid | 9 | 10 | 19 |

The mixed tests must stay separate:

- old test: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test12`
- new test: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test_new_shapes_100`

#### mixed_round1

Current best mixed candidate:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_mix_old93_new100_round1/Apr16_20-25-02_node01`

Checkpoint:

`/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_mix_old93_new100_round1/Apr16_20-25-02_node01/stageB_finetune_multik/best_total_checkpoint.pth.tar`

Exports:

- old `test12`: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test12/mix_round1_best_total_export/best_k_export_20260417_083854`
- new `test_new_shapes_100`: `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/test_0/test_new_shapes_100/mix_round1_best_total_export/best_k_export_20260417_085530`

Metrics:

| test set | L2 | MSSSIM | block_mae | K_abs_err |
|---|---:|---:|---:|---:|
| old test12 | 0.006354 | 0.911943 | 0.021717 | 0.390480 |
| new test_new_shapes_100 | 0.007413 | 0.851836 | 0.022338 | 0.672144 |

Conclusion:

- no obvious regression on old `test12`
- clearly better than `old_shape_best_total` on the new test set
- best balanced mixed candidate in the current stage

#### Long mixed runs

Three long-run-related mixed branches must not be confused:

1. Interrupted 100ep run:

   `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_mix_old93_new100_100ep/Apr17_11-29-41_node01`

   - log was interrupted around epoch 41
   - not a clean complete run
   - has usable checkpoints, but should not be treated as the main clean result

2. `resume_from_last`:

   `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_mix_old93_new100_resume_from_last/Apr18_11-16-02_node01`

   - loaded the previous `last_checkpoint.pth.tar` weights
   - restarted a finetune run rather than strictly continuing epoch 41
   - early-stopped normally around epoch 29

3. `from_start_100ep_noes`:

   `/home/xsq/xsqdaima/my_project/my_git/gprinvnet1/model_multik_mix_old93_new100_from_start_100ep_noes/Apr18_22-12-29_node01`

   - clean long run restarted from the mixed starting point
   - evaluated as the main long-run comparison object

Long-run comparison:

Old `test12`:

| model | L2 | MSSSIM | block_mae | K_abs_err |
|---|---:|---:|---:|---:|
| mixed_round1 | 0.006354 | 0.911943 | 0.021717 | 0.390480 |
| resume_from_last | 0.006579 | 0.910063 | 0.020311 | 0.422744 |
| from_start_100ep_noes | 0.006550 | 0.910410 | 0.023423 | 0.440843 |
| old_shape_best_total | 0.006647 | 0.914597 | 0.024348 | 0.674667 |

New `test_new_shapes_100`:

| model | L2 | MSSSIM | block_mae | K_abs_err |
|---|---:|---:|---:|---:|
| mixed_round1 | 0.007413 | 0.851836 | 0.022338 | 0.672144 |
| resume_from_last | 0.007503 | 0.855146 | 0.020707 | 0.781920 |
| from_start_100ep_noes | 0.007465 | 0.855572 | 0.023458 | 0.806063 |
| old_shape_best_total | 0.008448 | 0.802566 | 0.042831 | 2.147783 |

Conclusion:

- `resume_from_last` and `from_start_100ep_noes` have local metric wins
- neither long-run route consistently surpasses `mixed_round1`
- `mixed_round1` remains the best balanced mixed candidate
- do not keep extending the current mixed recipe with more long-training patches

### Physics constraint audit

The current main training script is:

`tomo_main_multik_minimal.py`

The code does use a real physics-inspired compactness consistency loss during `stageB_finetune_multik`.

Actual training chain:

```text
network(observe, sparse_prior=compactness_truth)
  -> eps_pred, k_pred
  -> calculate_compactness_with_K(eps_pred, k_pred)
  -> c_pred
  -> compute_block_loss(c_pred, compactness_truth)
  -> total_loss = lambda_eps * loss_eps + lambda_block * loss_block + lambda_k * loss_k
  -> total_loss.backward()
  -> optimizer.step()
```

Key code locations:

- `tomo_main_multik_minimal.py`
  - `build_stage_configs()`: `stageB_finetune_multik` sets `use_block_supervision=True`
  - `compute_block_loss()`: fixed 3-block mean compactness loss
  - `run_stage()`: calls physics conversion, adds `loss_block` to `total_loss`, then calls backward
- `basic_function.py`
  - `calculate_compactness_with_K()`: `C = (sqrt(eps) - 1) * K`
- `tomo_model3.py`
  - `TomoNet.forward()`: returns `out1, eps_pred, K_eff`
- `tomo_dataset.py`
  - reads `truth1/model3` as compactness truth and returns `K_true` from `meta`

Important wording:

- acceptable: `physics-inspired compactness consistency loss`
- acceptable: `semi-physical regional compactness mean constraint`
- avoid overstating it as full Maxwell/PDE-constrained training

### Current stage closure

Final keepers:

- old-data strongest enhanced branch: `old_shape_best_total`
- mixed old+new branch candidate: `mixed_round1`

Stage decision:

- this stage can be closed
- do not continue long training with the same mixed recipe
- future work should start as a new stage with a redesigned sampling/training/evaluation plan, not as another patch on this stage

## Quick Start For A New Conversation

If a new conversation needs to continue quickly, it should know these 6 points first:

1. default model is `best_k_checkpoint`
2. current best training weights are `1.0 / 1.0 / 0.02`
3. `K_true` comes from `meta`, not from directory names
4. the 40 multi-condition cases are train/val only, not final test
5. current framework already learns non-collapsed K without structural redesign
6. update this README after every meaningful project operation
