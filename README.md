# Trajectory-Level Dual-Stream OEA

A multivariate time-series model predicting an independent direct-root probability for each observed channel and a system-wide anomaly probability at each observed time step. Eight independently parameterized Transformer blocks run once each in the order **0, 1, 2, 3, 4, 5, 6, 7**. At each call, every query token can read every strictly earlier patch of every other channel. The model has **11,002,946 trainable parameters** in its default configuration. [Method and equations](docs/METHOD.md) · [Model configuration](docs/architecture.json)

## Branches and checkpoints

| Branch | Architecture ID | Encoder | Trainable parameters |
|---|---|---|---:|
| `main` | `trajectory-level-dual-stream-oea-8x1-v1` | Eight independent blocks, one pass | 11,002,946 |
| [`looped-4x2`](https://github.com/ayumurephael/Trajectory-Level-Dual-Stream-OEA/tree/looped-4x2) | `looped-trajectory-level-oea-4x2-v1` | Four independent blocks, two passes | 8,632,130 |

Train and evaluate each model using the branch and configuration recorded in its checkpoint. Use separate output directories for the two architectures. The current training campaign targets the four-block, two-pass model. The commands below reproduce a fresh eight-block run on `main`.

## Install and verify

Use Python 3.10+ and install a PyTorch build appropriate for your device. The Python namespace `shifted_attention` preserves compatibility with the training and evaluation tools.

```sh
python -m pip install -e '.[test,benchmarks,industrial]'
python -m pytest -q
```

The tests cover the dense attention oracle and gradients, strict history support, clock prefixes, missing observations, channel permutation, both task heads, serialization and the eight independent parameter sets. CUDA tests compare the Triton forward and backward kernels with the PyTorch reference on compatible hardware. [Attention tests](tests/test_history_attention.py) · [Model tests](tests/test_model.py)

## Score one window

The minimal example uses normalized synthetic values. In real data, set `observed=False` at missing values, `channel_valid=False` for padding channels and `row_valid=False` for padding rows. Keep real clock values in their physical order. A provided run checkpoint contains the exact `model_config` and `model` state dictionary.

```python
import json
from pathlib import Path
import torch
from shifted_attention.config import ModelConfig
from shifted_attention.model import TrajectoryLevelOEA

config = ModelConfig(**json.loads(Path("docs/architecture.json").read_text()))
model = TrajectoryLevelOEA(config).eval()
# For trained predictions, replace the two lines above with:
# ckpt = torch.load("runs/oea-8x1/best.pt", map_location="cpu", weights_only=False)
# model = TrajectoryLevelOEA(ModelConfig(**ckpt["model_config"])).eval()
# model.load_state_dict(ckpt["model"], strict=True)

values = torch.randn(1, 64, 4)                         # [B,T,N]
observed = torch.isfinite(values)
clock = torch.arange(64, dtype=torch.float64)[None, :] # [B,T]
channel_valid = torch.ones(1, 4, dtype=torch.bool)     # [B,N]
row_valid = torch.ones(1, 64, dtype=torch.bool)        # [B,T]
with torch.inference_mode():
    out = model(values, observed, clock, channel_valid, row_valid)
roots = out["root_logits"].sigmoid().masked_fill(~out["root_valid"], torch.nan)
points = out["anomaly_logits"].sigmoid().masked_fill(~out["anomaly_valid"], torch.nan)
assert roots.shape == (1, 4) and points.shape == (1, 64)
```

Rank valid channels in descending root probability. Multiple channels may be direct roots. The two output masks distinguish absent evidence from a low model score. Patchification makes the point scores suitable for offline detection because each score can use observations from elsewhere within its own eight-sample patch.

## Train and resume

Generate or mount the released `sster-direct-state-20261125-v1` corpus. The round-one training edition, `round1-1680k-v1`, contains 1,680,000 windows, with 240,000 at each channel count in {1, 4, 8, 16, 32, 64, 128}. Both the validation and test releases contain 336,000 windows. Each split directory under `data/synthetic/` must contain its generator-issued `_SUCCESS`, `audit.json`, `manifest.jsonl` and the referenced shards. The first run writes a reader index under each split. The reader verifies release metadata and uses byte offsets to load each window. [Data generator](https://github.com/ayumurephael/Data-Generator) · [Reader](shifted_attention/data.py)

```sh
torchrun --standalone --nproc-per-node=6 -m shifted_attention.train \
  --dataset data/synthetic --output runs/oea-8x1 --seed 17 \
  --unique-blocks 8 --loops 1 --steps 24000 --warmup 3000 --interval 2000 \
  --global-batch 24 --microbatch 1 --eval-batch 1
```

This six-GPU command accumulates four microbatches of one window on each rank per optimizer update. The CLI also supports its default of four windows per rank in one microbatch when memory allows. Keep `global_batch / world_size` divisible by the microbatch. The schedule consumes 576,000 nominal window presentations. A globally empty supervision batch advances the data cursor without an optimizer update. Append `--resume` to the same command to restore the latest saved step, optimizer, data cursor, exposure counts and per-rank RNG states. Keep the data manifests, architecture, world size, seed and schedule consistent with the saved contract.

Each selection interval and the last step produce a numbered checkpoint such as `step-002000.pt` after validation. `latest.pt` tracks the most recent checkpoint and `best.pt` tracks the highest selection score. Ties retain the earlier step. The trainer runs to the specified step limit. After training, the selected checkpoint is calibrated on the other validation half and evaluated on the synthetic test split. The run directory contains `selection-*.json`, `calibration.json`, `synthetic-test.json`, `run.json`, `parameter-ledger.json`, `performance.json` and `complete.json`. [Training loop](shifted_attention/train.py) · [Validation and calibration](shifted_attention/validation.py)

## Evaluate on observed series

The TSAD commands fetch and verify the official series and scoring code, then run both univariate and multivariate panels. The example RCA command uses the release ledger generated by the MSDS direct-service adapter.

```sh
oea-evaluate prepare --data data/real --assets tsad msds-services
oea-evaluate tsb --checkpoint runs/oea-8x1/best.pt --data data/real --output results/tsb --split both
oea-evaluate timercd --checkpoint runs/oea-8x1/best.pt --data data/real --output results/timercd --split both
oea-evaluate rca --checkpoint runs/oea-8x1/best.pt --data data/real \
  --ledger data/real/rca/msds-direct-service-logs.json --output results/msds
```

| Protocol | Evaluated series or events | OEA window / stride |
|---|---|---|
| TSB-AD Eva | 350 univariate and 180 multivariate series, scored over the retained recording | 2,048 / 1,024 |
| TimeRCD Table 1 | 700 univariate and 68 multivariate series, scored after the designated prefix | 5,000 / 2,500 |
| Given-event RCA | Release-specific event ledger, direct targets and eligible candidates | 512 / 128 within each event |

TSAD averages overlapping valid logits before applying sigmoid. RCA takes each channel’s maximum valid window probability over the event. To also score detected events, pass the numeric `threshold` from the model’s source `calibration.json` as `--threshold`. Use `oea-evaluate industrial --spec SPEC.json --data data/real` for release-specific SWaT/WADI event specifications and authorized local observations. The RCA runner writes per-event scores and coverage alongside aggregate results. [TSAD protocol](shifted_attention/evaluation/tsad.py) · [Industrial adapter](shifted_attention/evaluation/adapters.py) · [RCA scorer](shifted_attention/evaluation/rca.py)

## Sources

Pretraining uses the project’s SCM data generator. The loader, task readouts and benchmark adapters build on the earlier dual-stream model. The TSAD protocols follow the authors’ TimeRCD and TSB-AD repositories. Pooling by Multihead Attention (PMA) follows Set Transformer. The implementation uses the Apache 2.0 license. External datasets and benchmark code retain their upstream terms. [Previous dual-stream implementation](https://github.com/ayumurephael/Shifted_Attention) · [TimeRCD](https://github.com/thu-sail-lab/Time-RCD) · [TSB-AD](https://github.com/TheDatumOrg/TSB-AD) · [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) · [License](LICENSE)
