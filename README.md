# Rollout Ops

**World-Model MLOps Control Plane: Cache-Aware Inference Fleet Orchestration, Distributional Seeded-Rollout CI Gate, Checkpoint Ancestry DAG, Bit-Reproducibility Auditor, and GPU-Hour Spend Attribution.**

- **Live Workbench:** <https://roboht.github.io/rollout-ops/>
- **Repository:** <https://github.com/RobOHt/rollout-ops>

![Rollout Ops — Cache-Aware Inference Fleet Control Plane](docs/uat/01-fleet-control-plane.png)

## Why This Exists

Operating multimodal Physical AI world models breaks standard LLM serving and scalar CI tooling in three concrete ways:

1. **Stateful per-rollout KV and latent caches:** Each interactive rollout binds a mutable encoder, transformer KV/RoPE, and decoder cache across consecutive autoregressive steps (`context_init` followed by `step[0..N]`), while parallel robot policy sweeps share expensive initial scene prefixes. Cache-blind or queue-only routers suffer cold scene-prefill misses, head-of-line blocking behind batch evaluation jobs, VRAM KV eviction storms, and session stalls on GPU card-freeze hangs.
2. **Distributional checkpoint quality over horizons:** Generative and embodied models exhibit bimodal tail regressions where mean policy success and mean error look clean while P95 late-horizon trajectory drift or physics contact penetrations spike (for example, FP8 video-tokenizer activation outliers or context-parallel temporal chunk seams).
3. **Bit-reproducibility and GPU-hour waste accounting:** Multi-node training on Blackwell clusters requires knowing precisely which stages of a run are bit-reproducible versus statistically bounded, tracking immutable code/data/checkpoint ancestry across Slurm preemptions, and isolating compute wasted on card-freeze hangs or synchronous checkpoint restarts.

## What Is Inside

### 1. Cache-Aware Inference Fleet Control Plane (`fleet_sim.py` / `fleetSim.ts`)
A discrete-event multi-GPU cluster simulator comparing four serving control-plane policies head-to-head on identical seeded traces across four presets (*Closed-Loop RL Policy Sweep*, *Mixed Teleop + Nightly Eval*, *GPU Card-Freeze & Graceful Drain*, and *VRAM KV-Cache Pressure Storm*):

| Preset | Policy | Cache Hit | TTFF P99 | Step P99 | SLA Miss | KV Evictions | Stalled Sessions |
|---|---|---:|---:|---:|---:|---:|---:|
| RL Policy Sweep (8 GPUs, 80ms SLA) | Round-Robin (Cache-Blind) | 30.1% | 1116.1 ms | 2094.3 ms | 80.1% | 818 | 0 |
| RL Policy Sweep | Least-Loaded (Queue-Only) | 95.7% | 250.9 ms | 201.6 ms | 8.8% | 0 | 0 |
| RL Policy Sweep | Prefix-Sticky (No Guard) | 99.0% | 232.2 ms | 239.1 ms | 49.5% | 0 | 0 |
| RL Policy Sweep | **Cache-Aware Control Plane** | **97.8%** | **189.2 ms** | **103.6 ms** | **5.9%** | **0** | **0** |
| Card-Freeze Failover (W1 hang @ 900ms) | Round-Robin / Least-Loaded | 40.2% / 82.0% | 693 / 480 ms | 805 / 456 ms | 62.9% / 8.1% | 268 / 0 | 42 / 36 |
| Card-Freeze Failover | **Cache-Aware Control Plane** | **97.2%** | **221.9 ms** | **173.5 ms** | **13.6%** | **0** | **0** |
| VRAM KV Storm (6 GPUs, 36GB KV) | Prefix-Sticky (No Guard) | 64.7% | 1137.1 ms | 1197.5 ms | 46.7% | 317 | 0 |
| VRAM KV Storm | **Cache-Aware Control Plane** | **97.6%** | **261.1 ms** | **200.0 ms** | **17.1%** | **9** | **0** |

The control plane combines scene-prefix locality with active-load hot-scene replication, VRAM KV-budget admission backpressure, interactive-step vs batch-prefill priority separation, compatible-chunk micro-batching, and fast 110 ms card-freeze circuit-breaker drain.

### 2. Distributional Checkpoint CI Gate & Visual Rollout Diff (`eval_gate.py` / `evalGate.ts`)

![Rollout Ops — Distributional Checkpoint CI Gate](docs/uat/02-distributional-ci-gate.png)

Evaluates 48-seed world-model rollout suites across four embodied domains (*Pick-and-Place Manipulation*, *Bipedal Locomotion*, *Urban Intersections*, *Multi-Contact Assembly*) using paired 1,000-resample bootstrap 95% confidence intervals, 1D Wasserstein-1 distance, two-sample Kolmogorov-Smirnov tests, and Mann-Whitney U tests:

- **`ckpt-142k` (FP8 Video Tokenizer Outlier):** Naive mean gate returns `PASS` (`Δmean = +0.031m`, `Δsuccess = -2.1 pp`), while the distributional gate returns `BLOCK` (`ΔP95 = +0.171m`, 95% CI `[+0.116, +0.192]m`, contact violations `+18.8 pp`, CLI exit code `1`).
- **`ckpt-143k` (BF16 Tokenizer Override + FP8 DiT):** Keeps video tokenizer/VAE in BF16 while DiT runs FP8; returns `PROMOTE` (`ΔP95 = -0.006m`, step latency `-21%`, CLI exit code `0`).
- **`ckpt-144k` (Megatron-Core CP Chunk-Seam Bug):** Detects temporal discontinuities at `t = 16, 32, 48` causing contact violations; returns `BLOCK`.
- **`ckpt-145k` (High-Gain Policy Distillation):** Surfaces moderate cornering divergence against real-hardware traces as `WARN` for visual review.

Includes a synchronized HTML5 Canvas rollout player comparing real-hardware traces, baseline checkpoints, and candidate checkpoints frame-by-frame with an interactive 61-step outlier/contact heatmap scrubber.

### 3. Experiment Ancestry DAG, Bit-Reproducibility Auditor & GPU Spend Ledger (`repro_audit.py` / `reproAudit.ts`)

![Rollout Ops — Ancestry DAG, Bit-Reproducibility Audit & GPU Spend](docs/uat/03-ancestry-repro-gpu.png)

- **Checkpoint Ancestry & Slurm Lifecycle:** Inspect full lineage (`git_sha`, dataset snapshot SHA, Slurm job ID, checkpoint parent chain) and interactively launch child runs, inject card-freeze/SDC or Slurm preemption faults, resume from tiered checkpoints, or kill jobs.
- **8-Stage Bit-Reproducibility Classifier:** Dynamically classifies data shards, weight init, forward GEMMs/attention, backward scatter/atomics, NCCL AllReduce/FSDP2, FP8/BF16 VAE scaling, checkpoint resume continuity, and seeded sim evaluation into `BIT-EXACT`, `STAT-BOUNDED`, or `NON-DET`, generating a copyable `sbatch` + `torchrun` + NCCL Flight Recorder manifest.
- **GPU-Hour & Waste Attribution Ledger:** Maps cluster hours and spend by team and run, isolating sync-checkpoint I/O and fault waste with live async-checkpoint savings estimates.

## CLI Usage (Zero-Dependency Python Package)

```bash
export PYTHONPATH=./python

# Compare all four serving policies on any workload preset
python -m rollout_ops fleet-sim --preset rl_policy_sweep
python -m rollout_ops fleet-sim --preset card_freeze_failover

# Run the distributional checkpoint CI gate (exits 1 on BLOCK, 0 on PROMOTE/WARN)
python -m rollout_ops eval-gate --scenario fp8_vae_outlier --format markdown
python -m rollout_ops eval-gate --scenario bf16_vae_fix --format json

# Audit bit-reproducibility and emit a Slurm/torchrun manifest
python -m rollout_ops repro-audit --preset strict_debug --manifest

# Compute cluster GPU-hour and wasted-compute attribution
python -m rollout_ops gpu-spend --rate 4.80
```

## Verification & Testing

Both runtimes share a bit-exact Mulberry32 PRNG and are verified against identical golden fixtures (`fixtures/parity_golden.json`):

```bash
# Python unit, invariant, statistical, and CLI exit-code tests (12 tests)
PYTHONPATH=./python pytest -v python/tests

# TypeScript typecheck, unit tests, and Python <-> TS numerical parity tests (11 tests)
npm run typecheck
npm test
npm run build
```

End-to-end acceptance testing was executed against the live GitHub Pages deployment across all three views, preset switches, fault injections, trajectory playback/scrubbing, DAG lifecycle mutations, reproducibility preset switching, and report exports (`docs/uat/`).
