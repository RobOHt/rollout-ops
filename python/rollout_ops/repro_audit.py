"""Experiment ancestry DAG, bit-reproducibility auditor, Slurm manifest generator, and GPU-hour attribution.

Matches src/engine/reproAudit.ts numerically for cross-language parity.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List


def _r2(v: float) -> float:
    return math.floor(v * 100.0 + 0.5) / 100.0


DEFAULT_RUNS: List[Dict[str, Any]] = [
    {
        "runId": "wm-pretrain-v1",
        "parentRunId": None,
        "parentCheckpoint": None,
        "checkpointId": "ckpt-120k",
        "team": "World Models",
        "gitSha": "a1c4f92",
        "datasetSnapshot": "ego-umi-teleop-v4@sha256:9f31b8",
        "slurmJobId": "482104",
        "nodes": 16,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "completed",
        "precision": "bf16",
        "productiveGpuHours": 9840.0,
        "evalGpuHours": 640.0,
        "checkpointIoGpuHours": 420.0,
        "wastedGpuHours": 512.0,
        "wasteReason": "Node-11 card-freeze hang (NCCL watchdog timeout before async checkpointing)",
        "asyncCheckpointing": False,
        "checkpointCadenceMin": 90,
        "recoveryTimeMin": 68,
    },
    {
        "runId": "wm-midtrain-64k",
        "parentRunId": "wm-pretrain-v1",
        "parentCheckpoint": "ckpt-120k",
        "checkpointId": "ckpt-140k",
        "team": "World Models",
        "gitSha": "d84e21a",
        "datasetSnapshot": "ego-umi-teleop-v4.1@sha256:4a10de",
        "slurmJobId": "483910",
        "nodes": 16,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "completed",
        "precision": "bf16",
        "productiveGpuHours": 6400.0,
        "evalGpuHours": 520.0,
        "checkpointIoGpuHours": 140.0,
        "wastedGpuHours": 128.0,
        "wasteReason": "Slurm preemption + tiered async checkpoint resume",
        "asyncCheckpointing": True,
        "checkpointCadenceMin": 30,
        "recoveryTimeMin": 6,
    },
    {
        "runId": "wm-fp8-ablation-142k",
        "parentRunId": "wm-midtrain-64k",
        "parentCheckpoint": "ckpt-140k",
        "checkpointId": "ckpt-142k",
        "team": "ML Performance",
        "gitSha": "9f2a4c1",
        "datasetSnapshot": "ego-umi-teleop-v4.1@sha256:4a10de",
        "slurmJobId": "485202",
        "nodes": 8,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "blocked_ci",
        "precision": "fp8_delayed",
        "productiveGpuHours": 1920.0,
        "evalGpuHours": 256.0,
        "checkpointIoGpuHours": 48.0,
        "wastedGpuHours": 384.0,
        "wasteReason": "Blocked in CI: FP8 video tokenizer activation outlier tail drift",
        "asyncCheckpointing": True,
        "checkpointCadenceMin": 30,
        "recoveryTimeMin": 5,
    },
    {
        "runId": "wm-bf16-vae-143k",
        "parentRunId": "wm-midtrain-64k",
        "parentCheckpoint": "ckpt-140k",
        "checkpointId": "ckpt-143k",
        "team": "ML Performance",
        "gitSha": "3e8d7b0",
        "datasetSnapshot": "ego-umi-teleop-v4.1@sha256:4a10de",
        "slurmJobId": "486018",
        "nodes": 8,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "promoted",
        "precision": "bf16_vae_fp8_dit",
        "productiveGpuHours": 2180.0,
        "evalGpuHours": 288.0,
        "checkpointIoGpuHours": 52.0,
        "wastedGpuHours": 44.0,
        "wasteReason": "Single-rank transient IB link flap (auto-requeued)",
        "asyncCheckpointing": True,
        "checkpointCadenceMin": 20,
        "recoveryTimeMin": 4,
    },
    {
        "runId": "wm-cp-refactor-144k",
        "parentRunId": "wm-midtrain-64k",
        "parentCheckpoint": "ckpt-140k",
        "checkpointId": "ckpt-144k",
        "team": "Simulation",
        "gitSha": "c17b905",
        "datasetSnapshot": "ego-umi-teleop-v4.1@sha256:4a10de",
        "slurmJobId": "486441",
        "nodes": 8,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "blocked_ci",
        "precision": "bf16",
        "productiveGpuHours": 1460.0,
        "evalGpuHours": 224.0,
        "checkpointIoGpuHours": 36.0,
        "wastedGpuHours": 310.0,
        "wasteReason": "Blocked in CI: Megatron-Core CP chunk-seam contact violations",
        "asyncCheckpointing": True,
        "checkpointCadenceMin": 30,
        "recoveryTimeMin": 5,
    },
    {
        "runId": "wm-sft-manip-145k",
        "parentRunId": "wm-bf16-vae-143k",
        "parentCheckpoint": "ckpt-143k",
        "checkpointId": "ckpt-145k",
        "team": "Robotics",
        "gitSha": "6a51e2f",
        "datasetSnapshot": "manip-hw-traces-v2@sha256:71cd04",
        "slurmJobId": "487190",
        "nodes": 8,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "running",
        "precision": "bf16_vae_fp8_dit",
        "productiveGpuHours": 1240.0,
        "evalGpuHours": 192.0,
        "checkpointIoGpuHours": 30.0,
        "wastedGpuHours": 64.0,
        "wasteReason": "Minor Ray Data worker OOM retry",
        "asyncCheckpointing": True,
        "checkpointCadenceMin": 20,
        "recoveryTimeMin": 4,
    },
    {
        "runId": "wm-rl-closedloop-146k",
        "parentRunId": "wm-bf16-vae-143k",
        "parentCheckpoint": "ckpt-143k",
        "checkpointId": "ckpt-146k",
        "team": "Simulation",
        "gitSha": "8b30f11",
        "datasetSnapshot": "isaac-lab-closedloop-v3@sha256:c09a72",
        "slurmJobId": "487512",
        "nodes": 4,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "running",
        "precision": "bf16_vae_fp8_dit",
        "productiveGpuHours": 860.0,
        "evalGpuHours": 320.0,
        "checkpointIoGpuHours": 24.0,
        "wastedGpuHours": 96.0,
        "wasteReason": "Isaac Lab rollout seed mismatch rerun",
        "asyncCheckpointing": True,
        "checkpointCadenceMin": 15,
        "recoveryTimeMin": 3,
    },
    {
        "runId": "wm-data-dedup-curate",
        "parentRunId": None,
        "parentCheckpoint": None,
        "checkpointId": "ds-v4.2",
        "team": "ML Data",
        "gitSha": "4e19a8c",
        "datasetSnapshot": "raw-ego-umi-320tb@sha256:1b84ff",
        "slurmJobId": "484775",
        "nodes": 4,
        "gpusPerNode": 8,
        "gpuModel": "B200",
        "status": "completed",
        "precision": "bf16",
        "productiveGpuHours": 780.0,
        "evalGpuHours": 96.0,
        "checkpointIoGpuHours": 28.0,
        "wastedGpuHours": 142.0,
        "wasteReason": "Unindexed VGGT pose-estimation backfill retry",
        "asyncCheckpointing": True,
        "checkpointCadenceMin": 30,
        "recoveryTimeMin": 5,
    },
]

REPRO_PRESETS: Dict[str, Dict[str, Any]] = {
    "strict_debug": {
        "id": "strict_debug",
        "name": "Bit-Reproducible Bisect",
        "description": "Strict deterministic configuration for reproducing a single NaN, step-time, or kernel bug across reruns.",
        "config": {
            "fixedSeeds": True,
            "deterministicAlgorithms": True,
            "cublasWorkspace": True,
            "cudnnBenchmark": False,
            "precision": "bf16",
            "elasticWorldSize": False,
            "ncclDeterministic": True,
            "deterministicDataShards": True,
            "cudaGraphs": True,
            "checkpointFullRngAndScaler": True,
        },
    },
    "production_frontier": {
        "id": "production_frontier",
        "name": "Production Blackwell Frontier",
        "description": "Balanced large-scale run: BF16 VAE + FP8 DiT, elastic Slurm recovery, deterministic shards, and full RNG/scaler checkpoints.",
        "config": {
            "fixedSeeds": True,
            "deterministicAlgorithms": False,
            "cublasWorkspace": True,
            "cudnnBenchmark": False,
            "precision": "bf16_vae_fp8_dit",
            "elasticWorldSize": True,
            "ncclDeterministic": False,
            "deterministicDataShards": True,
            "cudaGraphs": True,
            "checkpointFullRngAndScaler": True,
        },
    },
    "fragile_ad_hoc": {
        "id": "fragile_ad_hoc",
        "name": "Fragile Ad-Hoc Run",
        "description": "Unpinned Ray Data shuffle, weights-only checkpoints, global FP8 delayed scaling, and non-deterministic kernels.",
        "config": {
            "fixedSeeds": False,
            "deterministicAlgorithms": False,
            "cublasWorkspace": False,
            "cudnnBenchmark": True,
            "precision": "fp8_delayed",
            "elasticWorldSize": True,
            "ncclDeterministic": False,
            "deterministicDataShards": False,
            "cudaGraphs": False,
            "checkpointFullRngAndScaler": False,
        },
    },
}


def get_ancestry_chain(runs: List[Dict[str, Any]], run_id: str) -> List[Dict[str, Any]]:
    by_id = {r["runId"]: r for r in runs}
    chain: List[Dict[str, Any]] = []
    seen = set()
    cur = by_id.get(run_id)
    while cur is not None and cur["runId"] not in seen:
        seen.add(cur["runId"])
        chain.append(cur)
        pid = cur.get("parentRunId")
        cur = by_id.get(pid) if pid else None
    chain.reverse()
    return chain


def audit_reproducibility(config: Dict[str, Any]) -> Dict[str, Any]:
    fixed_seeds = bool(config["fixedSeeds"])
    det_algos = bool(config["deterministicAlgorithms"])
    cublas_ws = bool(config["cublasWorkspace"])
    cudnn_bench = bool(config["cudnnBenchmark"])
    precision = str(config["precision"])
    elastic = bool(config["elasticWorldSize"])
    nccl_det = bool(config["ncclDeterministic"])
    det_shards = bool(config["deterministicDataShards"])
    cuda_graphs = bool(config["cudaGraphs"])
    full_ckpt = bool(config["checkpointFullRngAndScaler"])

    stages: List[Dict[str, Any]] = []

    # 1. Data Shard & Batch Ordering
    if fixed_seeds and det_shards:
        s1_status = "bit_reproducible"
        s1_why = "Pinned shard manifest hash + deterministic per-rank sampler yields exact identical micro-batches."
        s1_mech = "Immutable dataset snapshot ID with deterministic index permutation and explicit DataLoader worker seeds."
        s1_mit = "Keep shard manifest SHA locked in experiment DB."
    elif det_shards:
        s1_status = "statistically_reproducible"
        s1_why = "Shard order is pinned, but unseeded host/worker RNG varies augmentation draws."
        s1_mech = "Unpinned PYTHONHASHSEED / worker RNG shifts crop and temporal-jitter draws."
        s1_mit = "Enable fixedSeeds (PYTHONHASHSEED + worker_init_fn)."
    else:
        s1_status = "non_deterministic"
        s1_why = "Async Ray Data / multi-worker prefetch emits batches in race-dependent completion order."
        s1_mech = "Worker arrival races reorder gradient accumulation steps across otherwise identical runs."
        s1_mit = "Pin deterministicDataShards and log exact sample cursor per checkpoint."
    stages.append(
        {
            "stageId": "data_shards",
            "name": "Data Shard & Batch Ordering",
            "status": s1_status,
            "why": s1_why,
            "hardwareOrNumericMechanism": s1_mech,
            "mitigation": s1_mit,
        }
    )

    # 2. Model & Optimizer Initialization
    if fixed_seeds:
        s2_status = "bit_reproducible"
        s2_why = "Weight init, dropout masks, and AdamW state start from identical bit patterns on every rank."
        s2_mech = "Seeded CPU/CUDA Philox RNG streams produce bit-exact parameter tensors for fixed TP/FSDP sharding."
        s2_mit = "Record per-rank seed offset = base_seed + rank."
    else:
        s2_status = "non_deterministic"
        s2_why = "Entropy-seeded parameter initialization diverges from step 0."
        s2_mech = "Unseeded CUDA RNG creates independent initial weight trajectories."
        s2_mit = "Enable fixedSeeds across torch, numpy, Python, and CUDA."
    stages.append(
        {
            "stageId": "model_init",
            "name": "Model & Optimizer Initialization",
            "status": s2_status,
            "why": s2_why,
            "hardwareOrNumericMechanism": s2_mech,
            "mitigation": s2_mit,
        }
    )

    # 3. Forward GEMM & Attention Kernels
    if det_algos and cublas_ws and not cudnn_bench and precision in ("fp32", "bf16"):
        s3_status = "bit_reproducible"
        s3_why = "Fixed cuBLAS workspace and disabled cuDNN autotuning enforce identical reduction tile ordering."
        s3_mech = "CUBLAS_WORKSPACE_CONFIG=:4096:8 prevents split-K atomic races; deterministic FlashAttention kernel selected."
        s3_mit = "Keep strict kernel flags during bisect runs."
    elif cublas_ws and not cudnn_bench:
        s3_status = "statistically_reproducible"
        s3_why = "Forward GEMMs are stable, though fast attention or low-precision kernels allow ULP-level drift."
        s3_mech = "Floating-point non-associativity ((a+b)+c != a+(b+c)) in parallel warp reductions introduces 1-ULP variance."
        s3_mit = "Enable deterministicAlgorithms and bf16/fp32 for bit-exact debugging."
    else:
        s3_status = "non_deterministic"
        s3_why = "cuDNN autotuner and dynamic split-K GEMM workspaces pick different kernels depending on GPU thermal/clock timing."
        s3_mech = "Benchmark kernel selection races plus split-K parallel accumulation vary output bits run-to-run."
        s3_mit = "Set cudnn.benchmark=False and CUBLAS_WORKSPACE_CONFIG=:4096:8."
    stages.append(
        {
            "stageId": "forward_kernels",
            "name": "Forward GEMM & Attention Kernels",
            "status": s3_status,
            "why": s3_why,
            "hardwareOrNumericMechanism": s3_mech,
            "mitigation": s3_mit,
        }
    )

    # 4. Backward Scatter / Atomic Reductions
    if det_algos:
        s4_status = "bit_reproducible"
        s4_why = "PyTorch enforces deterministic backward algorithms and raises on unsafe atomicAdd kernels."
        s4_mech = "Replaces non-deterministic scatter_add_/index_add_/conv3d_bwd atomics with deterministic radix/segmented scans."
        s4_mit = "Accept ~8% throughput overhead only when bisecting."
    else:
        s4_status = "statistically_reproducible"
        s4_why = "Backward video conv3d and scatter_add_ use parallel GPU atomicAdd with scheduling-dependent summation order."
        s4_mech = "Thread-block completion order on Blackwell SMs changes floating-point rounding in dW/dX gradients (~1e-6 per step, compounding over 10k steps)."
        s4_mit = "Toggle torch.use_deterministic_algorithms(True) for bit-exact repro."
    stages.append(
        {
            "stageId": "backward_atomics",
            "name": "Backward Scatter & Atomic Reductions",
            "status": s4_status,
            "why": s4_why,
            "hardwareOrNumericMechanism": s4_mech,
            "mitigation": s4_mit,
        }
    )

    # 5. Multi-Node NCCL AllReduce / FSDP2
    if not elastic and nccl_det:
        s5_status = "bit_reproducible"
        s5_why = "Fixed world size with pinned NCCL_ALGO=Ring preserves identical cross-node reduction order."
        s5_mech = "Static NVLink + InfiniBand ring topology executes identical parenthesization on every step."
        s5_mit = "Capture NCCL_ALGO, NCCL_PROTO, and rank topology in run metadata."
    elif not elastic:
        s5_status = "statistically_reproducible"
        s5_why = "Fixed world size bounds variance, but auto-tuned NCCL tree/ring selection can shift reduction order."
        s5_mech = "NCCL dynamically selects Ring vs Tree across message sizes, altering floating-point reduction associativity."
        s5_mit = "Pin NCCL_ALGO=Ring and NCCL_PROTO=Simple for deterministic multi-node bisects."
    else:
        s5_status = "non_deterministic"
        s5_why = "Elastic world-size changes after node replacement alter gradient accumulation topology and reduction trees."
        s5_mech = "Changing global rank count or DP/FSDP shard layout alters floating-point reduction order and batch-norm/per-rank stats."
        s5_mit = "Freeze world_size for bisect runs; keep distributional CI gates for elastic production runs."
    stages.append(
        {
            "stageId": "nccl_collectives",
            "name": "Multi-Node NCCL AllReduce / FSDP2",
            "status": s5_status,
            "why": s5_why,
            "hardwareOrNumericMechanism": s5_mech,
            "mitigation": s5_mit,
        }
    )

    # 6. Low-Precision Scaling & Video VAE / Tokenizer
    if precision in ("fp32", "bf16"):
        s6_status = "bit_reproducible" if (det_algos and not cudnn_bench) else "statistically_reproducible"
        s6_why = f"{precision.upper()} avoids delayed amax scaling-factor feedback loops in video tokenizer and VAE layers."
        s6_mech = "Wide exponent dynamic range absorbs spatial/temporal activation outliers without saturating."
        s6_mit = "Baseline reference precision for validating lower-bit recipes."
    elif precision == "bf16_vae_fp8_dit":
        s6_status = "statistically_reproducible"
        s6_why = "BF16 video tokenizer/VAE isolates activation outliers while FP8 DiT accelerates matmuls with bounded drift."
        s6_mech = "Keeps high-kurtosis VAE channels in BF16; DiT blockwise FP8 exhibits tiny quantization rounding variance."
        s6_mit = "Always checkpoint FP8 amax history alongside optimizer state and gate on P95 rollout drift."
    else:
        s6_status = "non_deterministic"
        s6_why = f"Global {precision.upper()} exposes video tokenizer/VAE activation outliers to scaling-factor and accumulation divergence."
        s6_mech = "Single-step activation spikes saturate delayed amax history buffers, causing runaway bimodal rollout drift after resume."
        s6_mit = "Switch to bf16_vae_fp8_dit so video tokenizer and VAE layers stay in BF16."
    stages.append(
        {
            "stageId": "precision_vae",
            "name": "Low-Precision Scaling & Video VAE",
            "status": s6_status,
            "why": s6_why,
            "hardwareOrNumericMechanism": s6_mech,
            "mitigation": s6_mit,
        }
    )

    # 7. Preemption & Checkpoint Resume Continuity
    if full_ckpt and det_shards and not elastic:
        s7_status = "bit_reproducible"
        s7_why = "Checkpoint persists weights, optimizer, per-rank CUDA RNG, DataLoader cursor, and FP8 scaler state."
        s7_mech = "Resumed trajectory matches uninterrupted training bit-for-bit across Slurm preemptions."
        s7_mit = "Verify with a 50-step uninterrupted vs kill-and-resume parity test in CI."
    elif full_ckpt:
        s7_status = "statistically_reproducible"
        s7_why = "Full RNG and scaler states are saved, though elastic topology or async shard ordering creates minor post-resume divergence."
        s7_mech = "Prevents loss spikes on resume, keeping checkpoint quality within distributional CI tolerances."
        s7_mit = "Persist deterministic shard cursors alongside tiered async checkpoints."
    else:
        s7_status = "non_deterministic"
        s7_why = "Weights-only checkpoints reset CUDA RNG, DataLoader cursors, and FP8 amax history on every Slurm resume."
        s7_mech = "Replaying seen shards or dropping delayed scaling state causes step discontinuities and irreproducible curves."
        s7_mit = "Enable checkpointFullRngAndScaler in async tiered checkpoint writer."
    stages.append(
        {
            "stageId": "ckpt_resume",
            "name": "Preemption & Checkpoint Resume",
            "status": s7_status,
            "why": s7_why,
            "hardwareOrNumericMechanism": s7_mech,
            "mitigation": s7_mit,
        }
    )

    # 8. Seeded Rollout & Physics Sim CI Evaluation
    if fixed_seeds and cuda_graphs and precision != "fp8_delayed" and precision != "nvfp4":
        s8_status = "bit_reproducible" if det_algos else "statistically_reproducible"
        s8_why = "Fixed rollout seeds + static CUDA Graph shapes keep closed-loop Isaac Lab / world-model trajectories replayable."
        s8_mech = "Static graph capture fixes tensor layouts and autoregressive step order; seeded physics substeps stay aligned."
        s8_mit = "Gate every checkpoint on 48-seed distributional CI (bootstrap P95 + W1 + KS)."
    elif fixed_seeds:
        s8_status = "statistically_reproducible"
        s8_why = "Seeds are fixed, but dynamic graph shapes or low-precision outlier variance shifts tail rollout divergence."
        s8_mech = "Autoregressive error compounds exponentially across 60 frames when step-level rounding drifts."
        s8_mit = "Capture static CUDA Graphs for fixed rollout resolutions and enforce distributional CI gates."
    else:
        s8_status = "non_deterministic"
        s8_why = "Unseeded rollout evaluation prevents paired baseline-vs-candidate comparisons across CI commits."
        s8_mech = "Variance across unaligned initial scenes masks true checkpoint regressions."
        s8_mit = "Pin a deterministic 48-seed suite manifest in CI."
    stages.append(
        {
            "stageId": "seeded_eval",
            "name": "Seeded Rollout & Sim Evaluation",
            "status": s8_status,
            "why": s8_why,
            "hardwareOrNumericMechanism": s8_mech,
            "mitigation": s8_mit,
        }
    )

    bit_count = sum(1 for st in stages if st["status"] == "bit_reproducible")
    stat_count = sum(1 for st in stages if st["status"] == "statistically_reproducible")
    nondet_count = sum(1 for st in stages if st["status"] == "non_deterministic")

    score = int(math.floor(((bit_count * 100.0 + stat_count * 62.0 + nondet_count * 12.0) / len(stages)) + 0.5))
    if nondet_count == 0 and bit_count >= 7:
        verdict = "BIT_REPRODUCIBLE"
    elif nondet_count <= 1 and score >= 62:
        verdict = "STATISTICALLY_BOUNDED"
    else:
        verdict = "DRIFT_RISK"

    overhead = 0.0
    if det_algos:
        overhead += 8.5
    if not cudnn_bench:
        overhead += 3.5
    if nccl_det:
        overhead += 4.0
    if precision == "fp32":
        overhead += 45.0
    elif precision == "bf16":
        overhead += 14.0
    if not cuda_graphs:
        overhead += 9.0

    return {
        "config": dict(config),
        "stages": stages,
        "summary": {
            "bitReproCount": bit_count,
            "statReproCount": stat_count,
            "nonDetCount": nondet_count,
            "reproScore": score,
            "overallVerdict": verdict,
            "estimatedThroughputOverheadPct": _r2(overhead),
        },
        "slurmManifest": generate_slurm_manifest(config, "wm-rollout-train"),
    }


def generate_slurm_manifest(config: Dict[str, Any], run_name: str = "wm-rollout-train") -> str:
    precision = str(config["precision"])
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={run_name}",
        "#SBATCH --nodes=8",
        "#SBATCH --gpus-per-node=8",
        "#SBATCH --partition=b200-train",
        "#SBATCH --requeue",
        "#SBATCH --signal=B:USR1@180",
        "",
        "set -euo pipefail",
        f"export PYTHONHASHSEED={'2026' if config['fixedSeeds'] else 'random'}",
        f"export CUBLAS_WORKSPACE_CONFIG={':4096:8' if config['cublasWorkspace'] else ''}",
        f"export TORCH_CUDNN_BENCHMARK={'1' if config['cudnnBenchmark'] else '0'}",
        f"export TORCH_DETERMINISTIC={'1' if config['deterministicAlgorithms'] else '0'}",
        f"export NCCL_ALGO={'Ring' if config['ncclDeterministic'] else 'AUTO'}",
        f"export NCCL_PROTO={'Simple' if config['ncclDeterministic'] else 'AUTO'}",
        "export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576  # NCCL flight recorder for card-freeze triage",
        "export TORCH_NCCL_ASYNC_ERROR_HANDLING=1",
        "",
        "srun torchrun \\",
        f"  --nnodes={'$SLURM_NNODES' if config['elasticWorldSize'] else '8'} \\",
        "  --nproc-per-node=8 \\",
        "  train_world_model.py \\",
        f"  --precision {precision} \\",
        f"  --deterministic-shards {'true' if config['deterministicDataShards'] else 'false'} \\",
        f"  --cuda-graphs {'true' if config['cudaGraphs'] else 'false'} \\",
        f"  --async-tiered-ckpt true \\",
        f"  --ckpt-save-rng-and-scaler {'true' if config['checkpointFullRngAndScaler'] else 'false'} \\",
        "  --eval-ci-suite seeded_48_rollouts",
    ]
    return "\n".join(lines)


def compute_gpu_attribution(
    runs: List[Dict[str, Any]], gpu_hourly_rate_usd: float = 4.80
) -> Dict[str, Any]:
    team_acc: Dict[str, Dict[str, Any]] = {}
    by_run: List[Dict[str, Any]] = []

    tot_prod = 0.0
    tot_eval = 0.0
    tot_ckpt = 0.0
    tot_waste = 0.0
    async_savings = 0.0

    for r in runs:
        prod = float(r["productiveGpuHours"])
        ev = float(r["evalGpuHours"])
        ck = float(r["checkpointIoGpuHours"])
        wa = float(r["wastedGpuHours"])
        total = prod + ev + ck + wa

        tot_prod += prod
        tot_eval += ev
        tot_ckpt += ck
        tot_waste += wa

        if not r["asyncCheckpointing"]:
            # Adopting async tiered checkpoints + fast card-freeze drain reclaims ~65% of checkpoint IO + hang waste
            async_savings += ck * 0.65 + wa * 0.60

        team = str(r["team"])
        if team not in team_acc:
            team_acc[team] = {
                "team": team,
                "runCount": 0,
                "productiveGpuHours": 0.0,
                "evalGpuHours": 0.0,
                "checkpointIoGpuHours": 0.0,
                "wastedGpuHours": 0.0,
                "totalGpuHours": 0.0,
            }
        ta = team_acc[team]
        ta["runCount"] += 1
        ta["productiveGpuHours"] += prod
        ta["evalGpuHours"] += ev
        ta["checkpointIoGpuHours"] += ck
        ta["wastedGpuHours"] += wa
        ta["totalGpuHours"] += total

        by_run.append(
            {
                "runId": r["runId"],
                "checkpointId": r["checkpointId"],
                "team": team,
                "status": r["status"],
                "nodes": r["nodes"],
                "gpusPerNode": r["gpusPerNode"],
                "totalGpuHours": _r2(total),
                "productiveGpuHours": _r2(prod),
                "evalGpuHours": _r2(ev),
                "checkpointIoGpuHours": _r2(ck),
                "wastedGpuHours": _r2(wa),
                "wastePct": _r2((wa / max(1.0, total)) * 100.0),
                "totalCostUsd": _r2(total * gpu_hourly_rate_usd),
                "wastedCostUsd": _r2(wa * gpu_hourly_rate_usd),
                "wasteReason": r["wasteReason"],
            }
        )

    by_team: List[Dict[str, Any]] = []
    for t in team_acc.values():
        tot = t["totalGpuHours"]
        eff = ((t["productiveGpuHours"] + t["evalGpuHours"]) / max(1.0, tot)) * 100.0
        by_team.append(
            {
                "team": t["team"],
                "runCount": t["runCount"],
                "productiveGpuHours": _r2(t["productiveGpuHours"]),
                "evalGpuHours": _r2(t["evalGpuHours"]),
                "checkpointIoGpuHours": _r2(t["checkpointIoGpuHours"]),
                "wastedGpuHours": _r2(t["wastedGpuHours"]),
                "totalGpuHours": _r2(tot),
                "efficiencyPct": _r2(eff),
                "totalCostUsd": _r2(tot * gpu_hourly_rate_usd),
                "wastedCostUsd": _r2(t["wastedGpuHours"] * gpu_hourly_rate_usd),
            }
        )

    by_team.sort(key=lambda x: (-x["totalGpuHours"], x["team"]))
    by_run.sort(key=lambda x: (-x["totalGpuHours"], x["runId"]))

    grand_total = tot_prod + tot_eval + tot_ckpt + tot_waste
    return {
        "gpuHourlyRateUsd": _r2(gpu_hourly_rate_usd),
        "totals": {
            "totalGpuHours": _r2(grand_total),
            "productiveGpuHours": _r2(tot_prod),
            "evalGpuHours": _r2(tot_eval),
            "checkpointIoGpuHours": _r2(tot_ckpt),
            "wastedGpuHours": _r2(tot_waste),
            "efficiencyPct": _r2(((tot_prod + tot_eval) / max(1.0, grand_total)) * 100.0),
            "wastePct": _r2((tot_waste / max(1.0, grand_total)) * 100.0),
            "totalCostUsd": _r2(grand_total * gpu_hourly_rate_usd),
            "wastedCostUsd": _r2(tot_waste * gpu_hourly_rate_usd),
            "asyncSavingsPotentialGpuHours": _r2(async_savings),
            "asyncSavingsPotentialUsd": _r2(async_savings * gpu_hourly_rate_usd),
        },
        "byTeam": by_team,
        "byRun": by_run,
    }
