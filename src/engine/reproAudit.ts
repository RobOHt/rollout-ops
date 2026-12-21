/**
 * Experiment ancestry DAG, bit-reproducibility auditor, Slurm manifest generator,
 * interactive lifecycle actions, and GPU-hour spend attribution.
 * Mirrors python/rollout_ops/repro_audit.py numerically for cross-language parity.
 */

export type PrecisionRecipe = 'fp32' | 'bf16' | 'bf16_vae_fp8_dit' | 'fp8_delayed' | 'nvfp4';

export type RunStatus =
  | 'completed'
  | 'promoted'
  | 'running'
  | 'blocked_ci'
  | 'preempted'
  | 'failed_sdc'
  | 'killed';

export interface ExperimentRun {
  runId: string;
  parentRunId: string | null;
  parentCheckpoint: string | null;
  checkpointId: string;
  team: 'World Models' | 'ML Performance' | 'Simulation' | 'ML Data' | 'Robotics';
  gitSha: string;
  datasetSnapshot: string;
  slurmJobId: string;
  nodes: number;
  gpusPerNode: number;
  gpuModel: string;
  status: RunStatus;
  precision: PrecisionRecipe;
  productiveGpuHours: number;
  evalGpuHours: number;
  checkpointIoGpuHours: number;
  wastedGpuHours: number;
  wasteReason: string;
  asyncCheckpointing: boolean;
  checkpointCadenceMin: number;
  recoveryTimeMin: number;
}

export interface ReproConfig {
  fixedSeeds: boolean;
  deterministicAlgorithms: boolean;
  cublasWorkspace: boolean;
  cudnnBenchmark: boolean;
  precision: PrecisionRecipe;
  elasticWorldSize: boolean;
  ncclDeterministic: boolean;
  deterministicDataShards: boolean;
  cudaGraphs: boolean;
  checkpointFullRngAndScaler: boolean;
}

export type ReproStatus = 'bit_reproducible' | 'statistically_reproducible' | 'non_deterministic';

export interface ReproStageReport {
  stageId: string;
  name: string;
  status: ReproStatus;
  why: string;
  hardwareOrNumericMechanism: string;
  mitigation: string;
}

export interface ReproAuditResult {
  config: ReproConfig;
  stages: ReproStageReport[];
  summary: {
    bitReproCount: number;
    statReproCount: number;
    nonDetCount: number;
    reproScore: number;
    overallVerdict: 'BIT_REPRODUCIBLE' | 'STATISTICALLY_BOUNDED' | 'DRIFT_RISK';
    estimatedThroughputOverheadPct: number;
  };
  slurmManifest: string;
}

export interface TeamAttribution {
  team: string;
  runCount: number;
  productiveGpuHours: number;
  evalGpuHours: number;
  checkpointIoGpuHours: number;
  wastedGpuHours: number;
  totalGpuHours: number;
  efficiencyPct: number;
  totalCostUsd: number;
  wastedCostUsd: number;
}

export interface RunAttribution {
  runId: string;
  checkpointId: string;
  team: string;
  status: RunStatus;
  nodes: number;
  gpusPerNode: number;
  totalGpuHours: number;
  productiveGpuHours: number;
  evalGpuHours: number;
  checkpointIoGpuHours: number;
  wastedGpuHours: number;
  wastePct: number;
  totalCostUsd: number;
  wastedCostUsd: number;
  wasteReason: string;
}

export interface GpuAttributionResult {
  gpuHourlyRateUsd: number;
  totals: {
    totalGpuHours: number;
    productiveGpuHours: number;
    evalGpuHours: number;
    checkpointIoGpuHours: number;
    wastedGpuHours: number;
    efficiencyPct: number;
    wastePct: number;
    totalCostUsd: number;
    wastedCostUsd: number;
    asyncSavingsPotentialGpuHours: number;
    asyncSavingsPotentialUsd: number;
  };
  byTeam: TeamAttribution[];
  byRun: RunAttribution[];
}

function r2(v: number): number {
  return Math.floor(v * 100.0 + 0.5) / 100.0;
}

export const DEFAULT_RUNS: ExperimentRun[] = [
  {
    runId: 'wm-pretrain-v1',
    parentRunId: null,
    parentCheckpoint: null,
    checkpointId: 'ckpt-120k',
    team: 'World Models',
    gitSha: 'a1c4f92',
    datasetSnapshot: 'ego-umi-teleop-v4@sha256:9f31b8',
    slurmJobId: '482104',
    nodes: 16,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'completed',
    precision: 'bf16',
    productiveGpuHours: 9840.0,
    evalGpuHours: 640.0,
    checkpointIoGpuHours: 420.0,
    wastedGpuHours: 512.0,
    wasteReason: 'Node-11 card-freeze hang (NCCL watchdog timeout before async checkpointing)',
    asyncCheckpointing: false,
    checkpointCadenceMin: 90,
    recoveryTimeMin: 68,
  },
  {
    runId: 'wm-midtrain-64k',
    parentRunId: 'wm-pretrain-v1',
    parentCheckpoint: 'ckpt-120k',
    checkpointId: 'ckpt-140k',
    team: 'World Models',
    gitSha: 'd84e21a',
    datasetSnapshot: 'ego-umi-teleop-v4.1@sha256:4a10de',
    slurmJobId: '483910',
    nodes: 16,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'completed',
    precision: 'bf16',
    productiveGpuHours: 6400.0,
    evalGpuHours: 520.0,
    checkpointIoGpuHours: 140.0,
    wastedGpuHours: 128.0,
    wasteReason: 'Slurm preemption + tiered async checkpoint resume',
    asyncCheckpointing: true,
    checkpointCadenceMin: 30,
    recoveryTimeMin: 6,
  },
  {
    runId: 'wm-fp8-ablation-142k',
    parentRunId: 'wm-midtrain-64k',
    parentCheckpoint: 'ckpt-140k',
    checkpointId: 'ckpt-142k',
    team: 'ML Performance',
    gitSha: '9f2a4c1',
    datasetSnapshot: 'ego-umi-teleop-v4.1@sha256:4a10de',
    slurmJobId: '485202',
    nodes: 8,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'blocked_ci',
    precision: 'fp8_delayed',
    productiveGpuHours: 1920.0,
    evalGpuHours: 256.0,
    checkpointIoGpuHours: 48.0,
    wastedGpuHours: 384.0,
    wasteReason: 'Blocked in CI: FP8 video tokenizer activation outlier tail drift',
    asyncCheckpointing: true,
    checkpointCadenceMin: 30,
    recoveryTimeMin: 5,
  },
  {
    runId: 'wm-bf16-vae-143k',
    parentRunId: 'wm-midtrain-64k',
    parentCheckpoint: 'ckpt-140k',
    checkpointId: 'ckpt-143k',
    team: 'ML Performance',
    gitSha: '3e8d7b0',
    datasetSnapshot: 'ego-umi-teleop-v4.1@sha256:4a10de',
    slurmJobId: '486018',
    nodes: 8,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'promoted',
    precision: 'bf16_vae_fp8_dit',
    productiveGpuHours: 2180.0,
    evalGpuHours: 288.0,
    checkpointIoGpuHours: 52.0,
    wastedGpuHours: 44.0,
    wasteReason: 'Single-rank transient IB link flap (auto-requeued)',
    asyncCheckpointing: true,
    checkpointCadenceMin: 20,
    recoveryTimeMin: 4,
  },
  {
    runId: 'wm-cp-refactor-144k',
    parentRunId: 'wm-midtrain-64k',
    parentCheckpoint: 'ckpt-140k',
    checkpointId: 'ckpt-144k',
    team: 'Simulation',
    gitSha: 'c17b905',
    datasetSnapshot: 'ego-umi-teleop-v4.1@sha256:4a10de',
    slurmJobId: '486441',
    nodes: 8,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'blocked_ci',
    precision: 'bf16',
    productiveGpuHours: 1460.0,
    evalGpuHours: 224.0,
    checkpointIoGpuHours: 36.0,
    wastedGpuHours: 310.0,
    wasteReason: 'Blocked in CI: Megatron-Core CP chunk-seam contact violations',
    asyncCheckpointing: true,
    checkpointCadenceMin: 30,
    recoveryTimeMin: 5,
  },
  {
    runId: 'wm-sft-manip-145k',
    parentRunId: 'wm-bf16-vae-143k',
    parentCheckpoint: 'ckpt-143k',
    checkpointId: 'ckpt-145k',
    team: 'Robotics',
    gitSha: '6a51e2f',
    datasetSnapshot: 'manip-hw-traces-v2@sha256:71cd04',
    slurmJobId: '487190',
    nodes: 8,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'running',
    precision: 'bf16_vae_fp8_dit',
    productiveGpuHours: 1240.0,
    evalGpuHours: 192.0,
    checkpointIoGpuHours: 30.0,
    wastedGpuHours: 64.0,
    wasteReason: 'Minor Ray Data worker OOM retry',
    asyncCheckpointing: true,
    checkpointCadenceMin: 20,
    recoveryTimeMin: 4,
  },
  {
    runId: 'wm-rl-closedloop-146k',
    parentRunId: 'wm-bf16-vae-143k',
    parentCheckpoint: 'ckpt-143k',
    checkpointId: 'ckpt-146k',
    team: 'Simulation',
    gitSha: '8b30f11',
    datasetSnapshot: 'isaac-lab-closedloop-v3@sha256:c09a72',
    slurmJobId: '487512',
    nodes: 4,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'running',
    precision: 'bf16_vae_fp8_dit',
    productiveGpuHours: 860.0,
    evalGpuHours: 320.0,
    checkpointIoGpuHours: 24.0,
    wastedGpuHours: 96.0,
    wasteReason: 'Isaac Lab rollout seed mismatch rerun',
    asyncCheckpointing: true,
    checkpointCadenceMin: 15,
    recoveryTimeMin: 3,
  },
  {
    runId: 'wm-data-dedup-curate',
    parentRunId: null,
    parentCheckpoint: null,
    checkpointId: 'ds-v4.2',
    team: 'ML Data',
    gitSha: '4e19a8c',
    datasetSnapshot: 'raw-ego-umi-320tb@sha256:1b84ff',
    slurmJobId: '484775',
    nodes: 4,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'completed',
    precision: 'bf16',
    productiveGpuHours: 780.0,
    evalGpuHours: 96.0,
    checkpointIoGpuHours: 28.0,
    wastedGpuHours: 142.0,
    wasteReason: 'Unindexed VGGT pose-estimation backfill retry',
    asyncCheckpointing: true,
    checkpointCadenceMin: 30,
    recoveryTimeMin: 5,
  },
];

export type ReproPresetId = 'strict_debug' | 'production_frontier' | 'fragile_ad_hoc';

export const REPRO_PRESETS: Record<
  ReproPresetId,
  { id: ReproPresetId; name: string; description: string; config: ReproConfig }
> = {
  strict_debug: {
    id: 'strict_debug',
    name: 'Bit-Reproducible Bisect',
    description:
      'Strict deterministic configuration for reproducing a single NaN, step-time, or kernel bug across reruns.',
    config: {
      fixedSeeds: true,
      deterministicAlgorithms: true,
      cublasWorkspace: true,
      cudnnBenchmark: false,
      precision: 'bf16',
      elasticWorldSize: false,
      ncclDeterministic: true,
      deterministicDataShards: true,
      cudaGraphs: true,
      checkpointFullRngAndScaler: true,
    },
  },
  production_frontier: {
    id: 'production_frontier',
    name: 'Production Blackwell Frontier',
    description:
      'Balanced large-scale run: BF16 VAE + FP8 DiT, elastic Slurm recovery, deterministic shards, and full RNG/scaler checkpoints.',
    config: {
      fixedSeeds: true,
      deterministicAlgorithms: false,
      cublasWorkspace: true,
      cudnnBenchmark: false,
      precision: 'bf16_vae_fp8_dit',
      elasticWorldSize: true,
      ncclDeterministic: false,
      deterministicDataShards: true,
      cudaGraphs: true,
      checkpointFullRngAndScaler: true,
    },
  },
  fragile_ad_hoc: {
    id: 'fragile_ad_hoc',
    name: 'Fragile Ad-Hoc Run',
    description:
      'Unpinned Ray Data shuffle, weights-only checkpoints, global FP8 delayed scaling, and non-deterministic kernels.',
    config: {
      fixedSeeds: false,
      deterministicAlgorithms: false,
      cublasWorkspace: false,
      cudnnBenchmark: true,
      precision: 'fp8_delayed',
      elasticWorldSize: true,
      ncclDeterministic: false,
      deterministicDataShards: false,
      cudaGraphs: false,
      checkpointFullRngAndScaler: false,
    },
  },
};

export function getAncestryChain(runs: ExperimentRun[], runId: string): ExperimentRun[] {
  const byId = new Map(runs.map((r) => [r.runId, r]));
  const chain: ExperimentRun[] = [];
  const seen = new Set<string>();
  let cur = byId.get(runId);
  while (cur && !seen.has(cur.runId)) {
    seen.add(cur.runId);
    chain.push(cur);
    cur = cur.parentRunId ? byId.get(cur.parentRunId) : undefined;
  }
  chain.reverse();
  return chain;
}

export function generateSlurmManifest(config: ReproConfig, runName = 'wm-rollout-train'): string {
  return [
    '#!/usr/bin/env bash',
    `#SBATCH --job-name=${runName}`,
    '#SBATCH --nodes=8',
    '#SBATCH --gpus-per-node=8',
    '#SBATCH --partition=b200-train',
    '#SBATCH --requeue',
    '#SBATCH --signal=B:USR1@180',
    '',
    'set -euo pipefail',
    `export PYTHONHASHSEED=${config.fixedSeeds ? '2026' : 'random'}`,
    `export CUBLAS_WORKSPACE_CONFIG=${config.cublasWorkspace ? ':4096:8' : ''}`,
    `export TORCH_CUDNN_BENCHMARK=${config.cudnnBenchmark ? '1' : '0'}`,
    `export TORCH_DETERMINISTIC=${config.deterministicAlgorithms ? '1' : '0'}`,
    `export NCCL_ALGO=${config.ncclDeterministic ? 'Ring' : 'AUTO'}`,
    `export NCCL_PROTO=${config.ncclDeterministic ? 'Simple' : 'AUTO'}`,
    'export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576  # NCCL flight recorder for card-freeze triage',
    'export TORCH_NCCL_ASYNC_ERROR_HANDLING=1',
    '',
    'srun torchrun \\',
    `  --nnodes=${config.elasticWorldSize ? '$SLURM_NNODES' : '8'} \\`,
    '  --nproc-per-node=8 \\',
    '  train_world_model.py \\',
    `  --precision ${config.precision} \\`,
    `  --deterministic-shards ${config.deterministicDataShards ? 'true' : 'false'} \\`,
    `  --cuda-graphs ${config.cudaGraphs ? 'true' : 'false'} \\`,
    '  --async-tiered-ckpt true \\',
    `  --ckpt-save-rng-and-scaler ${config.checkpointFullRngAndScaler ? 'true' : 'false'} \\`,
    '  --eval-ci-suite seeded_48_rollouts',
  ].join('\n');
}

export function auditReproducibility(config: ReproConfig): ReproAuditResult {
  const {
    fixedSeeds,
    deterministicAlgorithms: detAlgos,
    cublasWorkspace: cublasWs,
    cudnnBenchmark: cudnnBench,
    precision,
    elasticWorldSize: elastic,
    ncclDeterministic: ncclDet,
    deterministicDataShards: detShards,
    cudaGraphs,
    checkpointFullRngAndScaler: fullCkpt,
  } = config;

  const stages: ReproStageReport[] = [];

  // 1. Data Shard & Batch Ordering
  if (fixedSeeds && detShards) {
    stages.push({
      stageId: 'data_shards',
      name: 'Data Shard & Batch Ordering',
      status: 'bit_reproducible',
      why: 'Pinned shard manifest hash + deterministic per-rank sampler yields exact identical micro-batches.',
      hardwareOrNumericMechanism:
        'Immutable dataset snapshot ID with deterministic index permutation and explicit DataLoader worker seeds.',
      mitigation: 'Keep shard manifest SHA locked in experiment DB.',
    });
  } else if (detShards) {
    stages.push({
      stageId: 'data_shards',
      name: 'Data Shard & Batch Ordering',
      status: 'statistically_reproducible',
      why: 'Shard order is pinned, but unseeded host/worker RNG varies augmentation draws.',
      hardwareOrNumericMechanism:
        'Unpinned PYTHONHASHSEED / worker RNG shifts crop and temporal-jitter draws.',
      mitigation: 'Enable fixedSeeds (PYTHONHASHSEED + worker_init_fn).',
    });
  } else {
    stages.push({
      stageId: 'data_shards',
      name: 'Data Shard & Batch Ordering',
      status: 'non_deterministic',
      why: 'Async Ray Data / multi-worker prefetch emits batches in race-dependent completion order.',
      hardwareOrNumericMechanism:
        'Worker arrival races reorder gradient accumulation steps across otherwise identical runs.',
      mitigation: 'Pin deterministicDataShards and log exact sample cursor per checkpoint.',
    });
  }

  // 2. Model & Optimizer Initialization
  stages.push(
    fixedSeeds
      ? {
          stageId: 'model_init',
          name: 'Model & Optimizer Initialization',
          status: 'bit_reproducible',
          why: 'Weight init, dropout masks, and AdamW state start from identical bit patterns on every rank.',
          hardwareOrNumericMechanism:
            'Seeded CPU/CUDA Philox RNG streams produce bit-exact parameter tensors for fixed TP/FSDP sharding.',
          mitigation: 'Record per-rank seed offset = base_seed + rank.',
        }
      : {
          stageId: 'model_init',
          name: 'Model & Optimizer Initialization',
          status: 'non_deterministic',
          why: 'Entropy-seeded parameter initialization diverges from step 0.',
          hardwareOrNumericMechanism: 'Unseeded CUDA RNG creates independent initial weight trajectories.',
          mitigation: 'Enable fixedSeeds across torch, numpy, Python, and CUDA.',
        }
  );

  // 3. Forward GEMM & Attention Kernels
  if (detAlgos && cublasWs && !cudnnBench && (precision === 'fp32' || precision === 'bf16')) {
    stages.push({
      stageId: 'forward_kernels',
      name: 'Forward GEMM & Attention Kernels',
      status: 'bit_reproducible',
      why: 'Fixed cuBLAS workspace and disabled cuDNN autotuning enforce identical reduction tile ordering.',
      hardwareOrNumericMechanism:
        'CUBLAS_WORKSPACE_CONFIG=:4096:8 prevents split-K atomic races; deterministic FlashAttention kernel selected.',
      mitigation: 'Keep strict kernel flags during bisect runs.',
    });
  } else if (cublasWs && !cudnnBench) {
    stages.push({
      stageId: 'forward_kernels',
      name: 'Forward GEMM & Attention Kernels',
      status: 'statistically_reproducible',
      why: 'Forward GEMMs are stable, though fast attention or low-precision kernels allow ULP-level drift.',
      hardwareOrNumericMechanism:
        'Floating-point non-associativity ((a+b)+c != a+(b+c)) in parallel warp reductions introduces 1-ULP variance.',
      mitigation: 'Enable deterministicAlgorithms and bf16/fp32 for bit-exact debugging.',
    });
  } else {
    stages.push({
      stageId: 'forward_kernels',
      name: 'Forward GEMM & Attention Kernels',
      status: 'non_deterministic',
      why: 'cuDNN autotuner and dynamic split-K GEMM workspaces pick different kernels depending on GPU thermal/clock timing.',
      hardwareOrNumericMechanism:
        'Benchmark kernel selection races plus split-K parallel accumulation vary output bits run-to-run.',
      mitigation: 'Set cudnn.benchmark=False and CUBLAS_WORKSPACE_CONFIG=:4096:8.',
    });
  }

  // 4. Backward Scatter & Atomic Reductions
  stages.push(
    detAlgos
      ? {
          stageId: 'backward_atomics',
          name: 'Backward Scatter & Atomic Reductions',
          status: 'bit_reproducible',
          why: 'PyTorch enforces deterministic backward algorithms and raises on unsafe atomicAdd kernels.',
          hardwareOrNumericMechanism:
            'Replaces non-deterministic scatter_add_/index_add_/conv3d_bwd atomics with deterministic radix/segmented scans.',
          mitigation: 'Accept ~8% throughput overhead only when bisecting.',
        }
      : {
          stageId: 'backward_atomics',
          name: 'Backward Scatter & Atomic Reductions',
          status: 'statistically_reproducible',
          why: 'Backward video conv3d and scatter_add_ use parallel GPU atomicAdd with scheduling-dependent summation order.',
          hardwareOrNumericMechanism:
            'Thread-block completion order on Blackwell SMs changes floating-point rounding in dW/dX gradients (~1e-6 per step, compounding over 10k steps).',
          mitigation: 'Toggle torch.use_deterministic_algorithms(True) for bit-exact repro.',
        }
  );

  // 5. Multi-Node NCCL AllReduce / FSDP2
  if (!elastic && ncclDet) {
    stages.push({
      stageId: 'nccl_collectives',
      name: 'Multi-Node NCCL AllReduce / FSDP2',
      status: 'bit_reproducible',
      why: 'Fixed world size with pinned NCCL_ALGO=Ring preserves identical cross-node reduction order.',
      hardwareOrNumericMechanism:
        'Static NVLink + InfiniBand ring topology executes identical parenthesization on every step.',
      mitigation: 'Capture NCCL_ALGO, NCCL_PROTO, and rank topology in run metadata.',
    });
  } else if (!elastic) {
    stages.push({
      stageId: 'nccl_collectives',
      name: 'Multi-Node NCCL AllReduce / FSDP2',
      status: 'statistically_reproducible',
      why: 'Fixed world size bounds variance, but auto-tuned NCCL tree/ring selection can shift reduction order.',
      hardwareOrNumericMechanism:
        'NCCL dynamically selects Ring vs Tree across message sizes, altering floating-point reduction associativity.',
      mitigation: 'Pin NCCL_ALGO=Ring and NCCL_PROTO=Simple for deterministic multi-node bisects.',
    });
  } else {
    stages.push({
      stageId: 'nccl_collectives',
      name: 'Multi-Node NCCL AllReduce / FSDP2',
      status: 'non_deterministic',
      why: 'Elastic world-size changes after node replacement alter gradient accumulation topology and reduction trees.',
      hardwareOrNumericMechanism:
        'Changing global rank count or DP/FSDP shard layout alters floating-point reduction order and batch-norm/per-rank stats.',
      mitigation: 'Freeze world_size for bisect runs; keep distributional CI gates for elastic production runs.',
    });
  }

  // 6. Low-Precision Scaling & Video VAE
  if (precision === 'fp32' || precision === 'bf16') {
    stages.push({
      stageId: 'precision_vae',
      name: 'Low-Precision Scaling & Video VAE',
      status: detAlgos && !cudnnBench ? 'bit_reproducible' : 'statistically_reproducible',
      why: `${precision.toUpperCase()} avoids delayed amax scaling-factor feedback loops in video tokenizer and VAE layers.`,
      hardwareOrNumericMechanism:
        'Wide exponent dynamic range absorbs spatial/temporal activation outliers without saturating.',
      mitigation: 'Baseline reference precision for validating lower-bit recipes.',
    });
  } else if (precision === 'bf16_vae_fp8_dit') {
    stages.push({
      stageId: 'precision_vae',
      name: 'Low-Precision Scaling & Video VAE',
      status: 'statistically_reproducible',
      why: 'BF16 video tokenizer/VAE isolates activation outliers while FP8 DiT accelerates matmuls with bounded drift.',
      hardwareOrNumericMechanism:
        'Keeps high-kurtosis VAE channels in BF16; DiT blockwise FP8 exhibits tiny quantization rounding variance.',
      mitigation:
        'Always checkpoint FP8 amax history alongside optimizer state and gate on P95 rollout drift.',
    });
  } else {
    stages.push({
      stageId: 'precision_vae',
      name: 'Low-Precision Scaling & Video VAE',
      status: 'non_deterministic',
      why: `Global ${precision.toUpperCase()} exposes video tokenizer/VAE activation outliers to scaling-factor and accumulation divergence.`,
      hardwareOrNumericMechanism:
        'Single-step activation spikes saturate delayed amax history buffers, causing runaway bimodal rollout drift after resume.',
      mitigation: 'Switch to bf16_vae_fp8_dit so video tokenizer and VAE layers stay in BF16.',
    });
  }

  // 7. Preemption & Checkpoint Resume
  if (fullCkpt && detShards && !elastic) {
    stages.push({
      stageId: 'ckpt_resume',
      name: 'Preemption & Checkpoint Resume',
      status: 'bit_reproducible',
      why: 'Checkpoint persists weights, optimizer, per-rank CUDA RNG, DataLoader cursor, and FP8 scaler state.',
      hardwareOrNumericMechanism:
        'Resumed trajectory matches uninterrupted training bit-for-bit across Slurm preemptions.',
      mitigation: 'Verify with a 50-step uninterrupted vs kill-and-resume parity test in CI.',
    });
  } else if (fullCkpt) {
    stages.push({
      stageId: 'ckpt_resume',
      name: 'Preemption & Checkpoint Resume',
      status: 'statistically_reproducible',
      why: 'Full RNG and scaler states are saved, though elastic topology or async shard ordering creates minor post-resume divergence.',
      hardwareOrNumericMechanism:
        'Prevents loss spikes on resume, keeping checkpoint quality within distributional CI tolerances.',
      mitigation: 'Persist deterministic shard cursors alongside tiered async checkpoints.',
    });
  } else {
    stages.push({
      stageId: 'ckpt_resume',
      name: 'Preemption & Checkpoint Resume',
      status: 'non_deterministic',
      why: 'Weights-only checkpoints reset CUDA RNG, DataLoader cursors, and FP8 amax history on every Slurm resume.',
      hardwareOrNumericMechanism:
        'Replaying seen shards or dropping delayed scaling state causes step discontinuities and irreproducible curves.',
      mitigation: 'Enable checkpointFullRngAndScaler in async tiered checkpoint writer.',
    });
  }

  // 8. Seeded Rollout & Sim Evaluation
  if (fixedSeeds && cudaGraphs && precision !== 'fp8_delayed' && precision !== 'nvfp4') {
    stages.push({
      stageId: 'seeded_eval',
      name: 'Seeded Rollout & Sim Evaluation',
      status: detAlgos ? 'bit_reproducible' : 'statistically_reproducible',
      why: 'Fixed rollout seeds + static CUDA Graph shapes keep closed-loop Isaac Lab / world-model trajectories replayable.',
      hardwareOrNumericMechanism:
        'Static graph capture fixes tensor layouts and autoregressive step order; seeded physics substeps stay aligned.',
      mitigation: 'Gate every checkpoint on 48-seed distributional CI (bootstrap P95 + W1 + KS).',
    });
  } else if (fixedSeeds) {
    stages.push({
      stageId: 'seeded_eval',
      name: 'Seeded Rollout & Sim Evaluation',
      status: 'statistically_reproducible',
      why: 'Seeds are fixed, but dynamic graph shapes or low-precision outlier variance shifts tail rollout divergence.',
      hardwareOrNumericMechanism:
        'Autoregressive error compounds exponentially across 60 frames when step-level rounding drifts.',
      mitigation:
        'Capture static CUDA Graphs for fixed rollout resolutions and enforce distributional CI gates.',
    });
  } else {
    stages.push({
      stageId: 'seeded_eval',
      name: 'Seeded Rollout & Sim Evaluation',
      status: 'non_deterministic',
      why: 'Unseeded rollout evaluation prevents paired baseline-vs-candidate comparisons across CI commits.',
      hardwareOrNumericMechanism:
        'Variance across unaligned initial scenes masks true checkpoint regressions.',
      mitigation: 'Pin a deterministic 48-seed suite manifest in CI.',
    });
  }

  const bitCount = stages.filter((s) => s.status === 'bit_reproducible').length;
  const statCount = stages.filter((s) => s.status === 'statistically_reproducible').length;
  const nonDetCount = stages.filter((s) => s.status === 'non_deterministic').length;

  const reproScore = Math.floor(
    (bitCount * 100.0 + statCount * 62.0 + nonDetCount * 12.0) / stages.length + 0.5
  );
  const overallVerdict =
    nonDetCount === 0 && bitCount >= 7
      ? 'BIT_REPRODUCIBLE'
      : nonDetCount <= 1 && reproScore >= 62
        ? 'STATISTICALLY_BOUNDED'
        : 'DRIFT_RISK';

  let overhead = 0.0;
  if (detAlgos) overhead += 8.5;
  if (!cudnnBench) overhead += 3.5;
  if (ncclDet) overhead += 4.0;
  if (precision === 'fp32') overhead += 45.0;
  else if (precision === 'bf16') overhead += 14.0;
  if (!cudaGraphs) overhead += 9.0;

  return {
    config: { ...config },
    stages,
    summary: {
      bitReproCount: bitCount,
      statReproCount: statCount,
      nonDetCount,
      reproScore,
      overallVerdict,
      estimatedThroughputOverheadPct: r2(overhead),
    },
    slurmManifest: generateSlurmManifest(config, 'wm-rollout-train'),
  };
}

export function computeGpuAttribution(
  runs: ExperimentRun[],
  gpuHourlyRateUsd = 4.8
): GpuAttributionResult {
  const teamAcc = new Map<
    string,
    {
      team: string;
      runCount: number;
      productiveGpuHours: number;
      evalGpuHours: number;
      checkpointIoGpuHours: number;
      wastedGpuHours: number;
      totalGpuHours: number;
    }
  >();

  const byRun: RunAttribution[] = [];
  let totProd = 0;
  let totEval = 0;
  let totCkpt = 0;
  let totWaste = 0;
  let asyncSavings = 0;

  for (const r of runs) {
    const prod = r.productiveGpuHours;
    const ev = r.evalGpuHours;
    const ck = r.checkpointIoGpuHours;
    const wa = r.wastedGpuHours;
    const total = prod + ev + ck + wa;

    totProd += prod;
    totEval += ev;
    totCkpt += ck;
    totWaste += wa;

    if (!r.asyncCheckpointing) {
      asyncSavings += ck * 0.65 + wa * 0.6;
    }

    const existing = teamAcc.get(r.team) ?? {
      team: r.team,
      runCount: 0,
      productiveGpuHours: 0,
      evalGpuHours: 0,
      checkpointIoGpuHours: 0,
      wastedGpuHours: 0,
      totalGpuHours: 0,
    };
    existing.runCount += 1;
    existing.productiveGpuHours += prod;
    existing.evalGpuHours += ev;
    existing.checkpointIoGpuHours += ck;
    existing.wastedGpuHours += wa;
    existing.totalGpuHours += total;
    teamAcc.set(r.team, existing);

    byRun.push({
      runId: r.runId,
      checkpointId: r.checkpointId,
      team: r.team,
      status: r.status,
      nodes: r.nodes,
      gpusPerNode: r.gpusPerNode,
      totalGpuHours: r2(total),
      productiveGpuHours: r2(prod),
      evalGpuHours: r2(ev),
      checkpointIoGpuHours: r2(ck),
      wastedGpuHours: r2(wa),
      wastePct: r2((wa / Math.max(1.0, total)) * 100.0),
      totalCostUsd: r2(total * gpuHourlyRateUsd),
      wastedCostUsd: r2(wa * gpuHourlyRateUsd),
      wasteReason: r.wasteReason,
    });
  }

  const byTeam: TeamAttribution[] = Array.from(teamAcc.values()).map((t) => {
    const eff = ((t.productiveGpuHours + t.evalGpuHours) / Math.max(1.0, t.totalGpuHours)) * 100.0;
    return {
      team: t.team,
      runCount: t.runCount,
      productiveGpuHours: r2(t.productiveGpuHours),
      evalGpuHours: r2(t.evalGpuHours),
      checkpointIoGpuHours: r2(t.checkpointIoGpuHours),
      wastedGpuHours: r2(t.wastedGpuHours),
      totalGpuHours: r2(t.totalGpuHours),
      efficiencyPct: r2(eff),
      totalCostUsd: r2(t.totalGpuHours * gpuHourlyRateUsd),
      wastedCostUsd: r2(t.wastedGpuHours * gpuHourlyRateUsd),
    };
  });

  byTeam.sort((a, b) =>
    b.totalGpuHours !== a.totalGpuHours ? b.totalGpuHours - a.totalGpuHours : a.team.localeCompare(b.team)
  );
  byRun.sort((a, b) =>
    b.totalGpuHours !== a.totalGpuHours ? b.totalGpuHours - a.totalGpuHours : a.runId.localeCompare(b.runId)
  );

  const grandTotal = totProd + totEval + totCkpt + totWaste;
  return {
    gpuHourlyRateUsd: r2(gpuHourlyRateUsd),
    totals: {
      totalGpuHours: r2(grandTotal),
      productiveGpuHours: r2(totProd),
      evalGpuHours: r2(totEval),
      checkpointIoGpuHours: r2(totCkpt),
      wastedGpuHours: r2(totWaste),
      efficiencyPct: r2(((totProd + totEval) / Math.max(1.0, grandTotal)) * 100.0),
      wastePct: r2((totWaste / Math.max(1.0, grandTotal)) * 100.0),
      totalCostUsd: r2(grandTotal * gpuHourlyRateUsd),
      wastedCostUsd: r2(totWaste * gpuHourlyRateUsd),
      asyncSavingsPotentialGpuHours: r2(asyncSavings),
      asyncSavingsPotentialUsd: r2(asyncSavings * gpuHourlyRateUsd),
    },
    byTeam,
    byRun,
  };
}

/** Interactive Slurm run-lifecycle actions for the workbench UI. */
export function launchChildRun(
  runs: ExperimentRun[],
  parentId: string,
  precision: PrecisionRecipe,
  asyncCheckpointing: boolean
): ExperimentRun[] {
  const parent = runs.find((r) => r.runId === parentId) ?? runs[0];
  const nextNum = 147 + Math.max(0, runs.length - DEFAULT_RUNS.length);
  const child: ExperimentRun = {
    runId: `wm-exp-${nextNum}k`,
    parentRunId: parent.runId,
    parentCheckpoint: parent.checkpointId,
    checkpointId: `ckpt-${nextNum}k`,
    team: parent.team,
    gitSha: `f${(nextNum * 29).toString(16).slice(0, 6)}`,
    datasetSnapshot: parent.datasetSnapshot,
    slurmJobId: String(488000 + nextNum),
    nodes: 8,
    gpusPerNode: 8,
    gpuModel: 'B200',
    status: 'running',
    precision,
    productiveGpuHours: 128.0,
    evalGpuHours: 32.0,
    checkpointIoGpuHours: asyncCheckpointing ? 4.0 : 18.0,
    wastedGpuHours: 0.0,
    wasteReason: 'Active clean run (zero faults)',
    asyncCheckpointing,
    checkpointCadenceMin: asyncCheckpointing ? 20 : 90,
    recoveryTimeMin: asyncCheckpointing ? 4 : 62,
  };
  return [...runs, child];
}

export function injectRunFault(
  runs: ExperimentRun[],
  runId: string,
  faultType: 'preempted' | 'failed_sdc'
): ExperimentRun[] {
  return runs.map((r) => {
    if (r.runId !== runId) return r;
    const lostGpuHours = r.asyncCheckpointing ? r.nodes * r.gpusPerNode * 0.25 : r.nodes * r.gpusPerNode * 1.4;
    return {
      ...r,
      status: faultType,
      wastedGpuHours: r2(r.wastedGpuHours + lostGpuHours),
      wasteReason:
        faultType === 'failed_sdc'
          ? `Silent data corruption / card-freeze on rank 19 (lost ${lostGpuHours.toFixed(0)} GPU-hrs; ${r.asyncCheckpointing ? 'async tiered ckpt' : 'sync ckpt'})`
          : `Slurm high-priority preemption (lost ${lostGpuHours.toFixed(0)} GPU-hrs before latest checkpoint)`,
    };
  });
}

export function resumeRunFromCheckpoint(runs: ExperimentRun[], runId: string): ExperimentRun[] {
  return runs.map((r) => {
    if (r.runId !== runId) return r;
    const resumeOverhead = r.asyncCheckpointing ? r.nodes * r.gpusPerNode * 0.08 : r.nodes * r.gpusPerNode * 0.9;
    return {
      ...r,
      status: 'running',
      checkpointIoGpuHours: r2(r.checkpointIoGpuHours + resumeOverhead),
      wasteReason: `Resumed from ${r.checkpointId} in ${r.recoveryTimeMin} min (${r.asyncCheckpointing ? 'async tiered restore' : 'cold sync restore'})`,
    };
  });
}

export function killRun(runs: ExperimentRun[], runId: string): ExperimentRun[] {
  return runs.map((r) => (r.runId === runId ? { ...r, status: 'killed' } : r));
}
