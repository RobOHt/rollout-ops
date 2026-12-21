import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  DollarSign,
  GitBranch,
  Play,
  RefreshCw,
  RotateCcw,
  Skull,
  Zap,
} from 'lucide-react';
import {
  auditReproducibility,
  computeGpuAttribution,
  DEFAULT_RUNS,
  getAncestryChain,
  injectRunFault,
  killRun,
  launchChildRun,
  REPRO_PRESETS,
  resumeRunFromCheckpoint,
  type ExperimentRun,
  type PrecisionRecipe,
  type ReproConfig,
  type ReproPresetId,
} from '../engine/reproAudit';

export function LifecycleReproView() {
  const [runs, setRuns] = useState<ExperimentRun[]>(() => DEFAULT_RUNS.map((r) => ({ ...r })));
  const [selectedRunId, setSelectedRunId] = useState<string>('wm-sft-manip-145k');
  const [reproConfig, setReproConfig] = useState<ReproConfig>(() => ({
    ...REPRO_PRESETS.production_frontier.config,
  }));
  const [gpuRate, setGpuRate] = useState<number>(4.8);
  const [teamFilter, setTeamFilter] = useState<string>('ALL');
  const [copiedManifest, setCopiedManifest] = useState<boolean>(false);

  const selectedRun = runs.find((r) => r.runId === selectedRunId) ?? runs[0];
  const ancestry = useMemo(() => getAncestryChain(runs, selectedRun.runId), [runs, selectedRun.runId]);
  const reproAudit = useMemo(() => auditReproducibility(reproConfig), [reproConfig]);
  const gpuAttr = useMemo(() => computeGpuAttribution(runs, gpuRate), [runs, gpuRate]);

  const filteredRunsAttr = useMemo(
    () =>
      teamFilter === 'ALL'
        ? gpuAttr.byRun
        : gpuAttr.byRun.filter((r) => r.team === teamFilter),
    [gpuAttr.byRun, teamFilter]
  );

  const statusBadge = (status: ExperimentRun['status']) => {
    switch (status) {
      case 'promoted':
      case 'completed':
        return 'badge-ok';
      case 'running':
        return 'badge-info';
      case 'preempted':
        return 'badge-warn';
      default:
        return 'badge-bad';
    }
  };

  const handleLaunchChild = () => {
    const next = launchChildRun(runs, selectedRun.runId, reproConfig.precision, true);
    setRuns(next);
    setSelectedRunId(next[next.length - 1].runId);
  };

  const handleCopyManifest = () => {
    navigator.clipboard?.writeText(reproAudit.slurmManifest).catch(() => undefined);
    setCopiedManifest(true);
    window.setTimeout(() => setCopiedManifest(false), 1800);
  };

  return (
    <div className="section-stack">
      <section className="hero-strip">
        <div>
          <div className="hero-kicker">
            Experiment Lifecycle · Bit-Reproducibility · Cluster Spend Attribution
          </div>
          <h1 className="hero-heading">Ancestry DAG, Reproducibility Audit &amp; GPU Ledger</h1>
          <p className="hero-lead">
            Track code SHA, multimodal dataset snapshots, Slurm job lifecycles, and checkpoint
            lineage; classify exactly which stages of a Blackwell training run are bit-reproducible
            versus statistically bounded; and attribute cluster GPU-hours and fault waste back to
            experiments and teams.
          </p>
        </div>
        <div className="hero-kpi-strip">
          <div className="mini-kpi">
            <div className="mini-kpi-label">Repro Verdict</div>
            <div
              className="mini-kpi-val"
              style={{
                fontSize: 15,
                color:
                  reproAudit.summary.overallVerdict === 'BIT_REPRODUCIBLE'
                    ? 'var(--ok)'
                    : reproAudit.summary.overallVerdict === 'STATISTICALLY_BOUNDED'
                      ? 'var(--warn)'
                      : 'var(--bad)',
              }}
              data-testid="repro-verdict-kpi"
            >
              {reproAudit.summary.overallVerdict}
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Total Cluster Spend</div>
            <div className="mini-kpi-val">
              ${Math.round(gpuAttr.totals.totalCostUsd).toLocaleString()}
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Cluster Efficiency</div>
            <div className="mini-kpi-val" style={{ color: 'var(--ok)' }}>
              {gpuAttr.totals.efficiencyPct.toFixed(1)}%
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Wasted GPU-Hours</div>
            <div className="mini-kpi-val" style={{ color: 'var(--bad)' }}>
              {gpuAttr.totals.wastedGpuHours.toLocaleString()} h
            </div>
          </div>
        </div>
      </section>

      {/* SECTION A: Checkpoint Ancestry DAG & Slurm Lifecycle */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Slurm Experiment Lifecycle &amp; Checkpoint Ancestry DAG</h2>
            <p className="panel-subtitle">
              Click any run to inspect its immutable lineage and simulate launching a child run,
              injecting a card-freeze or preemption fault, resuming from tiered checkpoints, or
              killing the job.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setRuns(DEFAULT_RUNS.map((r) => ({ ...r })));
              setSelectedRunId('wm-sft-manip-145k');
            }}
          >
            <RotateCcw size={13} />
            Reset Cluster State
          </button>
        </div>

        <div className="grid-wide-left">
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run ID</th>
                  <th>Checkpoint</th>
                  <th>Parent</th>
                  <th>Team</th>
                  <th>Slurm / GPUs</th>
                  <th>Status</th>
                  <th>Waste</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => {
                  const inChain = ancestry.some((a) => a.runId === r.runId);
                  return (
                    <tr
                      key={r.runId}
                      className={`row-clickable ${r.runId === selectedRun.runId ? 'row-highlight' : ''}`}
                      onClick={() => setSelectedRunId(r.runId)}
                      data-testid={`dag-run-${r.runId}`}
                    >
                      <td className="mono">
                        <strong style={{ color: inChain ? 'var(--ink)' : 'var(--muted)' }}>
                          {r.runId}
                        </strong>
                      </td>
                      <td className="mono">{r.checkpointId}</td>
                      <td className="mono muted">{r.parentCheckpoint ?? 'root'}</td>
                      <td>{r.team}</td>
                      <td className="mono">
                        #{r.slurmJobId} · {r.nodes * r.gpusPerNode}×{r.gpuModel}
                      </td>
                      <td>
                        <span className={`badge ${statusBadge(r.status)}`}>
                          {r.status.toUpperCase()}
                        </span>
                      </td>
                      <td
                        className="mono"
                        style={{ color: r.wastedGpuHours > 200 ? 'var(--bad)' : 'var(--muted)' }}
                      >
                        {r.wastedGpuHours.toFixed(0)}h
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div
            style={{
              border: '1px solid var(--rule)',
              borderRadius: 'var(--radius)',
              padding: 15,
              background: 'var(--surface-subtle)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong className="mono" style={{ fontSize: 14 }}>
                {selectedRun.runId}
              </strong>
              <span className={`badge ${statusBadge(selectedRun.status)}`}>
                {selectedRun.status.toUpperCase()}
              </span>
            </div>

            {/* Ancestry breadcrumb */}
            <div style={{ marginTop: 10, fontSize: 12, color: 'var(--muted)' }}>
              <div className="mono" style={{ fontSize: 11, marginBottom: 4 }}>
                CHECKPOINT ANCESTRY CHAIN
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 5 }}>
                {ancestry.map((node, idx) => (
                  <span key={node.runId} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <span className="badge badge-neutral">{node.checkpointId}</span>
                    {idx < ancestry.length - 1 && <span className="muted">→</span>}
                  </span>
                ))}
              </div>
            </div>

            <div
              className="mono"
              style={{
                marginTop: 12,
                fontSize: 12,
                display: 'grid',
                gridTemplateColumns: '1fr 1fr',
                gap: 6,
                padding: '10px 0',
                borderTop: '1px solid var(--rule)',
                borderBottom: '1px solid var(--rule)',
              }}
            >
              <span>Git SHA: {selectedRun.gitSha}</span>
              <span>Precision: {selectedRun.precision}</span>
              <span>Slurm Job: #{selectedRun.slurmJobId}</span>
              <span>Recovery: {selectedRun.recoveryTimeMin} min</span>
              <span style={{ gridColumn: '1 / -1', color: 'var(--muted)' }}>
                Data: {selectedRun.datasetSnapshot}
              </span>
              <span style={{ gridColumn: '1 / -1', color: 'var(--muted)' }}>
                Note: {selectedRun.wasteReason}
              </span>
            </div>

            <div style={{ marginTop: 12, display: 'flex', flexWrap: 'wrap', gap: 7 }}>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={handleLaunchChild}
                data-testid="btn-launch-child"
              >
                <GitBranch size={13} />
                Launch Child Run
              </button>
              <button
                type="button"
                className="btn btn-danger btn-sm"
                onClick={() => setRuns((prev) => injectRunFault(prev, selectedRun.runId, 'failed_sdc'))}
                data-testid="btn-inject-sdc"
              >
                <AlertTriangle size={13} />
                Inject Card-Freeze
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setRuns((prev) => injectRunFault(prev, selectedRun.runId, 'preempted'))}
              >
                <Zap size={13} />
                Preempt
              </button>
              <button
                type="button"
                className="btn btn-ok btn-sm"
                onClick={() => setRuns((prev) => resumeRunFromCheckpoint(prev, selectedRun.runId))}
                data-testid="btn-resume-run"
              >
                <RefreshCw size={13} />
                Resume Ckpt
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setRuns((prev) => killRun(prev, selectedRun.runId))}
              >
                <Skull size={13} />
                Kill
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION B: Bit-Reproducibility Auditor */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Training Run Bit-Reproducibility Auditor</h2>
            <p className="panel-subtitle">
              Classifies precisely which parts of a Blackwell world-model run are bit-reproducible,
              which are statistically bounded, and which risk unbounded drift—with exact hardware
              and numerical mechanisms.
            </p>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {(Object.keys(REPRO_PRESETS) as ReproPresetId[]).map((pid) => (
              <button
                key={pid}
                type="button"
                className="btn btn-sm"
                onClick={() => setReproConfig({ ...REPRO_PRESETS[pid].config })}
                data-testid={`repro-preset-${pid}`}
              >
                <Play size={11} />
                {REPRO_PRESETS[pid].name}
              </button>
            ))}
          </div>
        </div>

        <div className="grid-sidebar">
          <div className="control-group">
            <label className="control-item">
              <span className="control-label">
                <span>Precision Recipe</span>
                <span className="control-value">{reproConfig.precision}</span>
              </span>
              <select
                className="select-input"
                value={reproConfig.precision}
                onChange={(e) =>
                  setReproConfig((c) => ({ ...c, precision: e.target.value as PrecisionRecipe }))
                }
                data-testid="repro-precision-select"
              >
                <option value="fp32">FP32 (Reference)</option>
                <option value="bf16">BF16 (Global)</option>
                <option value="bf16_vae_fp8_dit">BF16 VAE/Tokenizer + FP8 DiT</option>
                <option value="fp8_delayed">Global FP8 Delayed Scaling</option>
                <option value="nvfp4">Global NVFP4</option>
              </select>
            </label>

            {(
              [
                ['fixedSeeds', 'Fixed RNG Seeds (Python/CUDA/Workers)'],
                ['deterministicAlgorithms', 'torch.use_deterministic_algorithms(True)'],
                ['cublasWorkspace', 'CUBLAS_WORKSPACE_CONFIG=:4096:8'],
                ['cudnnBenchmark', 'cuDNN Autotune Benchmark (breaks determinism)'],
                ['elasticWorldSize', 'Elastic Slurm World Size (changes NCCL tree)'],
                ['ncclDeterministic', 'Pinned NCCL_ALGO=Ring / NCCL_PROTO=Simple'],
                ['deterministicDataShards', 'Pinned Dataset Shard Manifest & Cursor'],
                ['cudaGraphs', 'Static CUDA Graph Capture'],
                ['checkpointFullRngAndScaler', 'Checkpoint Per-Rank RNG + FP8 Amax Scaler'],
              ] as Array<[keyof ReproConfig, string]>
            ).map(([key, label]) => (
              <label key={key} className="toggle-row">
                <span>{label}</span>
                <input
                  type="checkbox"
                  checked={Boolean(reproConfig[key])}
                  onChange={(e) => setReproConfig((c) => ({ ...c, [key]: e.target.checked }))}
                />
              </label>
            ))}

            <div className="callout" style={{ padding: '10px 12px' }}>
              <div className="mono" style={{ fontSize: 12 }}>
                Score: <strong>{reproAudit.summary.reproScore}/100</strong> · Overhead:{' '}
                <strong>+{reproAudit.summary.estimatedThroughputOverheadPct.toFixed(1)}%</strong>
                <div style={{ marginTop: 4, color: 'var(--muted)' }}>
                  Bit: {reproAudit.summary.bitReproCount} · Stat: {reproAudit.summary.statReproCount}{' '}
                  · Non-Det: {reproAudit.summary.nonDetCount}
                </div>
              </div>
            </div>
          </div>

          <div className="section-stack">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Pipeline Stage</th>
                    <th>Classification</th>
                    <th>Root Cause &amp; Hardware / Numeric Mechanism</th>
                    <th>Mitigation</th>
                  </tr>
                </thead>
                <tbody>
                  {reproAudit.stages.map((st) => (
                    <tr key={st.stageId}>
                      <td>
                        <strong>{st.name}</strong>
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            st.status === 'bit_reproducible'
                              ? 'badge-ok'
                              : st.status === 'statistically_reproducible'
                                ? 'badge-warn'
                                : 'badge-bad'
                          }`}
                        >
                          {st.status === 'bit_reproducible' && <CheckCircle2 size={11} />}
                          {st.status === 'bit_reproducible'
                            ? 'BIT-EXACT'
                            : st.status === 'statistically_reproducible'
                              ? 'STAT-BOUNDED'
                              : 'NON-DET'}
                        </span>
                      </td>
                      <td style={{ fontSize: 12.8 }}>
                        <div>{st.why}</div>
                        <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 2 }}>
                          {st.hardwareOrNumericMechanism}
                        </div>
                      </td>
                      <td style={{ fontSize: 12.3, color: 'var(--info)' }}>{st.mitigation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: 6,
                }}
              >
                <span className="mono" style={{ fontSize: 12, color: 'var(--muted)' }}>
                  GENERATED SLURM + TORCHRUN + NCCL FLIGHT RECORDER MANIFEST
                </span>
                <button type="button" className="btn btn-sm" onClick={handleCopyManifest}>
                  <Copy size={12} />
                  {copiedManifest ? 'Copied sbatch script' : 'Copy Manifest'}
                </button>
              </div>
              <pre className="code-block">{reproAudit.slurmManifest}</pre>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION C: GPU-Hour Attribution */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">GPU-Hour &amp; Cluster Spend Attribution Ledger</h2>
            <p className="panel-subtitle">
              Maps Blackwell cluster hours back to teams and experiments, isolating checkpoint I/O
              and fault waste. Live lifecycle actions above update this ledger immediately.
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
              <DollarSign size={14} />
              <span className="mono">${gpuRate.toFixed(2)}/B200-hr</span>
              <input
                type="range"
                min={2.5}
                max={8.0}
                step={0.1}
                value={gpuRate}
                onChange={(e) => setGpuRate(Number(e.target.value))}
                style={{ width: 110 }}
              />
            </label>
          </div>
        </div>

        <div className="callout callout-gold" style={{ marginBottom: 14 }}>
          <div style={{ fontSize: 13.5 }}>
            <strong>Async Tiered Checkpointing + Auto-Drain Opportunity:</strong> Moving remaining
            synchronous-checkpoint jobs onto async tiered checkpointing reclaims an estimated{' '}
            <strong className="mono">
              {gpuAttr.totals.asyncSavingsPotentialGpuHours.toFixed(0)} GPU-hours
            </strong>{' '}
            (<strong className="mono">${Math.round(gpuAttr.totals.asyncSavingsPotentialUsd).toLocaleString()}</strong>{' '}
            at ${gpuRate.toFixed(2)}/GPU-hr).
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            <button
              type="button"
              className={`btn btn-sm ${teamFilter === 'ALL' ? 'btn-primary' : ''}`}
              onClick={() => setTeamFilter('ALL')}
            >
              All Teams
            </button>
            {gpuAttr.byTeam.map((t) => (
              <button
                key={t.team}
                type="button"
                className={`btn btn-sm ${teamFilter === t.team ? 'btn-primary' : ''}`}
                onClick={() => setTeamFilter(t.team)}
              >
                {t.team}
              </button>
            ))}
          </div>
        </div>

        <div className="grid-2">
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Team</th>
                  <th>GPU-Hrs</th>
                  <th>Efficiency</th>
                  <th>Waste Hrs</th>
                  <th>Spend</th>
                </tr>
              </thead>
              <tbody>
                {gpuAttr.byTeam.map((row) => (
                  <tr key={row.team}>
                    <td>
                      <strong>{row.team}</strong>
                      <div style={{ fontSize: 11.5, color: 'var(--muted)' }}>{row.runCount} runs</div>
                    </td>
                    <td className="mono">{row.totalGpuHours.toLocaleString()}</td>
                    <td className="mono" style={{ color: 'var(--ok)' }}>
                      {row.efficiencyPct.toFixed(1)}%
                    </td>
                    <td className="mono" style={{ color: 'var(--bad)' }}>
                      {row.wastedGpuHours.toLocaleString()}
                    </td>
                    <td className="mono">${Math.round(row.totalCostUsd).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="table-wrap" style={{ maxHeight: 280, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Total Hrs</th>
                  <th>Waste %</th>
                  <th>Wasted $</th>
                  <th>Primary Cause</th>
                </tr>
              </thead>
              <tbody>
                {filteredRunsAttr.map((row) => (
                  <tr key={row.runId}>
                    <td className="mono">{row.runId}</td>
                    <td className="mono">{row.totalGpuHours.toLocaleString()}</td>
                    <td
                      className="mono"
                      style={{ color: row.wastePct > 10 ? 'var(--bad)' : 'var(--muted)' }}
                    >
                      {row.wastePct.toFixed(1)}%
                    </td>
                    <td className="mono">${Math.round(row.wastedCostUsd).toLocaleString()}</td>
                    <td style={{ fontSize: 12, color: 'var(--muted)' }}>{row.wasteReason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
