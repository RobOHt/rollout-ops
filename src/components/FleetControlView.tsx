import { useMemo, useState } from 'react';
import { AlertTriangle, CheckCircle2, RotateCcw, Server, Zap } from 'lucide-react';
import {
  comparePolicies,
  FLEET_PRESETS,
  getPresetConfig,
  type FleetConfig,
  type FleetPresetId,
  type PolicyId,
  type PolicyResult,
} from '../engine/fleetSim';

const POLICY_COLORS: Record<PolicyId, string> = {
  round_robin: '#a82424',
  least_loaded: '#1f4e78',
  prefix_sticky: '#9a5b0c',
  cache_aware: '#186a46',
};

type TraceFilter = 'all' | 'context_init' | 'step' | 'sla_miss' | 'cache_miss';

export function FleetControlView() {
  const [config, setConfig] = useState<FleetConfig>(() => getPresetConfig('rl_policy_sweep'));
  const [selectedPolicyId, setSelectedPolicyId] = useState<PolicyId>('cache_aware');
  const [traceFilter, setTraceFilter] = useState<TraceFilter>('all');

  const comparison = useMemo(() => comparePolicies(config), [config]);

  const cacheAware = comparison.policies.find((p) => p.policyId === 'cache_aware')!;
  const roundRobin = comparison.policies.find((p) => p.policyId === 'round_robin')!;
  const selectedPolicy: PolicyResult =
    comparison.policies.find((p) => p.policyId === selectedPolicyId) ?? cacheAware;

  const filteredTrace = useMemo(() => {
    return selectedPolicy.traceSample.filter((row) => {
      if (traceFilter === 'context_init') return row.kind === 'context_init';
      if (traceFilter === 'step') return row.kind === 'step';
      if (traceFilter === 'sla_miss') return !row.slaMet;
      if (traceFilter === 'cache_miss') return !row.cacheHit;
      return true;
    });
  }, [selectedPolicy.traceSample, traceFilter]);

  const handleSelectPreset = (presetId: FleetPresetId) => {
    setConfig(getPresetConfig(presetId));
  };

  // SVG ECDF chart scaling
  const chartW = 640;
  const chartH = 235;
  const padL = 48;
  const padR = 18;
  const padT = 16;
  const padB = 34;
  const maxLat = useMemo(() => {
    const rawMax = Math.max(
      config.slaBudgetMs * 2.2,
      ...comparison.policies.map((p) => p.stepP95Ms * 1.15)
    );
    return Math.min(1200, Math.max(160, Math.ceil(rawMax / 50) * 50));
  }, [comparison.policies, config.slaBudgetMs]);

  const xScale = (ms: number) =>
    padL + (Math.min(ms, maxLat) / maxLat) * (chartW - padL - padR);
  const yScale = (cdf: number) => padT + (1 - cdf) * (chartH - padT - padB);

  const p99Speedup =
    cacheAware.stepP99Ms > 0 ? (roundRobin.stepP99Ms / cacheAware.stepP99Ms).toFixed(1) : '1.0';

  return (
    <div className="section-stack">
      <section className="hero-strip">
        <div>
          <div className="hero-kicker">Inference Fleet Orchestration · Stateful World Models</div>
          <h1 className="hero-heading">Cache-Aware Rollout Serving Control Plane</h1>
          <p className="hero-lead">
            World-model serving binds a mutable KV, encoder, and latent state cache to each
            autoregressive rollout across consecutive frame steps. Compare four routing and
            admission policies head-to-head on identical seeded traces with shared scene prefixes,
            VRAM budgets, and mid-rollout GPU card-freeze faults.
          </p>
        </div>
        <div className="hero-kpi-strip">
          <div className="mini-kpi">
            <div className="mini-kpi-label">Cache-Aware Hit</div>
            <div className="mini-kpi-val" style={{ color: 'var(--ok)' }}>
              {(cacheAware.cacheHitRate * 100).toFixed(1)}%
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Step P99 Latency</div>
            <div className="mini-kpi-val">
              {cacheAware.stepP99Ms.toFixed(1)} ms
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">P99 vs Round-Robin</div>
            <div className="mini-kpi-val" style={{ color: 'var(--ok)' }}>
              {p99Speedup}x faster
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Stalled Sessions</div>
            <div
              className="mini-kpi-val"
              style={{ color: cacheAware.stalledSessions === 0 ? 'var(--ok)' : 'var(--bad)' }}
            >
              {cacheAware.stalledSessions}
            </div>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Workload &amp; Fault Presets</h2>
            <p className="panel-subtitle">
              Start with any Physical AI serving scenario, then tune cluster parameters or inject a
              worker card-freeze hang below.
            </p>
          </div>
          <span className="badge badge-neutral">
            {comparison.sessionCount} rollouts · {comparison.uniqueScenes} unique scenes · seed{' '}
            {config.seed}
          </span>
        </div>
        <div className="preset-row">
          {FLEET_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className={`preset-btn ${config.presetId === preset.id ? 'active' : ''}`}
              onClick={() => handleSelectPreset(preset.id)}
              data-testid={`fleet-preset-${preset.id}`}
            >
              <div className="preset-btn-title">
                <span>{preset.name}</span>
                {preset.config.injectCardFreeze && (
                  <span className="badge badge-bad">Fault</span>
                )}
              </div>
              <div className="preset-btn-desc">{preset.tagline}</div>
            </button>
          ))}
        </div>
      </section>

      <div className="grid-sidebar">
        <aside className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Cluster &amp; Fault Controls</h2>
              <p className="panel-subtitle">Every adjustment replays all 4 policies live.</p>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleSelectPreset(config.presetId)}
            >
              <RotateCcw size={13} />
              Reset
            </button>
          </div>

          <div className="control-group">
            <label className="control-item">
              <span className="control-label">
                <span>Blackwell Workers</span>
                <span className="control-value">{config.workerCount} GPUs</span>
              </span>
              <input
                type="range"
                min={4}
                max={16}
                step={1}
                value={config.workerCount}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, workerCount: Number(e.target.value) }))
                }
              />
            </label>

            <label className="control-item">
              <span className="control-label">
                <span>KV VRAM Budget / Worker</span>
                <span className="control-value">{config.kvBudgetGb} GB</span>
              </span>
              <input
                type="range"
                min={24}
                max={96}
                step={4}
                value={config.kvBudgetGb}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, kvBudgetGb: Number(e.target.value) }))
                }
              />
            </label>

            <label className="control-item">
              <span className="control-label">
                <span>Frame-Chunk SLA Deadline</span>
                <span className="control-value">{config.slaBudgetMs} ms</span>
              </span>
              <input
                type="range"
                min={40}
                max={150}
                step={5}
                value={config.slaBudgetMs}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, slaBudgetMs: Number(e.target.value) }))
                }
              />
            </label>

            <label className="control-item">
              <span className="control-label">
                <span>Scene Prefix Reuse Ratio</span>
                <span className="control-value">{Math.round(config.prefixReuseRate * 100)}%</span>
              </span>
              <input
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={config.prefixReuseRate}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, prefixReuseRate: Number(e.target.value) }))
                }
              />
            </label>

            <label className="control-item">
              <span className="control-label">
                <span>Concurrent Rollout Sessions</span>
                <span className="control-value">{config.sessionCount}</span>
              </span>
              <input
                type="range"
                min={16}
                max={96}
                step={4}
                value={config.sessionCount}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, sessionCount: Number(e.target.value) }))
                }
              />
            </label>

            <label className="control-item">
              <span className="control-label">
                <span>Autoregressive Steps / Rollout</span>
                <span className="control-value">{config.stepsPerSession}</span>
              </span>
              <input
                type="range"
                min={6}
                max={20}
                step={2}
                value={config.stepsPerSession}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, stepsPerSession: Number(e.target.value) }))
                }
              />
            </label>

            <label className="toggle-row">
              <span>
                <strong>Inject GPU Card-Freeze Hang</strong>
                <div style={{ fontSize: 12, color: 'var(--muted)' }}>
                  Silently freezes worker b200-w{config.freezeWorkerId % config.workerCount} at t=
                  {config.freezeAtMs} ms
                </div>
              </span>
              <input
                type="checkbox"
                checked={config.injectCardFreeze}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, injectCardFreeze: e.target.checked }))
                }
                data-testid="toggle-card-freeze"
              />
            </label>

            {config.injectCardFreeze && (
              <label className="control-item">
                <span className="control-label">
                  <span>Frozen Worker Index</span>
                  <span className="control-value">
                    b200-w{config.freezeWorkerId % config.workerCount}
                  </span>
                </span>
                <input
                  type="range"
                  min={0}
                  max={config.workerCount - 1}
                  step={1}
                  value={config.freezeWorkerId % config.workerCount}
                  onChange={(e) =>
                    setConfig((prev) => ({ ...prev, freezeWorkerId: Number(e.target.value) }))
                  }
                />
              </label>
            )}
          </div>
        </aside>

        <div className="section-stack">
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Four-Policy Head-to-Head Benchmark</h2>
                <p className="panel-subtitle">
                  Click any policy row to inspect its cluster worker state and request execution
                  trace below.
                </p>
              </div>
              <span className="badge badge-gold">
                <Zap size={12} />
                {cacheAware.microBatchedSteps} micro-batched steps
              </span>
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Policy</th>
                    <th>Cache Hit</th>
                    <th>TTFF P99</th>
                    <th>Step P50</th>
                    <th>Step P99</th>
                    <th>SLA Miss</th>
                    <th>KV Evict</th>
                    <th>Stalls</th>
                    <th>Steps/s</th>
                  </tr>
                </thead>
                <tbody>
                  {comparison.policies.map((p) => {
                    const active = p.policyId === selectedPolicy.policyId;
                    return (
                      <tr
                        key={p.policyId}
                        className={`row-clickable ${active ? 'row-highlight' : ''}`}
                        onClick={() => setSelectedPolicyId(p.policyId)}
                        data-testid={`policy-row-${p.policyId}`}
                      >
                        <td>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                            <span
                              style={{
                                width: 9,
                                height: 9,
                                borderRadius: 99,
                                background: POLICY_COLORS[p.policyId],
                                flexShrink: 0,
                              }}
                            />
                            <div>
                              <strong style={{ color: 'var(--ink)' }}>{p.label}</strong>
                              {p.policyId === 'cache_aware' && (
                                <span
                                  className="badge badge-ok"
                                  style={{ marginLeft: 7, fontSize: 10 }}
                                >
                                  Recommended
                                </span>
                              )}
                            </div>
                          </div>
                        </td>
                        <td className="mono">{(p.cacheHitRate * 100).toFixed(1)}%</td>
                        <td className="mono">{p.ttffP99Ms.toFixed(1)} ms</td>
                        <td className="mono">{p.stepP50Ms.toFixed(1)} ms</td>
                        <td
                          className="mono"
                          style={{
                            fontWeight: 600,
                            color: p.stepP99Ms <= config.slaBudgetMs * 1.4 ? 'var(--ok)' : 'var(--bad)',
                          }}
                        >
                          {p.stepP99Ms.toFixed(1)} ms
                        </td>
                        <td className="mono">{(p.slaMissRate * 100).toFixed(1)}%</td>
                        <td
                          className="mono"
                          style={{ color: p.kvEvictions > 0 ? 'var(--warn)' : 'var(--ok)' }}
                        >
                          {p.kvEvictions}
                        </td>
                        <td
                          className="mono"
                          style={{
                            fontWeight: p.stalledSessions > 0 ? 700 : 400,
                            color: p.stalledSessions > 0 ? 'var(--bad)' : 'var(--ok)',
                          }}
                        >
                          {p.stalledSessions}
                        </td>
                        <td className="mono">{p.throughputStepsPerSec.toFixed(1)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Autoregressive Step Latency ECDF (P0 → P100)</h2>
                <p className="panel-subtitle">
                  Curves shifted farther left hold tighter tail latency against the{' '}
                  <span className="mono">{config.slaBudgetMs} ms</span> frame-chunk deadline.
                </p>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, fontSize: 12 }}>
                {comparison.policies.map((p) => (
                  <span key={p.policyId} style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <span
                      style={{
                        width: 12,
                        height: 3,
                        background: POLICY_COLORS[p.policyId],
                        display: 'inline-block',
                      }}
                    />
                    {p.label.split(' ')[0]}
                  </span>
                ))}
              </div>
            </div>

            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              style={{ width: '100%', height: 'auto', display: 'block' }}
              role="img"
              aria-label="Empirical cumulative distribution of step latencies across four serving policies"
            >
              {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
                <g key={tick}>
                  <line
                    x1={padL}
                    x2={chartW - padR}
                    y1={yScale(tick)}
                    y2={yScale(tick)}
                    stroke="#e8e6dc"
                    strokeDasharray={tick === 0 ? undefined : '3 3'}
                  />
                  <text
                    x={padL - 8}
                    y={yScale(tick) + 4}
                    textAnchor="end"
                    fontSize="10.5"
                    fontFamily="IBM Plex Mono, monospace"
                    fill="#67665e"
                  >
                    {Math.round(tick * 100)}%
                  </text>
                </g>
              ))}

              {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                const ms = Math.round(maxLat * frac);
                return (
                  <text
                    key={ms}
                    x={xScale(ms)}
                    y={chartH - 10}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontFamily="IBM Plex Mono, monospace"
                    fill="#67665e"
                  >
                    {ms}ms
                  </text>
                );
              })}

              {/* SLA Deadline Line */}
              <line
                x1={xScale(config.slaBudgetMs)}
                x2={xScale(config.slaBudgetMs)}
                y1={padT}
                y2={chartH - padB}
                stroke="#a82424"
                strokeWidth="1.5"
                strokeDasharray="5 4"
              />
              <text
                x={xScale(config.slaBudgetMs) + 5}
                y={padT + 12}
                fontSize="10.5"
                fontFamily="IBM Plex Mono, monospace"
                fontWeight="600"
                fill="#a82424"
              >
                SLA {config.slaBudgetMs}ms
              </text>

              {comparison.policies.map((p) => {
                const pts = p.ecdfPoints
                  .map((pt) => `${xScale(pt.latencyMs).toFixed(1)},${yScale(pt.cdf).toFixed(1)}`)
                  .join(' ');
                const isSelected = p.policyId === selectedPolicy.policyId;
                return (
                  <polyline
                    key={p.policyId}
                    fill="none"
                    stroke={POLICY_COLORS[p.policyId]}
                    strokeWidth={isSelected ? 2.8 : 1.7}
                    opacity={isSelected ? 1 : 0.72}
                    points={pts}
                  />
                );
              })}
            </svg>
          </section>
        </div>
      </div>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              Worker Fleet State — {selectedPolicy.label}
            </h2>
            <p className="panel-subtitle">{selectedPolicy.summary}</p>
          </div>
          <span className="badge badge-info">
            <Server size={12} />
            Mean Utilization {selectedPolicy.meanGpuUtilPct.toFixed(1)}%
          </span>
        </div>

        <div className="worker-grid">
          {selectedPolicy.workers.map((w) => {
            const pct = Math.min(100, Math.round((w.peakKvGb / Math.max(1, w.kvBudgetGb)) * 100));
            const barColor =
              w.status === 'frozen'
                ? '#a82424'
                : pct > 88
                  ? '#9a5b0c'
                  : '#186a46';
            return (
              <div
                key={w.workerId}
                className={`worker-card ${w.status === 'frozen' ? 'worker-frozen' : w.status === 'drained' ? 'worker-drained' : ''}`}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <strong className="mono" style={{ fontSize: 13 }}>
                    {w.name}
                  </strong>
                  <span
                    className={`badge ${
                      w.status === 'healthy'
                        ? 'badge-ok'
                        : w.status === 'drained'
                          ? 'badge-warn'
                          : 'badge-bad'
                    }`}
                  >
                    {w.status === 'healthy' && <CheckCircle2 size={11} />}
                    {w.status !== 'healthy' && <AlertTriangle size={11} />}
                    {w.status.toUpperCase()}
                  </span>
                </div>

                <div style={{ marginTop: 8, fontSize: 12, color: 'var(--muted)' }}>
                  Peak KV: <strong className="mono" style={{ color: 'var(--ink)' }}>{w.peakKvGb.toFixed(1)}</strong> /{' '}
                  <span className="mono">{w.kvBudgetGb} GB</span> ({pct}%)
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${pct}%`, background: barColor }} />
                </div>

                <div
                  className="mono"
                  style={{
                    marginTop: 8,
                    display: 'grid',
                    gridTemplateColumns: '1fr 1fr',
                    gap: 4,
                    fontSize: 11.5,
                    color: 'var(--muted)',
                  }}
                >
                  <span>Reqs: {w.handledRequests}</span>
                  <span>Util: {w.utilPct.toFixed(0)}%</span>
                  <span>Peak sess: {w.activeSessionsPeak}</span>
                  <span style={{ color: w.evictions > 0 ? 'var(--bad)' : 'var(--ok)' }}>
                    Evict: {w.evictions}
                  </span>
                </div>

                <div style={{ marginTop: 8, display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                  {w.residentScenes.slice(0, 5).map((sc) => (
                    <span
                      key={sc}
                      className="mono"
                      style={{
                        fontSize: 10.5,
                        padding: '1px 5px',
                        borderRadius: 4,
                        background: 'var(--surface)',
                        border: '1px solid var(--rule)',
                        color: 'var(--body)',
                      }}
                    >
                      {sc}
                    </span>
                  ))}
                  {w.residentScenes.length > 5 && (
                    <span className="mono" style={{ fontSize: 10.5, color: 'var(--muted)' }}>
                      +{w.residentScenes.length - 5}
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Stateful Rollout Request Trace ({selectedPolicy.label})</h2>
            <p className="panel-subtitle">
              First 60 routed context_init and autoregressive step calls showing cache hits,
              micro-batching, queue wait, and failover notes.
            </p>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {(
              [
                ['all', 'All'],
                ['context_init', 'context_init'],
                ['step', 'Steps'],
                ['cache_miss', 'Cache Misses'],
                ['sla_miss', 'SLA Misses'],
              ] as Array<[TraceFilter, string]>
            ).map(([id, text]) => (
              <button
                key={id}
                type="button"
                className={`btn btn-sm ${traceFilter === id ? 'btn-primary' : ''}`}
                onClick={() => setTraceFilter(id)}
              >
                {text}
              </button>
            ))}
          </div>
        </div>

        <div className="table-wrap" style={{ maxHeight: 330, overflowY: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Session</th>
                <th>Scene</th>
                <th>Op</th>
                <th>Worker</th>
                <th>Cache</th>
                <th>Batch</th>
                <th>Queue + Compute</th>
                <th>Total</th>
                <th>Note</th>
              </tr>
            </thead>
            <tbody>
              {filteredTrace.slice(0, 35).map((row) => (
                <tr key={row.reqId}>
                  <td className="mono muted">{row.reqId}</td>
                  <td className="mono">{row.sessionId}</td>
                  <td className="mono">{row.sceneId}</td>
                  <td className="mono">
                    {row.kind === 'context_init' ? 'init' : `step[${row.stepIdx}]`}
                  </td>
                  <td className="mono">b200-w{row.workerId}</td>
                  <td>
                    <span className={`badge ${row.cacheHit ? 'badge-ok' : 'badge-warn'}`}>
                      {row.cacheHit ? 'HIT' : 'MISS'}
                    </span>
                  </td>
                  <td className="mono">x{row.batchSize}</td>
                  <td className="mono muted">
                    {row.queueMs.toFixed(1)} + {row.computeMs.toFixed(1)}
                  </td>
                  <td
                    className="mono"
                    style={{
                      fontWeight: 600,
                      color: row.slaMet ? 'var(--ink)' : 'var(--bad)',
                    }}
                  >
                    {row.totalMs.toFixed(1)} ms
                  </td>
                  <td style={{ fontSize: 12.5, color: 'var(--muted)' }}>{row.note}</td>
                </tr>
              ))}
              {filteredTrace.length === 0 && (
                <tr>
                  <td colSpan={10} style={{ textAlign: 'center', color: 'var(--muted)', padding: 18 }}>
                    No trace records match this filter for {selectedPolicy.label}.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
