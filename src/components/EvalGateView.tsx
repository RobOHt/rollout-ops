import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertOctagon,
  AlertTriangle,
  CheckCircle2,
  Copy,
  Download,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import {
  DEFAULT_THRESHOLDS,
  EVAL_SCENARIOS,
  evaluateScenario,
  formatMarkdownReport,
  generateSeedTrajectory,
  type EvalScenarioId,
  type GateThresholds,
} from '../engine/evalGate';

export function EvalGateView() {
  const [scenarioId, setScenarioId] = useState<EvalScenarioId>('fp8_vae_outlier');
  const [thresholds, setThresholds] = useState<GateThresholds>(() => ({ ...DEFAULT_THRESHOLDS }));
  const [selectedSeedIndex, setSelectedSeedIndex] = useState<number | null>(null);
  const [frameStep, setFrameStep] = useState<number>(48);
  const [playing, setPlaying] = useState<boolean>(false);
  const [copiedFlag, setCopiedFlag] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const result = useMemo(
    () => evaluateScenario(scenarioId, thresholds),
    [scenarioId, thresholds]
  );

  // Default to the worst tail regression seed whenever scenario changes
  const activeSeedIndex = selectedSeedIndex ?? result.seeds[0].seedIndex;
  const activeSeedRecord =
    result.seeds.find((s) => s.seedIndex === activeSeedIndex) ?? result.seeds[0];

  const trajectory = useMemo(
    () => generateSeedTrajectory(result, activeSeedRecord.seedIndex),
    [result, activeSeedRecord.seedIndex]
  );

  const currentFrame = trajectory.frames[Math.min(60, Math.max(0, frameStep))];

  useEffect(() => {
    setSelectedSeedIndex(null);
    setFrameStep(scenarioId === 'cp_seam_regression' ? 48 : 50);
    setPlaying(false);
  }, [scenarioId]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setFrameStep((prev) => (prev >= 60 ? 0 : prev + 1));
    }, 95);
    return () => window.clearInterval(id);
  }, [playing]);

  // Draw synchronized trajectory canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = 620;
    const height = 310;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Warm paper lab canvas background
    ctx.fillStyle = '#fbfaf6';
    ctx.fillRect(0, 0, width, height);

    const toPx = (x: number, y: number): [number, number] => [
      ((x + 1.0) / 2.0) * (width - 64) + 32,
      ((1.0 - y) / 2.0) * (height - 48) + 24,
    ];

    // Subtle metric grid
    ctx.strokeStyle = '#ece9df';
    ctx.lineWidth = 1;
    for (let gx = -0.8; gx <= 0.81; gx += 0.2) {
      const [px] = toPx(gx, 0);
      ctx.beginPath();
      ctx.moveTo(px, 16);
      ctx.lineTo(px, height - 16);
      ctx.stroke();
    }
    for (let gy = -0.8; gy <= 0.81; gy += 0.4) {
      const [, py] = toPx(0, gy);
      ctx.beginPath();
      ctx.moveTo(20, py);
      ctx.lineTo(width - 20, py);
      ctx.stroke();
    }

    // Obstacles / contact zones
    for (const obs of trajectory.obstacles) {
      const [ox, oy] = toPx(obs.x - obs.w / 2, obs.y + obs.h / 2);
      const [ox2, oy2] = toPx(obs.x + obs.w / 2, obs.y - obs.h / 2);
      ctx.fillStyle = 'rgba(139, 138, 128, 0.14)';
      ctx.strokeStyle = '#b9b6a8';
      ctx.lineWidth = 1.2;
      ctx.fillRect(ox, oy, ox2 - ox, oy2 - oy);
      ctx.strokeRect(ox, oy, ox2 - ox, oy2 - oy);
      ctx.fillStyle = '#67665e';
      ctx.font = '10.5px "IBM Plex Mono", monospace';
      ctx.fillText(obs.label, ox + 5, oy + 14);
    }

    // Goal target ring
    const [gx, gy] = toPx(trajectory.goal.x, trajectory.goal.y);
    ctx.beginPath();
    ctx.arc(gx, gy, 15, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(24, 106, 70, 0.12)';
    ctx.fill();
    ctx.strokeStyle = '#186a46';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = '#186a46';
    ctx.font = '10.5px "IBM Plex Mono", monospace';
    ctx.fillText('GOAL', gx - 14, gy - 20);

    // Draw trajectory path up to current step
    const drawCurve = (
      selector: (f: (typeof trajectory.frames)[number]) => { x: number; y: number },
      color: string,
      widthPx: number,
      dashed = false
    ) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = widthPx;
      if (dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let i = 0; i <= frameStep; i++) {
        const pt = selector(trajectory.frames[i]);
        const [px, py] = toPx(pt.x, pt.y);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };

    // Full faint future hardware reference guide
    ctx.save();
    ctx.strokeStyle = 'rgba(38, 37, 31, 0.22)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    trajectory.frames.forEach((f, idx) => {
      const [px, py] = toPx(f.hwRef.x, f.hwRef.y);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();

    drawCurve((f) => f.hwRef, '#26251f', 1.8, true);
    drawCurve((f) => f.baseline, '#1f4e78', 2.2, false);
    drawCurve(
      (f) => f.candidate,
      currentFrame.candidate.contactViolation || currentFrame.candidate.vaeOutlierScore > 4.5
        ? '#a82424'
        : '#186a46',
      2.6,
      false
    );

    // Divergence connector between real-hardware trace and candidate at current frame
    const [hx, hy] = toPx(currentFrame.hwRef.x, currentFrame.hwRef.y);
    const [bx, by] = toPx(currentFrame.baseline.x, currentFrame.baseline.y);
    const [cx, cy] = toPx(currentFrame.candidate.x, currentFrame.candidate.y);

    ctx.save();
    ctx.strokeStyle = 'rgba(168, 36, 36, 0.65)';
    ctx.setLineDash([2, 2]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(hx, hy);
    ctx.lineTo(cx, cy);
    ctx.stroke();
    ctx.restore();

    // Agent markers
    const drawDot = (x: number, y: number, fill: string, r: number, stroke = '#ffffff') => {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.6;
      ctx.stroke();
    };

    drawDot(hx, hy, '#26251f', 4.5);
    drawDot(bx, by, '#1f4e78', 5);
    drawDot(
      cx,
      cy,
      currentFrame.candidate.contactViolation ? '#a82424' : '#186a46',
      6.5
    );

    if (currentFrame.candidate.contactViolation) {
      ctx.beginPath();
      ctx.arc(cx, cy, 13, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(168, 36, 36, 0.75)';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }

    // Legend strip inside top-left
    ctx.fillStyle = '#26251f';
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillText(
      `t=${String(frameStep).padStart(2, '0')}/60 (${(frameStep * 0.1).toFixed(1)}s) · ${trajectory.seedId} · ${trajectory.suite}`,
      14,
      18
    );
  }, [trajectory, frameStep, currentFrame]);

  // Horizon drift SVG chart
  const hW = 560;
  const hH = 225;
  const hPadL = 48;
  const hPadR = 16;
  const hPadT = 16;
  const hPadB = 32;
  const maxDriftY = Math.max(
    0.4,
    ...result.horizonCurve.map((pt) => Math.max(pt.baseP95, pt.candP95) * 1.15)
  );
  const hxScale = (step: number) => hPadL + (step / 60) * (hW - hPadL - hPadR);
  const hyScale = (m: number) => hPadT + (1 - m / maxDriftY) * (hH - hPadT - hPadB);

  const handleCopy = (label: string, text: string) => {
    navigator.clipboard?.writeText(text).catch(() => undefined);
    setCopiedFlag(label);
    window.setTimeout(() => setCopiedFlag(null), 1800);
  };

  const handleDownloadJson = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rollout-ci-${result.candidateId}-${result.scenarioId}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const verdictBadgeClass =
    result.verdict === 'PROMOTE'
      ? 'badge-ok'
      : result.verdict === 'WARN'
        ? 'badge-warn'
        : 'badge-bad';

  return (
    <div className="section-stack">
      <section className="hero-strip">
        <div>
          <div className="hero-kicker">Model Evaluation in CI · Non-Scalar Rollout Suites</div>
          <h1 className="hero-heading">Distributional Checkpoint Regression Gate</h1>
          <p className="hero-lead">
            For generative and embodied world models, quality is a distribution across horizons
            and seeds rather than a scalar pass/fail. Compare 48-seed rollout suites with paired
            bootstrap confidence intervals, Wasserstein-1, KS tests, and frame-by-frame trajectory
            inspection before promoting checkpoints.
          </p>
        </div>
        <div className="hero-kpi-strip">
          <div className="mini-kpi">
            <div className="mini-kpi-label">CI Gate Verdict</div>
            <div
              className="mini-kpi-val"
              style={{
                color:
                  result.verdict === 'PROMOTE'
                    ? 'var(--ok)'
                    : result.verdict === 'WARN'
                      ? 'var(--warn)'
                      : 'var(--bad)',
              }}
              data-testid="eval-verdict-kpi"
            >
              {result.verdict}
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Δ P95 Drift</div>
            <div className="mini-kpi-val">
              {result.stats.deltaP95Drift.pointEstimate >= 0 ? '+' : ''}
              {result.stats.deltaP95Drift.pointEstimate.toFixed(3)}m
            </div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Wasserstein-1</div>
            <div className="mini-kpi-val">{result.stats.wasserstein1M.toFixed(4)}m</div>
          </div>
          <div className="mini-kpi">
            <div className="mini-kpi-label">Step Latency</div>
            <div className="mini-kpi-val">{result.summary.candStepLatencyMs.toFixed(1)} ms</div>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Checkpoint CI Candidates (vs Baseline ckpt-140k)</h2>
            <p className="panel-subtitle">
              Select a nightly or PR candidate checkpoint to inspect its 48-seed distribution and
              per-seed physical rollout traces.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleCopy('md', formatMarkdownReport(result))}
            >
              <Copy size={13} />
              {copiedFlag === 'md' ? 'Copied CI Summary' : 'Copy GitHub CI Markdown'}
            </button>
            <button type="button" className="btn btn-sm" onClick={handleDownloadJson}>
              <Download size={13} />
              Export JSON
            </button>
          </div>
        </div>

        <div className="preset-row">
          {EVAL_SCENARIOS.map((sc) => (
            <button
              key={sc.id}
              type="button"
              className={`preset-btn ${scenarioId === sc.id ? 'active' : ''}`}
              onClick={() => setScenarioId(sc.id)}
              data-testid={`eval-scenario-${sc.id}`}
            >
              <div className="preset-btn-title">
                <span>{sc.shortTitle}</span>
                <span
                  className={`badge ${
                    sc.expectedVerdict === 'PROMOTE'
                      ? 'badge-ok'
                      : sc.expectedVerdict === 'WARN'
                        ? 'badge-warn'
                        : 'badge-bad'
                  }`}
                >
                  {sc.expectedVerdict}
                </span>
              </div>
              <div className="preset-btn-desc">{sc.configSummary}</div>
            </button>
          ))}
        </div>
      </section>

      {/* Verdict & Naive-Mean Blind Spot Callout */}
      <section
        className={`callout ${
          result.verdict === 'PROMOTE'
            ? 'callout-ok'
            : result.verdict === 'WARN'
              ? 'callout-warn'
              : 'callout-bad'
        }`}
      >
        <div style={{ flex: '1 1 480px' }}>
          <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
            <span className={`badge ${verdictBadgeClass}`}>
              {result.verdict === 'PROMOTE' && <CheckCircle2 size={12} />}
              {result.verdict === 'WARN' && <AlertTriangle size={12} />}
              {result.verdict === 'BLOCK' && <AlertOctagon size={12} />}
              CI GATE: {result.verdict}
            </span>
            <span className="badge badge-neutral">
              Naive Mean Gate: {result.naiveMeanVerdict}
            </span>
            {result.naiveMeanMissedRegression && (
              <span className="badge badge-gold" data-testid="naive-missed-badge">
                Naive Mean Missed Tail Regression
              </span>
            )}
            <span className="mono muted" style={{ fontSize: 12 }}>
              commit {result.commitSha} · {result.candidateId} vs {result.baselineId}
            </span>
          </div>
          <p style={{ margin: '8px 0 6px', fontSize: 14, color: 'var(--ink)' }}>
            {result.description}
          </p>
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13.5 }}>
            {result.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>

        <div style={{ flex: '1 1 320px', maxWidth: 460 }}>
          <div style={{ fontSize: 11.5, fontFamily: 'var(--mono)', color: 'var(--muted)', marginBottom: 4 }}>
            REPRODUCE / BISECT COMMAND
          </div>
          <pre className="code-block" style={{ fontSize: 11.5, padding: '10px 12px', whiteSpace: 'pre-wrap' }}>
            {result.bisectCommand}
          </pre>
          <button
            type="button"
            className="btn btn-sm"
            style={{ marginTop: 6 }}
            onClick={() => handleCopy('bisect', result.bisectCommand)}
          >
            <Copy size={12} />
            {copiedFlag === 'bisect' ? 'Copied' : 'Copy bisect command'}
          </button>
        </div>
      </section>

      {/* Visual Trajectory Player + Horizon Curve */}
      <div className="grid-wide-left">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Non-Scalar Rollout Trajectory Diff Player</h2>
              <p className="panel-subtitle">
                Comparing real-hardware reference (dashed), baseline{' '}
                <span className="mono">{result.baselineId}</span> (blue), and candidate{' '}
                <span className="mono">{result.candidateId}</span> (green / red on fault).
              </p>
            </div>
            <select
              className="select-input"
              style={{ width: 220 }}
              aria-label="Select rollout seed"
              value={activeSeedRecord.seedIndex}
              onChange={(e) => setSelectedSeedIndex(Number(e.target.value))}
              data-testid="seed-select"
            >
              {result.seeds.map((s) => (
                <option key={s.seedIndex} value={s.seedIndex}>
                  {s.seedId} ({s.driftDeltaM >= 0 ? '+' : ''}
                  {s.driftDeltaM.toFixed(3)}m) · {s.suite.split(' ')[0]}
                </option>
              ))}
            </select>
          </div>

          <canvas ref={canvasRef} className="canvas-frame" />

          {/* Temporal outlier / seam frame-strip scrubber */}
          <div style={{ marginTop: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--muted)', marginBottom: 4 }}>
              <span className="mono">Frame-strip outlier &amp; contact heatmap (click any step)</span>
              <span className="mono">
                Step {frameStep} · Cand Drift {currentFrame.candidate.driftM.toFixed(3)}m · VAE Outlier{' '}
                {currentFrame.candidate.vaeOutlierScore.toFixed(2)}σ
              </span>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(61, 1fr)', gap: 1 }}>
              {trajectory.frames.map((f) => {
                const bg = f.candidate.contactViolation
                  ? '#a82424'
                  : f.candidate.chunkSeamJump
                    ? '#c69a24'
                    : f.candidate.vaeOutlierScore > 4.2
                      ? '#d97706'
                      : '#d6d4c8';
                return (
                  <button
                    key={f.step}
                    type="button"
                    title={`Step ${f.step}: cand drift ${f.candidate.driftM}m, VAE ${f.candidate.vaeOutlierScore}σ`}
                    onClick={() => setFrameStep(f.step)}
                    style={{
                      height: 14,
                      padding: 0,
                      border: f.step === frameStep ? '1.5px solid #11110e' : 'none',
                      background: bg,
                      cursor: 'pointer',
                    }}
                  />
                );
              })}
            </div>
          </div>

          <div
            style={{
              marginTop: 12,
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => setPlaying((p) => !p)}
                data-testid="play-trajectory-btn"
              >
                {playing ? <Pause size={13} /> : <Play size={13} />}
                {playing ? 'Pause' : 'Play Rollout'}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setPlaying(false);
                  setFrameStep(0);
                }}
              >
                <RotateCcw size={13} />
                t=0
              </button>
            </div>
            <input
              type="range"
              min={0}
              max={60}
              value={frameStep}
              onChange={(e) => {
                setPlaying(false);
                setFrameStep(Number(e.target.value));
              }}
              style={{ flex: '1 1 220px' }}
              aria-label="Rollout frame step"
            />
            <div style={{ display: 'flex', gap: 6 }}>
              {currentFrame.candidate.contactViolation && (
                <span className="badge badge-bad">Contact Penetration</span>
              )}
              {currentFrame.candidate.chunkSeamJump && (
                <span className="badge badge-warn">CP Seam Discontinuity</span>
              )}
              {currentFrame.candidate.vaeOutlierScore > 4.5 && (
                <span className="badge badge-bad">FP8 VAE Outlier</span>
              )}
              {!currentFrame.candidate.contactViolation &&
                !currentFrame.candidate.chunkSeamJump &&
                currentFrame.candidate.vaeOutlierScore <= 4.5 && (
                  <span className="badge badge-ok">Nominal Frame</span>
                )}
            </div>
          </div>
        </section>

        <div className="section-stack">
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Horizon Rollout Drift Envelope (t=0..60)</h2>
                <p className="panel-subtitle">
                  P50 &amp; P95 divergence vs real-hardware trace across 48 seeds.
                </p>
              </div>
              <div style={{ display: 'flex', gap: 10, fontSize: 11.5 }}>
                <span style={{ color: '#1f4e78', fontWeight: 600 }}>— Base P95</span>
                <span style={{ color: '#a82424', fontWeight: 600 }}>— Cand P95</span>
                <span style={{ color: '#186a46', fontWeight: 600 }}>-- Cand P50</span>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${hW} ${hH}`}
              style={{ width: '100%', height: 'auto', display: 'block' }}
              role="img"
              aria-label="Horizon rollout drift percentiles across steps 0 to 60"
            >
              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const val = maxDriftY * f;
                return (
                  <g key={f}>
                    <line
                      x1={hPadL}
                      x2={hW - hPadR}
                      y1={hyScale(val)}
                      y2={hyScale(val)}
                      stroke="#eceae0"
                      strokeDasharray={f === 0 ? undefined : '3 3'}
                    />
                    <text
                      x={hPadL - 6}
                      y={hyScale(val) + 4}
                      textAnchor="end"
                      fontSize="10.5"
                      fontFamily="IBM Plex Mono, monospace"
                      fill="#67665e"
                    >
                      {val.toFixed(2)}m
                    </text>
                  </g>
                );
              })}

              {[0, 16, 32, 48, 60].map((step) => (
                <g key={step}>
                  <line
                    x1={hxScale(step)}
                    x2={hxScale(step)}
                    y1={hPadT}
                    y2={hH - hPadB}
                    stroke="#efede4"
                  />
                  <text
                    x={hxScale(step)}
                    y={hH - 10}
                    textAnchor="middle"
                    fontSize="10.5"
                    fontFamily="IBM Plex Mono, monospace"
                    fill="#67665e"
                  >
                    t={step}
                  </text>
                </g>
              ))}

              {/* Shaded P10-P95 candidate fan */}
              <polygon
                fill="rgba(168, 36, 36, 0.09)"
                points={[
                  ...result.horizonCurve.map((pt) => `${hxScale(pt.step).toFixed(1)},${hyScale(pt.candP95).toFixed(1)}`),
                  ...[...result.horizonCurve]
                    .reverse()
                    .map((pt) => `${hxScale(pt.step).toFixed(1)},${hyScale(pt.candP10).toFixed(1)}`),
                ].join(' ')}
              />

              <polyline
                fill="none"
                stroke="#1f4e78"
                strokeWidth="2"
                strokeDasharray="4 3"
                points={result.horizonCurve
                  .map((pt) => `${hxScale(pt.step).toFixed(1)},${hyScale(pt.baseP95).toFixed(1)}`)
                  .join(' ')}
              />
              <polyline
                fill="none"
                stroke="#186a46"
                strokeWidth="1.8"
                strokeDasharray="3 3"
                points={result.horizonCurve
                  .map((pt) => `${hxScale(pt.step).toFixed(1)},${hyScale(pt.candP50).toFixed(1)}`)
                  .join(' ')}
              />
              <polyline
                fill="none"
                stroke="#a82424"
                strokeWidth="2.6"
                points={result.horizonCurve
                  .map((pt) => `${hxScale(pt.step).toFixed(1)},${hyScale(pt.candP95).toFixed(1)}`)
                  .join(' ')}
              />

              {/* Current playhead line */}
              <line
                x1={hxScale(frameStep)}
                x2={hxScale(frameStep)}
                y1={hPadT}
                y2={hH - hPadB}
                stroke="#11110e"
                strokeWidth="1.2"
              />
            </svg>
          </section>

          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Gate Threshold Sensitivity</h2>
                <p className="panel-subtitle">Tune CI budgets to test promotion boundaries live.</p>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setThresholds({ ...DEFAULT_THRESHOLDS })}
              >
                Defaults
              </button>
            </div>
            <div className="control-group">
              <label className="control-item">
                <span className="control-label">
                  <span>Max ΔP95 Drift Block Ceiling</span>
                  <span className="control-value">+{thresholds.maxDeltaP95DriftM.toFixed(3)}m</span>
                </span>
                <input
                  type="range"
                  min={0.03}
                  max={0.22}
                  step={0.005}
                  value={thresholds.maxDeltaP95DriftM}
                  onChange={(e) =>
                    setThresholds((t) => ({ ...t, maxDeltaP95DriftM: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="control-item">
                <span className="control-label">
                  <span>Max Wasserstein-1 Block Ceiling</span>
                  <span className="control-value">{thresholds.maxWassersteinM.toFixed(3)}m</span>
                </span>
                <input
                  type="range"
                  min={0.015}
                  max={0.09}
                  step={0.005}
                  value={thresholds.maxWassersteinM}
                  onChange={(e) =>
                    setThresholds((t) => ({ ...t, maxWassersteinM: Number(e.target.value) }))
                  }
                />
              </label>
            </div>
          </section>
        </div>
      </div>

      {/* Distribution Stats + Suite Breakdown */}
      <div className="grid-2">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Distributional Statistics (1,000-Resample Bootstrap)</h2>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Baseline</th>
                  <th>Candidate</th>
                  <th>Δ / 95% CI</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Mean Final Drift</td>
                  <td className="mono">{result.summary.baseMeanDriftM.toFixed(4)}m</td>
                  <td className="mono">{result.summary.candMeanDriftM.toFixed(4)}m</td>
                  <td className="mono">
                    {result.stats.deltaMeanDrift.pointEstimate >= 0 ? '+' : ''}
                    {result.stats.deltaMeanDrift.pointEstimate.toFixed(4)}m [
                    {result.stats.deltaMeanDrift.ciLow.toFixed(3)},{' '}
                    {result.stats.deltaMeanDrift.ciHigh.toFixed(3)}]
                  </td>
                </tr>
                <tr className="row-highlight">
                  <td>
                    <strong>P95 Tail Drift</strong>
                  </td>
                  <td className="mono">{result.summary.baseP95DriftM.toFixed(4)}m</td>
                  <td className="mono">
                    <strong>{result.summary.candP95DriftM.toFixed(4)}m</strong>
                  </td>
                  <td className="mono">
                    <strong>
                      {result.stats.deltaP95Drift.pointEstimate >= 0 ? '+' : ''}
                      {result.stats.deltaP95Drift.pointEstimate.toFixed(4)}m
                    </strong>{' '}
                    [{result.stats.deltaP95Drift.ciLow.toFixed(3)},{' '}
                    {result.stats.deltaP95Drift.ciHigh.toFixed(3)}]
                  </td>
                </tr>
                <tr>
                  <td>Policy Success Rate</td>
                  <td className="mono">{result.summary.basePolicySuccessPct.toFixed(1)}%</td>
                  <td className="mono">{result.summary.candPolicySuccessPct.toFixed(1)}%</td>
                  <td className="mono">
                    {result.stats.deltaSuccessPct.pointEstimate >= 0 ? '+' : ''}
                    {result.stats.deltaSuccessPct.pointEstimate.toFixed(1)} pp
                  </td>
                </tr>
                <tr>
                  <td>Contact Violation Rate</td>
                  <td className="mono">{result.summary.baseContactViolationPct.toFixed(1)}%</td>
                  <td className="mono">{result.summary.candContactViolationPct.toFixed(1)}%</td>
                  <td className="mono">
                    {(
                      result.summary.candContactViolationPct - result.summary.baseContactViolationPct
                    ).toFixed(1)}{' '}
                    pp
                  </td>
                </tr>
                <tr>
                  <td>Two-Sample Tests</td>
                  <td colSpan={3} className="mono" style={{ fontSize: 12.5 }}>
                    W1={result.stats.wasserstein1M.toFixed(4)}m · KS D=
                    {result.stats.ksStatistic.toFixed(4)} (p={result.stats.ksPValue.toFixed(4)}) ·
                    Mann-Whitney p={result.stats.mannWhitneyPValue.toFixed(4)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Per-Suite Breakdown (12 Seeds Each)</h2>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Embodied Suite</th>
                  <th>Base P95</th>
                  <th>Cand P95</th>
                  <th>Success Δ</th>
                  <th>Contacts</th>
                </tr>
              </thead>
              <tbody>
                {result.suiteBreakdown.map((row) => (
                  <tr key={row.suite}>
                    <td>{row.suite}</td>
                    <td className="mono">{row.baseP95DriftM.toFixed(3)}m</td>
                    <td
                      className="mono"
                      style={{
                        fontWeight: 600,
                        color:
                          row.candP95DriftM - row.baseP95DriftM > 0.06
                            ? 'var(--bad)'
                            : 'var(--ink)',
                      }}
                    >
                      {row.candP95DriftM.toFixed(3)}m
                    </td>
                    <td className="mono">
                      {(row.candSuccessPct - row.baseSuccessPct >= 0 ? '+' : '') +
                        (row.candSuccessPct - row.baseSuccessPct).toFixed(1)}{' '}
                      pp
                    </td>
                    <td className="mono">{row.candContactCount}/12</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Worst Tail Seeds Table */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">All 48 Seeded Rollouts (Sorted by Worst Tail Drift)</h2>
            <p className="panel-subtitle">
              Click any seed to inspect its synchronized real-hardware vs baseline vs candidate
              rollout in the trajectory player above.
            </p>
          </div>
        </div>
        <div className="table-wrap" style={{ maxHeight: 300, overflowY: 'auto' }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Seed</th>
                <th>Suite</th>
                <th>Base Drift</th>
                <th>Cand Drift</th>
                <th>Δ Drift</th>
                <th>Policy</th>
                <th>VAE Peak</th>
                <th>Tag</th>
              </tr>
            </thead>
            <tbody>
              {result.seeds.slice(0, 20).map((s) => (
                <tr
                  key={s.seedIndex}
                  className={`row-clickable ${s.seedIndex === activeSeedRecord.seedIndex ? 'row-highlight' : ''}`}
                  onClick={() => {
                    setSelectedSeedIndex(s.seedIndex);
                    setFrameStep(s.worstStep);
                  }}
                >
                  <td className="mono">{s.seedId}</td>
                  <td>{s.suite}</td>
                  <td className="mono">{s.baseFinalDriftM.toFixed(3)}m</td>
                  <td className="mono">{s.candFinalDriftM.toFixed(3)}m</td>
                  <td
                    className="mono"
                    style={{
                      fontWeight: 600,
                      color: s.driftDeltaM > 0.05 ? 'var(--bad)' : 'var(--ok)',
                    }}
                  >
                    {s.driftDeltaM >= 0 ? '+' : ''}
                    {s.driftDeltaM.toFixed(3)}m
                  </td>
                  <td>
                    <span className={`badge ${s.candSuccess ? 'badge-ok' : 'badge-bad'}`}>
                      {s.candSuccess ? 'SUCCESS' : 'FAIL'}
                    </span>
                  </td>
                  <td className="mono">{s.vaeOutlierPeak.toFixed(2)}σ</td>
                  <td>
                    <span
                      className={`badge ${
                        s.failureTag === 'none'
                          ? 'badge-neutral'
                          : s.failureTag === 'hw_corner_drift'
                            ? 'badge-warn'
                            : 'badge-bad'
                      }`}
                    >
                      {s.failureTag}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
