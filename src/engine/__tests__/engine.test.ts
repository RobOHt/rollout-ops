import { describe, expect, it } from 'vitest';
import { comparePolicies, FLEET_PRESETS, getPresetConfig } from '../fleetSim';
import {
  evaluateScenario,
  formatMarkdownReport,
  generateSeedTrajectory,
  ksTwoSample,
  mannWhitneyU,
  wasserstein1d,
} from '../evalGate';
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
} from '../reproAudit';
import { SeededRng } from '../prng';

describe('Rollout Ops TypeScript Engines', () => {
  it('SeededRng is deterministic and bounded in [0, 1)', () => {
    const r1 = new SeededRng(2026);
    const r2 = new SeededRng(2026);
    const seq1 = Array.from({ length: 64 }, () => r1.next());
    const seq2 = Array.from({ length: 64 }, () => r2.next());
    expect(seq1).toEqual(seq2);
    expect(seq1.every((v) => v >= 0 && v < 1)).toBe(true);
  });

  it('Cache-Aware Control Plane outperforms Round-Robin across all 4 presets', () => {
    for (const preset of FLEET_PRESETS) {
      const res = comparePolicies(getPresetConfig(preset.id));
      const rr = res.policies.find((p) => p.policyId === 'round_robin')!;
      const ca = res.policies.find((p) => p.policyId === 'cache_aware')!;
      expect(ca.cacheHitRate).toBeGreaterThan(rr.cacheHitRate);
      expect(ca.stepP99Ms).toBeLessThan(rr.stepP99Ms);
      expect(ca.slaMissRate).toBeLessThanOrEqual(rr.slaMissRate);
    }
  });

  it('Card-freeze failover drains the frozen worker with zero stalled sessions', () => {
    const cfg = getPresetConfig('card_freeze_failover');
    const res = comparePolicies(cfg);
    const ca = res.policies.find((p) => p.policyId === 'cache_aware')!;
    const rr = res.policies.find((p) => p.policyId === 'round_robin')!;
    expect(rr.stalledSessions).toBeGreaterThan(0);
    expect(ca.stalledSessions).toBe(0);
    expect(ca.workers[cfg.freezeWorkerId].status).toBe('drained');
  });

  it('Distributional CI gate catches FP8 VAE outlier tail drift missed by naive mean check', () => {
    const fp8 = evaluateScenario('fp8_vae_outlier');
    expect(fp8.verdict).toBe('BLOCK');
    expect(fp8.naiveMeanVerdict).toBe('PASS');
    expect(fp8.naiveMeanMissedRegression).toBe(true);
    expect(fp8.stats.deltaP95Drift.pointEstimate).toBeGreaterThan(0.08);

    const traj = generateSeedTrajectory(fp8, fp8.seeds[0].seedIndex);
    expect(traj.frames.length).toBe(61);
    expect(traj.frames[60].candidate.driftM).toBeCloseTo(fp8.seeds[0].candFinalDriftM, 2);

    const md = formatMarkdownReport(fp8);
    expect(md).toContain('ckpt-142k');
    expect(md).toContain('BLOCK');
  });

  it('Distributional CI gate yields exact expected verdicts across all 4 scenarios', () => {
    expect(evaluateScenario('fp8_vae_outlier').verdict).toBe('BLOCK');
    expect(evaluateScenario('bf16_vae_fix').verdict).toBe('PROMOTE');
    expect(evaluateScenario('cp_seam_regression').verdict).toBe('BLOCK');
    expect(evaluateScenario('hw_trace_divergence').verdict).toBe('WARN');
  });

  it('Statistical primitives handle identical and shifted samples accurately', () => {
    const a = [0.1, 0.12, 0.14, 0.16, 0.18, 0.2];
    const b = a.map((v) => v + 0.5);
    expect(wasserstein1d(a, a)).toBe(0);
    expect(wasserstein1d(a, b)).toBeCloseTo(0.5, 6);
    expect(ksTwoSample(a, a)).toEqual([0, 1]);
    expect(ksTwoSample(a, b)[1]).toBeLessThan(0.01);
    expect(mannWhitneyU(a, b)[1]).toBeLessThan(0.01);
  });

  it('Reproducibility audit classifies strict, production, and fragile recipes accurately', () => {
    const strict = auditReproducibility(REPRO_PRESETS.strict_debug.config);
    const prod = auditReproducibility(REPRO_PRESETS.production_frontier.config);
    const fragile = auditReproducibility(REPRO_PRESETS.fragile_ad_hoc.config);

    expect(strict.summary.overallVerdict).toBe('BIT_REPRODUCIBLE');
    expect(prod.summary.overallVerdict).toBe('STATISTICALLY_BOUNDED');
    expect(fragile.summary.overallVerdict).toBe('DRIFT_RISK');
    expect(strict.summary.reproScore).toBeGreaterThan(prod.summary.reproScore);
    expect(prod.summary.reproScore).toBeGreaterThan(fragile.summary.reproScore);
  });

  it('Lifecycle DAG actions preserve ancestry and update GPU-hour spend attribution', () => {
    const chain = getAncestryChain(DEFAULT_RUNS, 'wm-sft-manip-145k');
    expect(chain.map((r) => r.runId)).toEqual([
      'wm-pretrain-v1',
      'wm-midtrain-64k',
      'wm-bf16-vae-143k',
      'wm-sft-manip-145k',
    ]);

    const launched = launchChildRun(DEFAULT_RUNS, 'wm-bf16-vae-143k', 'bf16_vae_fp8_dit', true);
    expect(launched.length).toBe(DEFAULT_RUNS.length + 1);
    const newId = launched[launched.length - 1].runId;

    const faulted = injectRunFault(launched, newId, 'failed_sdc');
    expect(faulted.find((r) => r.runId === newId)?.status).toBe('failed_sdc');

    const resumed = resumeRunFromCheckpoint(faulted, newId);
    expect(resumed.find((r) => r.runId === newId)?.status).toBe('running');

    const killed = killRun(resumed, newId);
    expect(killed.find((r) => r.runId === newId)?.status).toBe('killed');

    const attr = computeGpuAttribution(DEFAULT_RUNS, 4.8);
    expect(attr.totals.totalGpuHours).toBeGreaterThan(0);
    expect(attr.totals.asyncSavingsPotentialGpuHours).toBeGreaterThan(0);
  });
});
