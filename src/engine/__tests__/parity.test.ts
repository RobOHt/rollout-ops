import { describe, expect, it } from 'vitest';
import golden from '../../../fixtures/parity_golden.json';
import { comparePolicies, FLEET_PRESETS, getPresetConfig } from '../fleetSim';
import { EVAL_SCENARIOS, evaluateScenario } from '../evalGate';
import {
  auditReproducibility,
  computeGpuAttribution,
  DEFAULT_RUNS,
  REPRO_PRESETS,
  type ReproPresetId,
} from '../reproAudit';

describe('Python <-> TypeScript Cross-Language Numerical Parity', () => {
  it('Fleet control plane simulator matches Python golden fixtures across all 4 presets', () => {
    for (const preset of FLEET_PRESETS) {
      const tsRes = comparePolicies(getPresetConfig(preset.id));
      const pyRes = (golden.fleet as Record<string, typeof tsRes>)[preset.id];
      expect(tsRes.sessionCount).toBe(pyRes.sessionCount);
      expect(tsRes.uniqueScenes).toBe(pyRes.uniqueScenes);
      for (let i = 0; i < tsRes.policies.length; i++) {
        const tp = tsRes.policies[i];
        const pp = pyRes.policies[i];
        expect(tp.policyId).toBe(pp.policyId);
        expect(tp.cacheHitRate).toBeCloseTo(pp.cacheHitRate, 4);
        expect(tp.ttffP99Ms).toBeCloseTo(pp.ttffP99Ms, 1);
        expect(tp.stepP50Ms).toBeCloseTo(pp.stepP50Ms, 1);
        expect(tp.stepP99Ms).toBeCloseTo(pp.stepP99Ms, 1);
        expect(tp.slaMissRate).toBeCloseTo(pp.slaMissRate, 4);
        expect(tp.kvEvictions).toBe(pp.kvEvictions);
        expect(tp.stalledSessions).toBe(pp.stalledSessions);
      }
    }
  });

  it('Distributional CI gate matches Python golden fixtures across all 4 scenarios', () => {
    for (const sc of EVAL_SCENARIOS) {
      const tsRes = evaluateScenario(sc.id);
      const pyRes = (golden.evalGate as Record<string, typeof tsRes>)[sc.id];
      expect(tsRes.verdict).toBe(pyRes.verdict);
      expect(tsRes.naiveMeanVerdict).toBe(pyRes.naiveMeanVerdict);
      expect(tsRes.naiveMeanMissedRegression).toBe(pyRes.naiveMeanMissedRegression);
      expect(tsRes.summary.candP95DriftM).toBeCloseTo(pyRes.summary.candP95DriftM, 4);
      expect(tsRes.stats.wasserstein1M).toBeCloseTo(pyRes.stats.wasserstein1M, 4);
      expect(tsRes.stats.ksStatistic).toBeCloseTo(pyRes.stats.ksStatistic, 4);
      expect(tsRes.stats.ksPValue).toBeCloseTo(pyRes.stats.ksPValue, 4);
      expect(tsRes.stats.mannWhitneyPValue).toBeCloseTo(pyRes.stats.mannWhitneyPValue, 4);
      expect(tsRes.stats.deltaP95Drift.ciLow).toBeCloseTo(pyRes.stats.deltaP95Drift.ciLow, 4);
      expect(tsRes.stats.deltaP95Drift.ciHigh).toBeCloseTo(pyRes.stats.deltaP95Drift.ciHigh, 4);
    }
  });

  it('Reproducibility audit & GPU attribution match Python golden fixtures identically', () => {
    for (const presetId of Object.keys(REPRO_PRESETS) as ReproPresetId[]) {
      const tsRes = auditReproducibility(REPRO_PRESETS[presetId].config);
      const pyRes = (golden.reproAudit as Record<string, typeof tsRes>)[presetId];
      expect(tsRes.summary).toEqual(pyRes.summary);
      expect(tsRes.stages).toEqual(pyRes.stages);
      expect(tsRes.slurmManifest).toBe(pyRes.slurmManifest);
    }

    const tsGpu = computeGpuAttribution(DEFAULT_RUNS, 4.8);
    expect(tsGpu).toEqual(golden.gpuAttribution);
  });
});
