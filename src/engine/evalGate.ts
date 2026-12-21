/**
 * Distributional model checkpoint CI evaluation gate and synchronized rollout trajectory generator.
 * Mirrors python/rollout_ops/eval_gate.py numerically for cross-language parity.
 */

import { SeededRng } from './prng';

export type EvalScenarioId =
  | 'fp8_vae_outlier'
  | 'bf16_vae_fix'
  | 'cp_seam_regression'
  | 'hw_trace_divergence';

export type GateVerdict = 'PROMOTE' | 'WARN' | 'BLOCK';

export type FailureTag = 'none' | 'fp8_vae_outlier' | 'cp_chunk_seam' | 'hw_corner_drift';

export interface GateThresholds {
  maxDeltaP95DriftM: number;
  warnDeltaP95DriftM: number;
  maxWassersteinM: number;
  warnWassersteinM: number;
  minDeltaSuccessPct: number;
  maxDeltaContactRatePct: number;
  warnDeltaContactRatePct: number;
}

export interface BootstrapCI {
  pointEstimate: number;
  ciLow: number;
  ciHigh: number;
}

export interface EvalScenarioMeta {
  id: EvalScenarioId;
  candidateId: string;
  baselineId: string;
  title: string;
  shortTitle: string;
  commitSha: string;
  configSummary: string;
  description: string;
  expectedVerdict: GateVerdict;
  bisectCommand: string;
}

export interface SeedEvalRecord {
  seedId: string;
  seedIndex: number;
  suite: string;
  baseFinalDriftM: number;
  candFinalDriftM: number;
  driftDeltaM: number;
  baseSuccess: boolean;
  candSuccess: boolean;
  candContactViolations: number;
  vaeOutlierPeak: number;
  failureTag: FailureTag;
  worstStep: number;
}

export interface HorizonPoint {
  step: number;
  baseP50: number;
  baseP95: number;
  candP10: number;
  candP50: number;
  candP95: number;
}

export interface SuiteBreakdownItem {
  suite: string;
  baseP95DriftM: number;
  candP95DriftM: number;
  baseSuccessPct: number;
  candSuccessPct: number;
  candContactCount: number;
}

export interface EvalGateResult {
  scenarioId: EvalScenarioId;
  candidateId: string;
  baselineId: string;
  title: string;
  commitSha: string;
  configSummary: string;
  description: string;
  verdict: GateVerdict;
  naiveMeanVerdict: 'PASS' | 'FAIL';
  naiveMeanMissedRegression: boolean;
  reasons: string[];
  bisectCommand: string;
  summary: {
    baseMeanDriftM: number;
    candMeanDriftM: number;
    baseP50DriftM: number;
    candP50DriftM: number;
    baseP90DriftM: number;
    candP90DriftM: number;
    baseP95DriftM: number;
    candP95DriftM: number;
    basePolicySuccessPct: number;
    candPolicySuccessPct: number;
    baseContactViolationPct: number;
    candContactViolationPct: number;
    baseStepLatencyMs: number;
    candStepLatencyMs: number;
    vaeOutlierRatePct: number;
  };
  stats: {
    deltaMeanDrift: BootstrapCI;
    deltaP95Drift: BootstrapCI;
    deltaSuccessPct: BootstrapCI;
    wasserstein1M: number;
    ksStatistic: number;
    ksPValue: number;
    mannWhitneyPValue: number;
  };
  suiteBreakdown: SuiteBreakdownItem[];
  horizonCurve: HorizonPoint[];
  seeds: SeedEvalRecord[];
}

export interface PosePoint {
  x: number;
  y: number;
  heading: number;
}

export interface RolloutFrame {
  step: number;
  hwRef: PosePoint;
  baseline: PosePoint & { driftM: number };
  candidate: PosePoint & {
    driftM: number;
    contactViolation: boolean;
    vaeOutlierScore: number;
    chunkSeamJump: boolean;
  };
}

export interface SeedTrajectory {
  seedId: string;
  seedIndex: number;
  suite: string;
  failureTag: FailureTag;
  goal: { x: number; y: number };
  obstacles: Array<{ x: number; y: number; w: number; h: number; label: string }>;
  frames: RolloutFrame[];
}

export const SUITES = [
  'Pick-and-Place Manipulation',
  'Bipedal Locomotion',
  'Urban Intersections',
  'Multi-Contact Assembly',
] as const;

export const DEFAULT_THRESHOLDS: GateThresholds = {
  maxDeltaP95DriftM: 0.08,
  warnDeltaP95DriftM: 0.045,
  maxWassersteinM: 0.045,
  warnWassersteinM: 0.028,
  minDeltaSuccessPct: -4.0,
  maxDeltaContactRatePct: 6.0,
  warnDeltaContactRatePct: 3.0,
};

export const EVAL_SCENARIOS: EvalScenarioMeta[] = [
  {
    id: 'fp8_vae_outlier',
    candidateId: 'ckpt-142k',
    baselineId: 'ckpt-140k',
    title: 'FP8 Video Tokenizer Activation Outlier',
    shortTitle: 'ckpt-142k (FP8 VAE)',
    commitSha: '9f2a4c1',
    configSummary: 'Blackwell B200 FP8 delayed scaling applied globally (DiT + Video VAE/Tokenizer)',
    description:
      'Quantizes both the DiT backbone and video VAE/tokenizer to FP8. Mean policy success and mean drift stay close enough to pass a naive mean gate, while 9 tail seeds hit activation-outlier saturation after step 34 and explode P95 rollout drift.',
    expectedVerdict: 'BLOCK',
    bisectCommand:
      'rollout-ops eval-gate --scenario fp8_vae_outlier --compare ckpt-140k..ckpt-142k --override vae.dtype=bf16 --seeds 3,7,14,19,25,31,37,42,46',
  },
  {
    id: 'bf16_vae_fix',
    candidateId: 'ckpt-143k',
    baselineId: 'ckpt-140k',
    title: 'BF16 Tokenizer Override + FP8 DiT',
    shortTitle: 'ckpt-143k (BF16 VAE Fix)',
    commitSha: '3e8d7b0',
    configSummary: 'BF16 video tokenizer & VAE layers + FP8 DiT backbone + FlashAttention-4',
    description:
      'Pins the video tokenizer and VAE decoder to BF16 while retaining FP8 on DiT blocks. Eliminates activation-outlier tail drift, improves policy success slightly, and cuts per-step rollout latency by 21%.',
    expectedVerdict: 'PROMOTE',
    bisectCommand: 'rollout-ops eval-gate --scenario bf16_vae_fix --promote ckpt-143k',
  },
  {
    id: 'cp_seam_regression',
    candidateId: 'ckpt-144k',
    baselineId: 'ckpt-140k',
    title: 'Megatron-Core CP Chunk-Seam Regression',
    shortTitle: 'ckpt-144k (CP Seam Bug)',
    commitSha: 'c17b905',
    configSummary: 'Context-Parallel (CP=4) temporal chunk overlap off-by-one at t=16,32,48',
    description:
      'Introduces subtle temporal boundary discontinuities at 16-frame context-parallel chunk seams on high-contact manipulation and assembly rollouts, causing physics contact penetration violations on 10 of 48 seeds.',
    expectedVerdict: 'BLOCK',
    bisectCommand:
      "git bisect run rollout-ops eval-gate --scenario cp_seam_regression --suite 'Multi-Contact Assembly' --check-seam-steps 16,32,48",
  },
  {
    id: 'hw_trace_divergence',
    candidateId: 'ckpt-145k',
    baselineId: 'ckpt-140k',
    title: 'High-Gain Policy Distillation',
    shortTitle: 'ckpt-145k (HW Drift Warn)',
    commitSha: '6a51e2f',
    configSummary: '4-step distilled rollout sampler + aggressive closed-loop reward shaping',
    description:
      'Boosts overall policy task success by +6.2 pp and cuts latency, but shifts 4 high-velocity cornering and bipedal seeds slightly off real-hardware telemetry traces—triggering a human visual review warning rather than a silent merge.',
    expectedVerdict: 'WARN',
    bisectCommand:
      'rollout-ops eval-gate --scenario hw_trace_divergence --inspect-seeds 11,22,34,45 --compare-hw-trace',
  },
];

function r2(v: number): number {
  return Math.floor(v * 100.0 + 0.5) / 100.0;
}

function r4(v: number): number {
  return Math.floor(v * 10000.0 + 0.5) / 10000.0;
}

function mean(vals: number[]): number {
  let sum = 0;
  for (const v of vals) sum += v;
  return sum / Math.max(1, vals.length);
}

function quantile(vals: number[], q: number): number {
  const s = [...vals].sort((a, b) => a - b);
  if (s.length === 0) return 0;
  if (s.length === 1) return s[0];
  const pos = q * (s.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(s.length - 1, lo + 1);
  const frac = pos - lo;
  return s[lo] * (1.0 - frac) + s[hi] * frac;
}

function erfcAS(x: number): number {
  const z = Math.abs(x);
  const t = 1.0 / (1.0 + 0.5 * z);
  const poly =
    -1.26551223 +
    t *
      (1.00002368 +
        t *
          (0.37409196 +
            t *
              (0.09678418 +
                t *
                  (-0.18628806 +
                    t *
                      (0.27886807 +
                        t *
                          (-1.13520398 +
                            t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))));
  const ans = t * Math.exp(-z * z + poly);
  return x >= 0.0 ? ans : 2.0 - ans;
}

export function wasserstein1d(a: number[], b: number[]): number {
  const sa = [...a].sort((x, y) => x - y);
  const sb = [...b].sort((x, y) => x - y);
  const n = Math.min(sa.length, sb.length);
  if (n === 0) return 0;
  let total = 0;
  for (let i = 0; i < n; i++) total += Math.abs(sa[i] - sb[i]);
  return total / n;
}

export function ksTwoSample(a: number[], b: number[]): [number, number] {
  const sa = [...a].sort((x, y) => x - y);
  const sb = [...b].sort((x, y) => x - y);
  const na = sa.length;
  const nb = sb.length;
  if (na === 0 || nb === 0) return [0, 1];
  let i = 0;
  let j = 0;
  let d = 0;
  while (i < na && j < nb) {
    if (sa[i] < sb[j]) {
      const val = sa[i];
      while (i < na && sa[i] === val) i++;
    } else if (sb[j] < sa[i]) {
      const val = sb[j];
      while (j < nb && sb[j] === val) j++;
    } else {
      const val = sa[i];
      while (i < na && sa[i] === val) i++;
      while (j < nb && sb[j] === val) j++;
    }
    const diff = Math.abs(i / na - j / nb);
    if (diff > d) d = diff;
  }
  const nEff = (na * nb) / (na + nb);
  const sqrtN = Math.sqrt(nEff);
  const lam = (sqrtN + 0.12 + 0.11 / sqrtN) * d;
  if (lam <= 1e-8) return [d, 1.0];
  let total = 0;
  for (let k = 1; k <= 100; k++) {
    const term = Math.exp(-2.0 * k * k * lam * lam);
    total += k % 2 === 1 ? term : -term;
    if (term < 1e-12) break;
  }
  return [d, Math.max(0.0, Math.min(1.0, 2.0 * total))];
}

export function mannWhitneyU(a: number[], b: number[]): [number, number] {
  const na = a.length;
  const nb = b.length;
  if (na === 0 || nb === 0) return [0, 1];
  const combined: Array<[number, number]> = [
    ...a.map((v): [number, number] => [v, 0]),
    ...b.map((v): [number, number] => [v, 1]),
  ];
  combined.sort((x, y) => x[0] - y[0]);

  let rankSumA = 0;
  let tieCorr = 0;
  let idx = 0;
  const nTot = na + nb;
  while (idx < nTot) {
    let end = idx + 1;
    while (end < nTot && combined[end][0] === combined[idx][0]) end++;
    const count = end - idx;
    const avgRank = (idx + 1 + end) / 2.0;
    for (let k = idx; k < end; k++) {
      if (combined[k][1] === 0) rankSumA += avgRank;
    }
    if (count > 1) tieCorr += count * count * count - count;
    idx = end;
  }

  const uA = rankSumA - (na * (na + 1)) / 2.0;
  const uB = na * nb - uA;
  const u = Math.min(uA, uB);
  const mu = (na * nb) / 2.0;
  const denom = nTot * (nTot - 1);
  const sigmaSq = (na * nb / 12.0) * (nTot + 1.0 - (denom > 0 ? tieCorr / denom : 0.0));
  if (sigmaSq <= 1e-12) return [u, 1.0];
  const z = Math.max(0.0, (Math.abs(uA - mu) - 0.5) / Math.sqrt(sigmaSq));
  const p = Math.min(1.0, Math.max(0.0, erfcAS(z / Math.sqrt(2.0))));
  return [u, p];
}

export function bootstrapDeltaCi(
  baseVals: number[],
  candVals: number[],
  statFn: (arr: number[]) => number,
  resamples = 1000,
  seed = 9001
): BootstrapCI {
  const n = baseVals.length;
  const point = statFn(candVals) - statFn(baseVals);
  const rng = new SeededRng(seed);
  const deltas: number[] = [];
  for (let r = 0; r < resamples; r++) {
    const bSample: number[] = [];
    const cSample: number[] = [];
    for (let k = 0; k < n; k++) {
      const idx = rng.randInt(0, n);
      bSample.push(baseVals[idx]);
      cSample.push(candVals[idx]);
    }
    deltas.push(statFn(cSample) - statFn(bSample));
  }
  deltas.sort((x, y) => x - y);
  return {
    pointEstimate: r4(point),
    ciLow: r4(quantile(deltas, 0.025)),
    ciHigh: r4(quantile(deltas, 0.975)),
  };
}

export function evaluateScenario(
  scenarioId: EvalScenarioId = 'fp8_vae_outlier',
  thresholds?: Partial<GateThresholds>
): EvalGateResult {
  const meta = EVAL_SCENARIOS.find((s) => s.id === scenarioId) ?? EVAL_SCENARIOS[0];
  const th: GateThresholds = { ...DEFAULT_THRESHOLDS, ...(thresholds ?? {}) };

  let idSum = 0;
  for (let k = 0; k < meta.id.length; k++) idSum += meta.id.charCodeAt(k);
  const rng = new SeededRng(4200 + idSum);

  const numSeeds = 48;
  const horizonSteps: number[] = [];
  for (let s = 0; s <= 60; s += 2) horizonSteps.push(s);

  const fp8TailIndices = new Set([3, 7, 14, 19, 25, 31, 37, 42, 46]);
  const cpSeamIndices = new Set([1, 5, 9, 13, 21, 27, 36, 39, 41, 44]);
  const hwWarnIndices = new Set([8, 11, 22, 34, 45]);

  const baseFinalDrifts: number[] = [];
  const candFinalDrifts: number[] = [];
  const baseSuccesses: number[] = [];
  const candSuccesses: number[] = [];
  const baseContacts: number[] = [];
  const candContacts: number[] = [];
  const baseLatencies: number[] = [];
  const candLatencies: number[] = [];
  const candVaePeaks: number[] = [];

  const baseHorizonMatrix: number[][] = horizonSteps.map(() => []);
  const candHorizonMatrix: number[][] = horizonSteps.map(() => []);
  const seedRecords: SeedEvalRecord[] = [];
  const suiteScales = [0.165, 0.195, 0.21, 0.178];

  for (let i = 0; i < numSeeds; i++) {
    const suiteIdx = Math.floor(i / 12);
    const suite = SUITES[suiteIdx];
    const baseDrift = Math.max(0.065, suiteScales[suiteIdx] + rng.normal(0.0, 0.028));
    const baseSucc = baseDrift < 0.228 && rng.next() < 0.94 ? 1.0 : 0.0;
    const baseContact = baseDrift > 0.235 && rng.next() < 0.55 ? 1 : 0;
    const baseLat = 42.0 + rng.normal(0.0, 2.2);

    let candDrift = Math.max(0.055, baseDrift + rng.normal(-0.004, 0.011));
    let candSucc = baseSucc;
    let candContact = baseContact;
    let candLat = baseLat;
    let vaePeak = 1.15 + Math.abs(rng.normal(0.0, 0.22));
    let failureTag: FailureTag = 'none';
    let worstStep = 56;

    if (meta.id === 'fp8_vae_outlier') {
      candLat = 34.0 + rng.normal(0.0, 1.9);
      if (fp8TailIndices.has(i)) {
        const extra = 0.155 + Math.abs(rng.normal(0.035, 0.025));
        candDrift = baseDrift + extra;
        vaePeak = 6.8 + Math.abs(rng.normal(1.6, 0.6));
        candContact = 1;
        candSucc = i === 7 ? 0.0 : baseSucc;
        failureTag = 'fp8_vae_outlier';
        worstStep = 48 + (i % 11);
      } else {
        candDrift = Math.max(0.055, baseDrift - 0.008 + rng.normal(0.0, 0.007));
        if (baseSucc === 0.0 && (i === 2 || i === 16)) candSucc = 1.0;
      }
    } else if (meta.id === 'bf16_vae_fix') {
      candLat = 33.2 + rng.normal(0.0, 1.8);
      candDrift = Math.max(0.055, baseDrift - 0.005 + rng.normal(0.0, 0.009));
      vaePeak = 1.12 + Math.abs(rng.normal(0.0, 0.18));
      if (baseSucc === 0.0 && (i === 4 || i === 28)) candSucc = 1.0;
      if (baseContact === 1 && i % 3 === 0) candContact = 0;
    } else if (meta.id === 'cp_seam_regression') {
      candLat = 39.5 + rng.normal(0.0, 2.0);
      if (cpSeamIndices.has(i)) {
        candDrift = baseDrift + 0.125 + Math.abs(rng.normal(0.028, 0.02));
        candContact = 1;
        candSucc = 0.0;
        failureTag = 'cp_chunk_seam';
        worstStep = i % 2 === 0 ? 32 : 48;
      } else {
        candDrift = Math.max(0.058, baseDrift - 0.002 + rng.normal(0.0, 0.008));
      }
    } else if (meta.id === 'hw_trace_divergence') {
      candLat = 36.8 + rng.normal(0.0, 1.9);
      if (hwWarnIndices.has(i)) {
        candDrift = baseDrift + 0.068 + Math.abs(rng.normal(0.01, 0.007));
        candContact = i === 22 || i === 45 ? 1 : baseContact;
        failureTag = 'hw_corner_drift';
        worstStep = 44 + (i % 10);
      } else {
        candDrift = Math.max(0.055, baseDrift - 0.009 + rng.normal(0.0, 0.008));
        if (baseSucc === 0.0 && (i === 4 || i === 15 || i === 29)) candSucc = 1.0;
      }
    }

    for (let hIdx = 0; hIdx < horizonSteps.length; hIdx++) {
      const step = horizonSteps[hIdx];
      const frac = step / 60.0;
      const bAtT = baseDrift * (0.12 + 0.88 * Math.pow(frac, 1.35));
      let cAtT = 0;
      if (failureTag === 'fp8_vae_outlier') {
        const spike = step < 34 ? 0.0 : Math.pow((step - 34) / 26.0, 1.45) * (candDrift - baseDrift);
        cAtT = bAtT + spike;
      } else if (failureTag === 'cp_chunk_seam') {
        let seamBump = 0.0;
        for (const sMark of [16, 32, 48]) {
          if (step >= sMark) seamBump += (candDrift - baseDrift) * 0.34;
        }
        cAtT = bAtT + seamBump;
      } else if (failureTag === 'hw_corner_drift') {
        const corner = step < 28 ? 0.0 : Math.pow((step - 28) / 32.0, 1.2) * (candDrift - baseDrift);
        cAtT = bAtT + corner;
      } else {
        cAtT = candDrift * (0.12 + 0.88 * Math.pow(frac, 1.35));
      }
      baseHorizonMatrix[hIdx].push(bAtT);
      candHorizonMatrix[hIdx].push(cAtT);
    }

    baseFinalDrifts.push(baseDrift);
    candFinalDrifts.push(candDrift);
    baseSuccesses.push(baseSucc * 100.0);
    candSuccesses.push(candSucc * 100.0);
    baseContacts.push(baseContact);
    candContacts.push(candContact);
    baseLatencies.push(baseLat);
    candLatencies.push(candLat);
    candVaePeaks.push(vaePeak);

    seedRecords.push({
      seedId: `seed-${String(i).padStart(2, '0')}`,
      seedIndex: i,
      suite,
      baseFinalDriftM: r4(baseDrift),
      candFinalDriftM: r4(candDrift),
      driftDeltaM: r4(candDrift - baseDrift),
      baseSuccess: baseSucc > 0.5,
      candSuccess: candSucc > 0.5,
      candContactViolations: candContact,
      vaeOutlierPeak: r2(vaePeak),
      failureTag,
      worstStep,
    });
  }

  const w1 = wasserstein1d(baseFinalDrifts, candFinalDrifts);
  const [ksD, ksP] = ksTwoSample(baseFinalDrifts, candFinalDrifts);
  const [, mwP] = mannWhitneyU(baseFinalDrifts, candFinalDrifts);

  const deltaMean = bootstrapDeltaCi(baseFinalDrifts, candFinalDrifts, mean, 1000, 9001);
  const deltaP95 = bootstrapDeltaCi(baseFinalDrifts, candFinalDrifts, (arr) => quantile(arr, 0.95), 1000, 9002);
  const deltaSucc = bootstrapDeltaCi(baseSuccesses, candSuccesses, mean, 1000, 9003);

  const baseContactRate = (baseContacts.reduce((a, b) => a + b, 0) / numSeeds) * 100.0;
  const candContactRate = (candContacts.reduce((a, b) => a + b, 0) / numSeeds) * 100.0;
  const deltaContactRate = candContactRate - baseContactRate;

  const blockReasons: string[] = [];
  const warnReasons: string[] = [];

  const fmtSigned = (v: number, digits: number): string => `${v >= 0 ? '+' : ''}${v.toFixed(digits)}`;

  if (deltaP95.pointEstimate > th.maxDeltaP95DriftM || deltaP95.ciLow > 0.04) {
    blockReasons.push(
      `P95 rollout drift regressed by ${fmtSigned(deltaP95.pointEstimate, 3)}m (95% CI [${fmtSigned(deltaP95.ciLow, 3)}, ${fmtSigned(deltaP95.ciHigh, 3)}]m > +${th.maxDeltaP95DriftM.toFixed(3)}m budget)`
    );
  } else if (deltaP95.pointEstimate > th.warnDeltaP95DriftM) {
    warnReasons.push(
      `P95 rollout drift shifted by ${fmtSigned(deltaP95.pointEstimate, 3)}m (exceeds +${th.warnDeltaP95DriftM.toFixed(3)}m review band)`
    );
  }

  if (w1 > th.maxWassersteinM) {
    blockReasons.push(
      `Wasserstein-1 drift distance ${w1.toFixed(4)}m exceeds ${th.maxWassersteinM.toFixed(3)}m distribution budget`
    );
  } else if (w1 > th.warnWassersteinM) {
    warnReasons.push(
      `Wasserstein-1 drift distance ${w1.toFixed(4)}m exceeds ${th.warnWassersteinM.toFixed(3)}m watch band`
    );
  }

  if (deltaSucc.pointEstimate < th.minDeltaSuccessPct) {
    blockReasons.push(
      `Policy success rate dropped ${fmtSigned(deltaSucc.pointEstimate, 1)} pp (below ${fmtSigned(th.minDeltaSuccessPct, 1)} pp floor)`
    );
  }

  if (deltaContactRate > th.maxDeltaContactRatePct) {
    blockReasons.push(
      `Contact violation rate rose +${deltaContactRate.toFixed(1)} pp (above +${th.maxDeltaContactRatePct.toFixed(1)} pp ceiling)`
    );
  } else if (deltaContactRate > th.warnDeltaContactRatePct) {
    warnReasons.push(
      `Contact violation rate rose +${deltaContactRate.toFixed(1)} pp (above +${th.warnDeltaContactRatePct.toFixed(1)} pp review band)`
    );
  }

  let verdict: GateVerdict;
  let reasons: string[];
  if (blockReasons.length > 0) {
    verdict = 'BLOCK';
    reasons = [...blockReasons, ...warnReasons];
  } else if (warnReasons.length > 0) {
    verdict = 'WARN';
    reasons = warnReasons;
  } else {
    verdict = 'PROMOTE';
    reasons = [
      `Distributional parity confirmed (P95 delta ${fmtSigned(deltaP95.pointEstimate, 3)}m, W1=${w1.toFixed(4)}m, KS p=${ksP.toFixed(3)}); safe to promote.`,
    ];
  }

  const naivePass =
    deltaMean.pointEstimate <= 0.05 && deltaSucc.pointEstimate >= th.minDeltaSuccessPct;
  const naiveMeanVerdict: 'PASS' | 'FAIL' = naivePass ? 'PASS' : 'FAIL';
  const naiveMeanMissedRegression = naiveMeanVerdict === 'PASS' && verdict === 'BLOCK';

  const suiteBreakdown: SuiteBreakdownItem[] = SUITES.map((suite, sIdx) => {
    const lo = sIdx * 12;
    const hi = lo + 12;
    return {
      suite,
      baseP95DriftM: r4(quantile(baseFinalDrifts.slice(lo, hi), 0.95)),
      candP95DriftM: r4(quantile(candFinalDrifts.slice(lo, hi), 0.95)),
      baseSuccessPct: r2(mean(baseSuccesses.slice(lo, hi))),
      candSuccessPct: r2(mean(candSuccesses.slice(lo, hi))),
      candContactCount: candContacts.slice(lo, hi).reduce((a, b) => a + b, 0),
    };
  });

  const horizonCurve: HorizonPoint[] = horizonSteps.map((step, hIdx) => {
    const bCol = baseHorizonMatrix[hIdx];
    const cCol = candHorizonMatrix[hIdx];
    return {
      step,
      baseP50: r4(quantile(bCol, 0.5)),
      baseP95: r4(quantile(bCol, 0.95)),
      candP10: r4(quantile(cCol, 0.1)),
      candP50: r4(quantile(cCol, 0.5)),
      candP95: r4(quantile(cCol, 0.95)),
    };
  });

  seedRecords.sort((a, b) =>
    b.driftDeltaM !== a.driftDeltaM ? b.driftDeltaM - a.driftDeltaM : a.seedIndex - b.seedIndex
  );

  return {
    scenarioId: meta.id,
    candidateId: meta.candidateId,
    baselineId: meta.baselineId,
    title: meta.title,
    commitSha: meta.commitSha,
    configSummary: meta.configSummary,
    description: meta.description,
    verdict,
    naiveMeanVerdict,
    naiveMeanMissedRegression,
    reasons,
    bisectCommand: meta.bisectCommand,
    summary: {
      baseMeanDriftM: r4(mean(baseFinalDrifts)),
      candMeanDriftM: r4(mean(candFinalDrifts)),
      baseP50DriftM: r4(quantile(baseFinalDrifts, 0.5)),
      candP50DriftM: r4(quantile(candFinalDrifts, 0.5)),
      baseP90DriftM: r4(quantile(baseFinalDrifts, 0.9)),
      candP90DriftM: r4(quantile(candFinalDrifts, 0.9)),
      baseP95DriftM: r4(quantile(baseFinalDrifts, 0.95)),
      candP95DriftM: r4(quantile(candFinalDrifts, 0.95)),
      basePolicySuccessPct: r2(mean(baseSuccesses)),
      candPolicySuccessPct: r2(mean(candSuccesses)),
      baseContactViolationPct: r2(baseContactRate),
      candContactViolationPct: r2(candContactRate),
      baseStepLatencyMs: r2(mean(baseLatencies)),
      candStepLatencyMs: r2(mean(candLatencies)),
      vaeOutlierRatePct: r2((candVaePeaks.filter((v) => v > 4.5).length / numSeeds) * 100.0),
    },
    stats: {
      deltaMeanDrift: deltaMean,
      deltaP95Drift: deltaP95,
      deltaSuccessPct: deltaSucc,
      wasserstein1M: r4(w1),
      ksStatistic: r4(ksD),
      ksPValue: r4(ksP),
      mannWhitneyPValue: r4(mwP),
    },
    suiteBreakdown,
    horizonCurve,
    seeds: seedRecords,
  };
}

/**
 * Generates synchronized 61-frame (t=0..60) 2D-projected world-model rollout trajectories
 * for real-hardware ground truth, baseline checkpoint, and candidate checkpoint.
 */
export function generateSeedTrajectory(result: EvalGateResult, seedIndex: number): SeedTrajectory {
  const seedRec = result.seeds.find((s) => s.seedIndex === seedIndex) ?? result.seeds[0];
  const rng = new SeededRng(7700 + seedRec.seedIndex * 31);

  const curveSign = seedRec.seedIndex % 2 === 0 ? 1 : -1;
  const amp = 0.24 + rng.uniform(0.0, 0.16);
  const startX = -0.78;
  const startY = curveSign * -0.25;
  const goal = { x: 0.78, y: curveSign * 0.22 };

  const obstacles = [
    { x: -0.18, y: curveSign * 0.14, w: 0.28, h: 0.2, label: 'Contact Fixture A' },
    { x: 0.26, y: curveSign * -0.22, w: 0.26, h: 0.2, label: 'Boundary Zone B' },
  ];

  const frames: RolloutFrame[] = [];
  const scaleVis = 1.05;

  for (let step = 0; step <= 60; step++) {
    const frac = step / 60.0;
    const hwX = startX + (goal.x - startX) * frac;
    const hwY =
      startY + (goal.y - startY) * frac + curveSign * amp * Math.sin(Math.PI * frac);
    const hwNextX = startX + (goal.x - startX) * Math.min(1, frac + 0.02);
    const hwNextY =
      startY +
      (goal.y - startY) * Math.min(1, frac + 0.02) +
      curveSign * amp * Math.sin(Math.PI * Math.min(1, frac + 0.02));
    const heading = Math.atan2(hwNextY - hwY, hwNextX - hwX);

    const bDrift = seedRec.baseFinalDriftM * (0.12 + 0.88 * Math.pow(frac, 1.35));
    const bOffset = bDrift * scaleVis * 0.55;
    const bX = hwX - Math.sin(heading) * bOffset * curveSign;
    const bY = hwY + Math.cos(heading) * bOffset * curveSign;

    let cDrift = 0;
    let vaeScore = 1.05 + 0.25 * Math.sin(step * 0.35 + seedRec.seedIndex);
    let seamJump = false;

    if (seedRec.failureTag === 'fp8_vae_outlier') {
      const extra =
        step < 34
          ? 0.0
          : Math.pow((step - 34) / 26.0, 1.45) *
            (seedRec.candFinalDriftM - seedRec.baseFinalDriftM);
      cDrift = bDrift + extra;
      if (step >= 34) {
        vaeScore = 1.8 + ((step - 34) / 26.0) * (seedRec.vaeOutlierPeak - 1.8);
      }
    } else if (seedRec.failureTag === 'cp_chunk_seam') {
      let bump = 0;
      for (const sm of [16, 32, 48]) {
        if (step >= sm) bump += (seedRec.candFinalDriftM - seedRec.baseFinalDriftM) * 0.34;
        if (step === sm || step === sm + 1) seamJump = true;
      }
      cDrift = bDrift + bump;
    } else if (seedRec.failureTag === 'hw_corner_drift') {
      const corner =
        step < 28
          ? 0.0
          : Math.pow((step - 28) / 32.0, 1.2) *
            (seedRec.candFinalDriftM - seedRec.baseFinalDriftM);
      cDrift = bDrift + corner;
    } else {
      cDrift = seedRec.candFinalDriftM * (0.12 + 0.88 * Math.pow(frac, 1.35));
    }

    const cOffset = cDrift * scaleVis * 0.85;
    const seamOsc = seamJump ? 0.055 * curveSign : 0.0;
    const cX = hwX + Math.sin(heading) * (cOffset * curveSign + seamOsc);
    const cY = hwY - Math.cos(heading) * (cOffset * curveSign + seamOsc);

    const contactViolation =
      seedRec.candContactViolations > 0 &&
      ((seedRec.failureTag === 'fp8_vae_outlier' && step >= 42) ||
        (seedRec.failureTag === 'cp_chunk_seam' && (step >= 32 && step <= 37 || step >= 48 && step <= 53)) ||
        (seedRec.failureTag === 'hw_corner_drift' && step >= 44) ||
        (seedRec.failureTag === 'none' && step >= 54));

    frames.push({
      step,
      hwRef: { x: hwX, y: hwY, heading },
      baseline: { x: bX, y: bY, heading, driftM: r4(bDrift) },
      candidate: {
        x: cX,
        y: cY,
        heading: heading + (seamJump ? 0.25 : 0),
        driftM: r4(cDrift),
        contactViolation,
        vaeOutlierScore: r2(vaeScore),
        chunkSeamJump: seamJump,
      },
    });
  }

  return {
    seedId: seedRec.seedId,
    seedIndex: seedRec.seedIndex,
    suite: seedRec.suite,
    failureTag: seedRec.failureTag,
    goal,
    obstacles,
    frames,
  };
}

export function formatMarkdownReport(result: EvalGateResult): string {
  const s = result.summary;
  const st = result.stats;
  const fmtS = (v: number, d: number): string => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
  const lines = [
    `## Rollout Ops CI Checkpoint Gate: \`${result.candidateId}\` vs \`${result.baselineId}\``,
    '',
    `- **Verdict:** \`${result.verdict}\` (Naive mean gate: \`${result.naiveMeanVerdict}\`)`,
    `- **Scenario:** ${result.title} (\`${result.commitSha}\`)`,
    `- **Config:** ${result.configSummary}`,
    '',
    '| Metric | Baseline | Candidate | Delta / Stat |',
    '|---|---:|---:|---:|',
    `| Mean Horizon Drift (m) | ${s.baseMeanDriftM.toFixed(4)} | ${s.candMeanDriftM.toFixed(4)} | ${fmtS(st.deltaMeanDrift.pointEstimate, 4)} (95% CI [${fmtS(st.deltaMeanDrift.ciLow, 4)}, ${fmtS(st.deltaMeanDrift.ciHigh, 4)}]) |`,
    `| P95 Horizon Drift (m) | ${s.baseP95DriftM.toFixed(4)} | ${s.candP95DriftM.toFixed(4)} | ${fmtS(st.deltaP95Drift.pointEstimate, 4)} (95% CI [${fmtS(st.deltaP95Drift.ciLow, 4)}, ${fmtS(st.deltaP95Drift.ciHigh, 4)}]) |`,
    `| Policy Success Rate (%) | ${s.basePolicySuccessPct.toFixed(2)}% | ${s.candPolicySuccessPct.toFixed(2)}% | ${fmtS(st.deltaSuccessPct.pointEstimate, 2)} pp |`,
    `| Contact Violation Rate (%) | ${s.baseContactViolationPct.toFixed(2)}% | ${s.candContactViolationPct.toFixed(2)}% | ${fmtS(s.candContactViolationPct - s.baseContactViolationPct, 2)} pp |`,
    `| Mean Step Latency (ms) | ${s.baseStepLatencyMs.toFixed(2)} | ${s.candStepLatencyMs.toFixed(2)} | ${fmtS(s.candStepLatencyMs - s.baseStepLatencyMs, 2)} ms |`,
    `| Distributional Tests | — | — | W1=${st.wasserstein1M.toFixed(4)}m, KS D=${st.ksStatistic.toFixed(4)} (p=${st.ksPValue.toFixed(4)}), MW p=${st.mannWhitneyPValue.toFixed(4)} |`,
    '',
    '### Gate Reasons',
    ...result.reasons.map((r) => `- ${r}`),
    '',
    '### Worst Tail Seeds',
    ...result.seeds
      .slice(0, 5)
      .map(
        (seed) =>
          `- \`${seed.seedId}\` (${seed.suite}): ${seed.baseFinalDriftM.toFixed(3)}m -> ${seed.candFinalDriftM.toFixed(3)}m (delta ${fmtS(seed.driftDeltaM, 3)}m, tag \`${seed.failureTag}\`)`
      ),
    '',
    '### Reproduce / Bisect',
    '```bash',
    result.bisectCommand,
    '```',
  ];
  return lines.join('\n');
}
