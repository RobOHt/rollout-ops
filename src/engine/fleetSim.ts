/**
 * Discrete-event stateful world-model inference fleet control plane simulator.
 * Mirrors python/rollout_ops/fleet_sim.py numerically for cross-language parity.
 */

import { SeededRng } from './prng';

export type FleetPresetId =
  | 'rl_policy_sweep'
  | 'mixed_interactive_eval'
  | 'card_freeze_failover'
  | 'vram_kv_storm';

export type PolicyId = 'round_robin' | 'least_loaded' | 'prefix_sticky' | 'cache_aware';

export interface FleetConfig {
  presetId: FleetPresetId;
  seed: number;
  workerCount: number;
  kvBudgetGb: number;
  slaBudgetMs: number;
  prefixReuseRate: number;
  sessionCount: number;
  stepsPerSession: number;
  injectCardFreeze: boolean;
  freezeWorkerId: number;
  freezeAtMs: number;
}

export interface FleetPreset {
  id: FleetPresetId;
  name: string;
  tagline: string;
  description: string;
  config: FleetConfig;
}

export interface SessionSpec {
  sessionId: string;
  sceneId: string;
  priority: 'interactive' | 'batch_eval';
  arrivalMs: number;
  steps: number;
  scenePrefixGb: number;
  sessionKvGb: number;
  coldPrefillMs: number;
  warmPrefillMs: number;
  baseStepMs: number;
  stepIntervalMs: number;
}

export interface WorkerSnapshot {
  workerId: number;
  name: string;
  status: 'healthy' | 'frozen' | 'drained';
  peakKvGb: number;
  kvBudgetGb: number;
  residentScenes: string[];
  activeSessionsPeak: number;
  handledRequests: number;
  cacheHits: number;
  evictions: number;
  utilPct: number;
}

export interface TraceRecord {
  reqId: number;
  sessionId: string;
  sceneId: string;
  priority: 'interactive' | 'batch_eval';
  kind: 'context_init' | 'step';
  stepIdx: number;
  workerId: number;
  arrivalMs: number;
  queueMs: number;
  computeMs: number;
  totalMs: number;
  cacheHit: boolean;
  batchSize: number;
  slaMet: boolean;
  note: string;
}

export interface EcdfPoint {
  latencyMs: number;
  cdf: number;
}

export interface PolicyResult {
  policyId: PolicyId;
  label: string;
  summary: string;
  cacheHitRate: number;
  ttffP50Ms: number;
  ttffP95Ms: number;
  ttffP99Ms: number;
  stepP50Ms: number;
  stepP95Ms: number;
  stepP99Ms: number;
  slaMissRate: number;
  kvEvictions: number;
  stalledSessions: number;
  meanGpuUtilPct: number;
  throughputStepsPerSec: number;
  totalRequests: number;
  microBatchedSteps: number;
  ecdfPoints: EcdfPoint[];
  workers: WorkerSnapshot[];
  traceSample: TraceRecord[];
}

export interface FleetComparisonResult {
  config: FleetConfig;
  sessionCount: number;
  uniqueScenes: number;
  policies: PolicyResult[];
}

function r2(v: number): number {
  return Math.floor(v * 100.0 + 0.5) / 100.0;
}

function r4(v: number): number {
  return Math.floor(v * 10000.0 + 0.5) / 10000.0;
}

function quantile(sortedVals: number[], q: number): number {
  if (sortedVals.length === 0) return 0;
  if (sortedVals.length === 1) return sortedVals[0];
  const pos = q * (sortedVals.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sortedVals.length - 1, lo + 1);
  const frac = pos - lo;
  return sortedVals[lo] * (1.0 - frac) + sortedVals[hi] * frac;
}

function fnv1a(text: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

export const FLEET_PRESETS: FleetPreset[] = [
  {
    id: 'rl_policy_sweep',
    name: 'Closed-Loop RL Policy Sweep',
    tagline: '84% shared-scene prefix reuse across 56 concurrent policy rollouts',
    description:
      'Multiple robot policies branch from a small set of Isaac Lab and urban driving initial scenes. Cache-blind routing repeatedly re-encodes scene prefixes and invalidates per-rollout KV state.',
    config: {
      presetId: 'rl_policy_sweep',
      seed: 2026,
      workerCount: 8,
      kvBudgetGb: 64.0,
      slaBudgetMs: 80.0,
      prefixReuseRate: 0.84,
      sessionCount: 56,
      stepsPerSession: 12,
      injectCardFreeze: false,
      freezeWorkerId: 2,
      freezeAtMs: 900.0,
    },
  },
  {
    id: 'mixed_interactive_eval',
    name: 'Mixed Teleop + Nightly Eval',
    tagline: 'Strict 65 ms frame budget under head-of-line batch prefill pressure',
    description:
      'Latency-critical interactive WebRTC rollouts share a cluster with heavy multi-seed nightly evaluation jobs. Priority separation keeps step continuations ahead of cold batch prefills.',
    config: {
      presetId: 'mixed_interactive_eval',
      seed: 2027,
      workerCount: 8,
      kvBudgetGb: 64.0,
      slaBudgetMs: 65.0,
      prefixReuseRate: 0.72,
      sessionCount: 60,
      stepsPerSession: 12,
      injectCardFreeze: false,
      freezeWorkerId: 2,
      freezeAtMs: 900.0,
    },
  },
  {
    id: 'card_freeze_failover',
    name: 'GPU Card-Freeze & Graceful Drain',
    tagline: 'Worker W1 silently hangs at t=900 ms mid-rollout',
    description:
      'Simulates a silent CUDA card-freeze hang on Blackwell worker W1. Naive policies hit watchdog timeouts and stall sessions; the control plane drains W1 in 110 ms and fails over pinned sessions cleanly.',
    config: {
      presetId: 'card_freeze_failover',
      seed: 2028,
      workerCount: 8,
      kvBudgetGb: 64.0,
      slaBudgetMs: 80.0,
      prefixReuseRate: 0.78,
      sessionCount: 52,
      stepsPerSession: 12,
      injectCardFreeze: true,
      freezeWorkerId: 1,
      freezeAtMs: 900.0,
    },
  },
  {
    id: 'vram_kv_storm',
    name: 'VRAM KV-Cache Pressure Storm',
    tagline: '64 rollouts against tight 36 GB worker KV budgets',
    description:
      'Oversubscribed rollout concurrency collides with finite HBM KV-cache budgets. Without admission backpressure, prefix-sticky workers thrash resident caches and spike tail latency.',
    config: {
      presetId: 'vram_kv_storm',
      seed: 2029,
      workerCount: 6,
      kvBudgetGb: 36.0,
      slaBudgetMs: 80.0,
      prefixReuseRate: 0.82,
      sessionCount: 64,
      stepsPerSession: 12,
      injectCardFreeze: false,
      freezeWorkerId: 2,
      freezeAtMs: 900.0,
    },
  },
];

const POLICY_SPECS: Array<[PolicyId, string, string]> = [
  [
    'round_robin',
    'Round-Robin (Cache-Blind)',
    'Spreads context_init and autoregressive steps round-robin across workers, repeatedly missing resident scene and rollout KV caches.',
  ],
  [
    'least_loaded',
    'Least-Loaded (Queue-Only)',
    'Assigns new sessions to the shortest queue and pins steps, ignoring scene-prefix locality, priority lanes, and VRAM KV budgets.',
  ],
  [
    'prefix_sticky',
    'Prefix-Sticky (No Admission Guard)',
    'Hashes by sceneId for prefix locality, but lacks hot-worker load shedding and VRAM admission guards, causing eviction storms on hot scenes.',
  ],
  [
    'cache_aware',
    'Cache-Aware Control Plane',
    'Combines scene/session affinity, VRAM KV admission control, prefill/step priority separation, compatible-chunk micro-batching, and card-freeze drain.',
  ],
];

export function getPresetConfig(presetId: FleetPresetId): FleetConfig {
  const hit = FLEET_PRESETS.find((p) => p.id === presetId) ?? FLEET_PRESETS[0];
  return { ...hit.config };
}

export function generateWorkload(config: FleetConfig): SessionSpec[] {
  const rng = new SeededRng(Math.trunc(config.seed));
  const sessionCount = Math.trunc(config.sessionCount);
  const stepsPerSession = Math.trunc(config.stepsPerSession);
  const prefixReuse = config.prefixReuseRate;

  const uniqueScenes = Math.max(2, Math.floor(sessionCount * (1.0 - prefixReuse) + 1.5));
  const hotSceneCount = Math.max(1, Math.min(uniqueScenes, Math.floor(uniqueScenes * 0.35 + 0.5)));
  const sceneNames = Array.from({ length: uniqueScenes }, (_, i) => `scene-${String(i + 1).padStart(2, '0')}`);

  const sessions: SessionSpec[] = [];
  const batchProb = config.presetId === 'mixed_interactive_eval' ? 0.42 : 0.16;

  for (let idx = 0; idx < sessionCount; idx++) {
    const wave = Math.floor(idx / 6);
    const waveBase = wave * 420.0;
    const arrival = r2(waveBase + rng.uniform(0.0, 140.0));

    const useHot = rng.next() < 0.35 + 0.58 * prefixReuse;
    const sceneId = useHot
      ? sceneNames[rng.randInt(0, hotSceneCount)]
      : sceneNames[rng.randInt(0, uniqueScenes)];

    const isBatch = rng.next() < batchProb;
    const priority: 'interactive' | 'batch_eval' = isBatch ? 'batch_eval' : 'interactive';
    const jitter = rng.uniform(0.92, 1.08);

    sessions.push({
      sessionId: `rollout-${String(idx + 1).padStart(3, '0')}`,
      sceneId,
      priority,
      arrivalMs: arrival,
      steps: stepsPerSession,
      scenePrefixGb: 5.5,
      sessionKvGb: isBatch ? 6.2 : 4.2,
      coldPrefillMs: r2((isBatch ? 240.0 : 148.0) * jitter),
      warmPrefillMs: r2((isBatch ? 48.0 : 30.0) * jitter),
      baseStepMs: r2((isBatch ? 36.0 : 25.0) * jitter),
      stepIntervalMs: 85.0,
    });
  }

  sessions.sort((a, b) => (a.arrivalMs !== b.arrivalMs ? a.arrivalMs - b.arrivalMs : a.sessionId.localeCompare(b.sessionId)));
  return sessions;
}

class WorkerState {
  workerId: number;
  name: string;
  kvBudgetGb: number;
  status: 'healthy' | 'frozen' | 'drained' = 'healthy';
  freeAt = 0.0;
  busyMs = 0.0;
  residentScenes = new Map<string, number>();
  activeSessions = new Map<string, [number, number]>();
  peakKvGb = 0.0;
  activeSessionsPeak = 0;
  handledRequests = 0;
  cacheHits = 0;
  evictions = 0;

  constructor(workerId: number, kvBudgetGb: number) {
    this.workerId = workerId;
    this.name = `b200-w${workerId}`;
    this.kvBudgetGb = kvBudgetGb;
  }

  kvUsed(): number {
    let sessGb = 0;
    for (const v of this.activeSessions.values()) sessGb += v[0];
    return this.residentScenes.size * 5.5 + sessGb;
  }

  activeKvUsed(): number {
    let sessGb = 0;
    for (const v of this.activeSessions.values()) sessGb += v[0];
    return sessGb;
  }

  touchScene(sceneId: string, now: number): void {
    this.residentScenes.set(sceneId, now);
  }

  enforceBudget(keepScene: string, keepSession: string): number {
    let evicted = 0;
    while (this.kvUsed() > this.kvBudgetGb && this.residentScenes.size > 0) {
      const candidates: Array<[number, string]> = [];
      for (const [sc, ts] of this.residentScenes.entries()) {
        if (sc !== keepScene) candidates.push([ts, sc]);
      }
      if (candidates.length === 0) break;
      candidates.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1].localeCompare(b[1])));
      this.residentScenes.delete(candidates[0][1]);
      evicted += 1;
    }
    while (this.kvUsed() > this.kvBudgetGb && this.activeSessions.size > 0) {
      const candidatesS: Array<[number, string]> = [];
      for (const [sid, info] of this.activeSessions.entries()) {
        if (sid !== keepSession) candidatesS.push([info[1], sid]);
      }
      if (candidatesS.length === 0) break;
      candidatesS.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1].localeCompare(b[1])));
      this.activeSessions.delete(candidatesS[0][1]);
      evicted += 1;
    }
    this.evictions += evicted;
    return evicted;
  }
}

interface SimEvent {
  readyMs: number;
  seq: number;
  kind: 'context_init' | 'step';
  sessionId: string;
  stepIdx: number;
  migrated: boolean;
}

function simulatePolicy(
  policyId: PolicyId,
  label: string,
  summary: string,
  config: FleetConfig,
  sessions: SessionSpec[]
): PolicyResult {
  const workerCount = Math.trunc(config.workerCount);
  const kvBudgetGb = config.kvBudgetGb;
  const slaBudgetMs = config.slaBudgetMs;
  const injectFreeze = Boolean(config.injectCardFreeze);
  const freezeWorkerId = Math.trunc(config.freezeWorkerId) % workerCount;
  const freezeAtMs = config.freezeAtMs;
  const drainDetectedAt = freezeAtMs + 110.0;

  const workers = Array.from({ length: workerCount }, (_, i) => new WorkerState(i, kvBudgetGb));
  const sessionMap = new Map<string, SessionSpec>(sessions.map((s) => [s.sessionId, s]));
  const pinnedWorker = new Map<string, number>();

  const events: SimEvent[] = [];
  let seqCounter = 0;
  for (const s of sessions) {
    events.push({
      readyMs: s.arrivalMs,
      seq: seqCounter++,
      kind: 'context_init',
      sessionId: s.sessionId,
      stepIdx: -1,
      migrated: false,
    });
  }

  let rrCursor = 0;
  const ttffLatencies: number[] = [];
  const stepLatencies: number[] = [];
  let slaMisses = 0;
  let totalSteps = 0;
  let totalHits = 0;
  let totalReqs = 0;
  let stalledSessions = 0;
  let microBatchedSteps = 0;
  const traceSample: TraceRecord[] = [];
  let simEndMs = 1.0;

  const isFrozen = (wid: number, t: number): boolean =>
    injectFreeze && wid === freezeWorkerId && t >= freezeAtMs;

  const isDrained = (wid: number, t: number): boolean =>
    injectFreeze && policyId === 'cache_aware' && wid === freezeWorkerId && t >= drainDetectedAt;

  const chooseCacheAwareWorker = (
    sess: SessionSpec,
    now: number,
    excludeWid = -1
  ): [number, number] => {
    let healthy = workers.filter((w) => w.workerId !== excludeWid && !isDrained(w.workerId, now));
    if (healthy.length === 0) healthy = workers.filter((w) => w.workerId !== excludeWid);

    const primaryIdx = fnv1a(sess.sceneId) % healthy.length;
    const secondaryIdx = fnv1a(`${sess.sceneId}#2`) % healthy.length;

    let bestW = healthy[0];
    let bestScore = 1e18;
    let anyFits = false;

    for (let i = 0; i < healthy.length; i++) {
      const w = healthy[i];
      const hasScene = w.residentScenes.has(sess.sceneId);
      const neededGb = sess.sessionKvGb + (hasScene ? 0.0 : sess.scenePrefixGb);
      const projectedTotal = w.kvUsed() + neededGb;
      const minRequired = w.activeKvUsed() + sess.sessionKvGb + sess.scenePrefixGb;
      const fits = minRequired <= w.kvBudgetGb - 1.0;
      if (fits) anyFits = true;

      const queueWait = Math.max(0.0, w.freeAt - now);
      const prefillEst = hasScene ? sess.warmPrefillMs : sess.coldPrefillMs;
      let affinityBonus = 0.0;
      if (hasScene) affinityBonus -= 36.0;
      else if (i === primaryIdx) affinityBonus -= 14.0;
      else if (i === secondaryIdx) affinityBonus -= 6.0;

      const targetConcurrency = Math.max(2.0, (sessions.length / Math.max(1.0, healthy.length)) * 0.45);
      const concLoad = w.activeSessions.size;
      let loadPenalty = concLoad * 26.0;
      if (concLoad > targetConcurrency) {
        loadPenalty += (concLoad - targetConcurrency) * 65.0;
      }

      const kvRatio = projectedTotal / Math.max(1.0, w.kvBudgetGb);
      let pressurePenalty = 0.0;
      if (kvRatio > 0.72) pressurePenalty += (kvRatio - 0.72) * 340.0;
      if (!fits) pressurePenalty += 2500.0;

      const score =
        queueWait * 1.8 +
        prefillEst * 0.55 +
        affinityBonus +
        loadPenalty +
        pressurePenalty +
        w.workerId * 0.001;
      if (score < bestScore) {
        bestScore = score;
        bestW = w;
      }
    }

    if (anyFits) return [bestW.workerId, 0.0];
    return [bestW.workerId, 75.0];
  };

  const eventPrio = (ev: SimEvent): number => {
    if (policyId !== 'cache_aware') return 0;
    const sess = sessionMap.get(ev.sessionId)!;
    if (ev.kind === 'step' && sess.priority === 'interactive') return 0;
    if (ev.kind === 'step') return 1;
    if (sess.priority === 'interactive') return 2;
    return 3;
  };

  while (events.length > 0) {
    events.sort((a, b) => {
      if (a.readyMs !== b.readyMs) return a.readyMs - b.readyMs;
      const pa = eventPrio(a);
      const pb = eventPrio(b);
      if (pa !== pb) return pa - pb;
      return a.seq - b.seq;
    });

    let evIdx = 0;
    if (policyId === 'cache_aware') {
      const earliestT = events[0].readyMs;
      const scanCap = Math.min(events.length, 32);
      for (let i = 0; i < scanCap; i++) {
        const cand = events[i];
        if (cand.readyMs > earliestT + 35.0) break;
        const candSess = sessionMap.get(cand.sessionId)!;
        if (cand.kind === 'step' && candSess.priority === 'interactive') {
          evIdx = i;
          break;
        }
      }
    }

    const ev = events.splice(evIdx, 1)[0];
    const sess = sessionMap.get(ev.sessionId)!;
    let now = ev.readyMs;

    if (injectFreeze && now >= freezeAtMs) {
      workers[freezeWorkerId].status =
        policyId === 'cache_aware' && now >= drainDetectedAt ? 'drained' : 'frozen';
    }

    let note = '';
    let wid = 0;

    if (ev.kind === 'context_init') {
      if (policyId === 'round_robin') {
        wid = rrCursor % workerCount;
        rrCursor += 1;
      } else if (policyId === 'least_loaded') {
        let best = workers[0];
        let bestWait = Math.max(0.0, best.freeAt - now);
        for (const w of workers) {
          const wait = Math.max(0.0, w.freeAt - now);
          if (wait < bestWait || (wait === bestWait && w.workerId < best.workerId)) {
            best = w;
            bestWait = wait;
          }
        }
        wid = best.workerId;
      } else if (policyId === 'prefix_sticky') {
        wid = fnv1a(sess.sceneId) % workerCount;
      } else {
        const [chosen, backoff] = chooseCacheAwareWorker(sess, now);
        if (backoff > 0.0 && now < 9000.0) {
          ev.readyMs = r2(now + backoff);
          events.push(ev);
          continue;
        }
        wid = chosen;
      }
      pinnedWorker.set(sess.sessionId, wid);
    } else {
      if (policyId === 'round_robin') {
        wid = rrCursor % workerCount;
        rrCursor += 1;
      } else {
        wid = pinnedWorker.get(sess.sessionId) ?? 0;
      }
    }

    if (isFrozen(wid, now)) {
      if (policyId === 'cache_aware') {
        const detectWait = Math.max(0.0, drainDetectedAt - now);
        const [newWid] = chooseCacheAwareWorker(sess, now + detectWait, freezeWorkerId);
        pinnedWorker.set(sess.sessionId, newWid);
        wid = newWid;
        now = r2(now + detectWait);
        note = `Failover from drained b200-w${freezeWorkerId} -> b200-w${newWid}`;
        ev.migrated = true;
      } else {
        stalledSessions += 1;
        totalReqs += 1;
        const stallTotal = 480.0;
        if (ev.kind === 'context_init') {
          ttffLatencies.push(stallTotal);
        } else {
          stepLatencies.push(stallTotal);
          totalSteps += 1;
          slaMisses += 1;
        }
        if (traceSample.length < 60) {
          traceSample.push({
            reqId: totalReqs,
            sessionId: sess.sessionId,
            sceneId: sess.sceneId,
            priority: sess.priority,
            kind: ev.kind,
            stepIdx: ev.stepIdx,
            workerId: wid,
            arrivalMs: r2(ev.readyMs),
            queueMs: 480.0,
            computeMs: 0.0,
            totalMs: 480.0,
            cacheHit: false,
            batchSize: 1,
            slaMet: false,
            note: `Stalled on frozen b200-w${wid} (NCCL/CUDA hang)`,
          });
        }
        continue;
      }
    }

    const w = workers[wid];
    const startMs = Math.max(now, w.freeAt);
    const queueMs = startMs - now;
    let batchSize = 1;
    let cacheHit = false;
    let computeMs = 0.0;

    if (ev.kind === 'context_init') {
      cacheHit = w.residentScenes.has(sess.sceneId);
      computeMs = cacheHit ? sess.warmPrefillMs : sess.coldPrefillMs;
      w.touchScene(sess.sceneId, startMs);
      w.activeSessions.set(sess.sessionId, [sess.sessionKvGb, startMs]);
      const evicted = w.enforceBudget(sess.sceneId, sess.sessionId);
      if (evicted > 0 && !note) note = `Evicted ${evicted} cache block(s) under VRAM pressure`;
      else if (cacheHit && !note) note = 'Warm scene-prefix KV hit';
      else if (!note) note = 'Cold scene-prefix encode + prefill';
    } else {
      const hasSessionKv = w.activeSessions.has(sess.sessionId);
      const hasScene = w.residentScenes.has(sess.sceneId);
      if (hasSessionKv && !ev.migrated) {
        cacheHit = true;
        computeMs = sess.baseStepMs;
        w.activeSessions.set(sess.sessionId, [sess.sessionKvGb, startMs]);
        w.touchScene(sess.sceneId, startMs);
      } else {
        cacheHit = false;
        const replayCost = hasScene ? sess.warmPrefillMs : sess.coldPrefillMs;
        computeMs = sess.baseStepMs + replayCost;
        w.touchScene(sess.sceneId, startMs);
        w.activeSessions.set(sess.sessionId, [sess.sessionKvGb, startMs]);
        w.enforceBudget(sess.sceneId, sess.sessionId);
        if (!note) {
          note =
            policyId !== 'round_robin'
              ? 'Session KV evicted -> replay penalty'
              : 'Cache-blind hop -> full KV replay';
        }
      }

      if (policyId === 'cache_aware' && sess.priority === 'interactive' && cacheHit) {
        let compat = 0;
        for (const other of events) {
          if (compat >= 3) break;
          if (
            other.kind === 'step' &&
            other.readyMs <= startMs + 14.0 &&
            (pinnedWorker.get(other.sessionId) ?? -1) === wid &&
            sessionMap.get(other.sessionId)!.priority === 'interactive'
          ) {
            compat += 1;
          }
        }
        if (compat > 0) {
          batchSize = 1 + compat;
          computeMs = computeMs / (1.0 + 0.14 * (batchSize - 1));
          microBatchedSteps += 1;
          if (!note) note = `Micro-batched x${batchSize} interactive chunk`;
        }
      } else if (cacheHit && !note) {
        note = 'Pinned rollout KV hit';
      }
    }

    const jitterHash = ((fnv1a(`${sess.sessionId}:${ev.stepIdx}:${policyId}`) % 1000) / 1000.0) - 0.5;
    computeMs = Math.max(8.0, computeMs * (1.0 + 0.06 * jitterHash));

    const finishMs = startMs + computeMs;
    const totalMs = finishMs - now;

    w.freeAt = finishMs;
    w.busyMs += computeMs;
    w.handledRequests += 1;
    if (cacheHit) {
      w.cacheHits += 1;
      totalHits += 1;
    }
    const curKv = w.kvUsed();
    if (curKv > w.peakKvGb) w.peakKvGb = curKv;
    if (w.activeSessions.size > w.activeSessionsPeak) w.activeSessionsPeak = w.activeSessions.size;

    totalReqs += 1;
    if (finishMs > simEndMs) simEndMs = finishMs;

    let slaMet = true;
    if (ev.kind === 'context_init') {
      ttffLatencies.push(totalMs);
      events.push({
        readyMs: r2(finishMs + 18.0),
        seq: seqCounter++,
        kind: 'step',
        sessionId: sess.sessionId,
        stepIdx: 0,
        migrated: false,
      });
    } else {
      stepLatencies.push(totalMs);
      totalSteps += 1;
      slaMet = totalMs <= slaBudgetMs;
      if (!slaMet) slaMisses += 1;
      const nextIdx = ev.stepIdx + 1;
      if (nextIdx < sess.steps) {
        events.push({
          readyMs: r2(finishMs + sess.stepIntervalMs),
          seq: seqCounter++,
          kind: 'step',
          sessionId: sess.sessionId,
          stepIdx: nextIdx,
          migrated: false,
        });
      } else {
        w.activeSessions.delete(sess.sessionId);
      }
    }

    if (traceSample.length < 60) {
      traceSample.push({
        reqId: totalReqs,
        sessionId: sess.sessionId,
        sceneId: sess.sceneId,
        priority: sess.priority,
        kind: ev.kind,
        stepIdx: ev.stepIdx,
        workerId: wid,
        arrivalMs: r2(now),
        queueMs: r2(queueMs),
        computeMs: r2(computeMs),
        totalMs: r2(totalMs),
        cacheHit,
        batchSize,
        slaMet,
        note,
      });
    }
  }

  const ttffSorted = [...ttffLatencies].sort((a, b) => a - b);
  const stepSorted = [...stepLatencies].sort((a, b) => a - b);

  const ecdfPoints: EcdfPoint[] = [];
  if (stepSorted.length > 0) {
    for (let i = 0; i < 30; i++) {
      const q = i / 29.0;
      ecdfPoints.push({ latencyMs: r2(quantile(stepSorted, q)), cdf: r4(q) });
    }
  }

  let utilSum = 0.0;
  let totalEvictions = 0;
  const workerSnapshots: WorkerSnapshot[] = workers.map((w) => {
    const utilPct = Math.min(100.0, (w.busyMs / Math.max(1.0, simEndMs)) * 100.0);
    utilSum += utilPct;
    totalEvictions += w.evictions;
    return {
      workerId: w.workerId,
      name: w.name,
      status: w.status,
      peakKvGb: r2(Math.min(w.kvBudgetGb * 1.15, w.peakKvGb)),
      kvBudgetGb: r2(w.kvBudgetGb),
      residentScenes: Array.from(w.residentScenes.keys()).sort(),
      activeSessionsPeak: w.activeSessionsPeak,
      handledRequests: w.handledRequests,
      cacheHits: w.cacheHits,
      evictions: w.evictions,
      utilPct: r2(utilPct),
    };
  });

  return {
    policyId,
    label,
    summary,
    cacheHitRate: r4(totalHits / Math.max(1, totalReqs)),
    ttffP50Ms: r2(quantile(ttffSorted, 0.5)),
    ttffP95Ms: r2(quantile(ttffSorted, 0.95)),
    ttffP99Ms: r2(quantile(ttffSorted, 0.99)),
    stepP50Ms: r2(quantile(stepSorted, 0.5)),
    stepP95Ms: r2(quantile(stepSorted, 0.95)),
    stepP99Ms: r2(quantile(stepSorted, 0.99)),
    slaMissRate: r4(slaMisses / Math.max(1, totalSteps)),
    kvEvictions: totalEvictions,
    stalledSessions,
    meanGpuUtilPct: r2(utilSum / Math.max(1, workerCount)),
    throughputStepsPerSec: r2(totalSteps / Math.max(0.001, simEndMs / 1000.0)),
    totalRequests: totalReqs,
    microBatchedSteps,
    ecdfPoints,
    workers: workerSnapshots,
    traceSample,
  };
}

export function comparePolicies(config: FleetConfig): FleetComparisonResult {
  const sessions = generateWorkload(config);
  const policies = POLICY_SPECS.map(([pid, label, summary]) =>
    simulatePolicy(pid, label, summary, config, sessions)
  );
  const uniqueScenes = new Set(sessions.map((s) => s.sceneId)).size;
  return {
    config: { ...config },
    sessionCount: sessions.length,
    uniqueScenes,
    policies,
  };
}
