"""Discrete-event stateful world-model inference fleet control plane simulator.

Matches src/engine/fleetSim.ts numerically for cross-language parity.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Any, Dict, List, Tuple

from .prng import SeededRng


def _r2(v: float) -> float:
    return math.floor(v * 100.0 + 0.5) / 100.0


def _r4(v: float) -> float:
    return math.floor(v * 10000.0 + 0.5) / 10000.0


def _quantile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _fnv1a(text: str) -> int:
    h = 2166136261
    for ch in text:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


FLEET_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "rl_policy_sweep",
        "name": "Closed-Loop RL Policy Sweep",
        "tagline": "84% shared-scene prefix reuse across 56 concurrent policy rollouts",
        "description": (
            "Multiple robot policies branch from a small set of Isaac Lab and urban driving "
            "initial scenes. Cache-blind routing repeatedly re-encodes scene prefixes and "
            "invalidates per-rollout KV state."
        ),
        "config": {
            "presetId": "rl_policy_sweep",
            "seed": 2026,
            "workerCount": 8,
            "kvBudgetGb": 64.0,
            "slaBudgetMs": 80.0,
            "prefixReuseRate": 0.84,
            "sessionCount": 56,
            "stepsPerSession": 12,
            "injectCardFreeze": False,
            "freezeWorkerId": 2,
            "freezeAtMs": 900.0,
        },
    },
    {
        "id": "mixed_interactive_eval",
        "name": "Mixed Teleop + Nightly Eval",
        "tagline": "Strict 65 ms frame budget under head-of-line batch prefill pressure",
        "description": (
            "Latency-critical interactive WebRTC rollouts share a cluster with heavy multi-seed "
            "nightly evaluation jobs. Priority separation keeps step continuations ahead of "
            "cold batch prefills."
        ),
        "config": {
            "presetId": "mixed_interactive_eval",
            "seed": 2027,
            "workerCount": 8,
            "kvBudgetGb": 64.0,
            "slaBudgetMs": 65.0,
            "prefixReuseRate": 0.72,
            "sessionCount": 60,
            "stepsPerSession": 12,
            "injectCardFreeze": False,
            "freezeWorkerId": 2,
            "freezeAtMs": 900.0,
        },
    },
    {
        "id": "card_freeze_failover",
        "name": "GPU Card-Freeze & Graceful Drain",
        "tagline": "Worker W1 silently hangs at t=900 ms mid-rollout",
        "description": (
            "Simulates a silent CUDA card-freeze hang on Blackwell worker W1. Naive policies "
            "hit watchdog timeouts and stall sessions; the control plane drains W1 in 110 ms "
            "and fails over pinned sessions cleanly."
        ),
        "config": {
            "presetId": "card_freeze_failover",
            "seed": 2028,
            "workerCount": 8,
            "kvBudgetGb": 64.0,
            "slaBudgetMs": 80.0,
            "prefixReuseRate": 0.78,
            "sessionCount": 52,
            "stepsPerSession": 12,
            "injectCardFreeze": True,
            "freezeWorkerId": 1,
            "freezeAtMs": 900.0,
        },
    },
    {
        "id": "vram_kv_storm",
        "name": "VRAM KV-Cache Pressure Storm",
        "tagline": "64 rollouts against tight 36 GB worker KV budgets",
        "description": (
            "Oversubscribed rollout concurrency collides with finite HBM KV-cache budgets. "
            "Without admission backpressure, prefix-sticky workers thrash resident caches and "
            "spike tail latency."
        ),
        "config": {
            "presetId": "vram_kv_storm",
            "seed": 2029,
            "workerCount": 6,
            "kvBudgetGb": 36.0,
            "slaBudgetMs": 80.0,
            "prefixReuseRate": 0.82,
            "sessionCount": 64,
            "stepsPerSession": 12,
            "injectCardFreeze": False,
            "freezeWorkerId": 2,
            "freezeAtMs": 900.0,
        },
    },
]

POLICY_SPECS: List[Tuple[str, str, str]] = [
    (
        "round_robin",
        "Round-Robin (Cache-Blind)",
        "Spreads context_init and autoregressive steps round-robin across workers, repeatedly missing resident scene and rollout KV caches.",
    ),
    (
        "least_loaded",
        "Least-Loaded (Queue-Only)",
        "Assigns new sessions to the shortest queue and pins steps, ignoring scene-prefix locality, priority lanes, and VRAM KV budgets.",
    ),
    (
        "prefix_sticky",
        "Prefix-Sticky (No Admission Guard)",
        "Hashes by sceneId for prefix locality, but lacks hot-worker load shedding and VRAM admission guards, causing eviction storms on hot scenes.",
    ),
    (
        "cache_aware",
        "Cache-Aware Control Plane",
        "Combines scene/session affinity, VRAM KV admission control, prefill/step priority separation, compatible-chunk micro-batching, and card-freeze drain.",
    ),
]


def get_preset_config(preset_id: str) -> Dict[str, Any]:
    for p in FLEET_PRESETS:
        if p["id"] == preset_id:
            return dict(p["config"])
    return dict(FLEET_PRESETS[0]["config"])


@dataclass
class SessionSpec:
    session_id: str
    scene_id: str
    priority: str
    arrival_ms: float
    steps: int
    scene_prefix_gb: float
    session_kv_gb: float
    cold_prefill_ms: float
    warm_prefill_ms: float
    base_step_ms: float
    step_interval_ms: float


def generate_workload(config: Dict[str, Any]) -> List[SessionSpec]:
    rng = SeededRng(int(config["seed"]))
    session_count = int(config["sessionCount"])
    steps_per_session = int(config["stepsPerSession"])
    prefix_reuse = float(config["prefixReuseRate"])
    preset_id = str(config["presetId"])

    unique_scenes = max(2, int(math.floor(session_count * (1.0 - prefix_reuse) + 1.5)))
    hot_scene_count = max(1, min(unique_scenes, int(math.floor(unique_scenes * 0.35 + 0.5))))
    scene_names = [f"scene-{i + 1:02d}" for i in range(unique_scenes)]

    sessions: List[SessionSpec] = []
    batch_prob = 0.42 if preset_id == "mixed_interactive_eval" else 0.16

    for idx in range(session_count):
        wave = idx // 6
        wave_base = wave * 420.0
        arrival = _r2(wave_base + rng.uniform(0.0, 140.0))

        use_hot = rng.next() < (0.35 + 0.58 * prefix_reuse)
        if use_hot:
            scene_id = scene_names[rng.rand_int(0, hot_scene_count)]
        else:
            scene_id = scene_names[rng.rand_int(0, unique_scenes)]

        is_batch = rng.next() < batch_prob
        priority = "batch_eval" if is_batch else "interactive"
        jitter = rng.uniform(0.92, 1.08)

        sessions.append(
            SessionSpec(
                session_id=f"rollout-{idx + 1:03d}",
                scene_id=scene_id,
                priority=priority,
                arrival_ms=arrival,
                steps=steps_per_session,
                scene_prefix_gb=5.5,
                session_kv_gb=6.2 if is_batch else 4.2,
                cold_prefill_ms=_r2((240.0 if is_batch else 148.0) * jitter),
                warm_prefill_ms=_r2((48.0 if is_batch else 30.0) * jitter),
                base_step_ms=_r2((36.0 if is_batch else 25.0) * jitter),
                step_interval_ms=85.0,
            )
        )

    sessions.sort(key=lambda s: (s.arrival_ms, s.session_id))
    return sessions


class _WorkerState:
    def __init__(self, worker_id: int, kv_budget_gb: float) -> None:
        self.worker_id = worker_id
        self.name = f"b200-w{worker_id}"
        self.kv_budget_gb = kv_budget_gb
        self.status = "healthy"
        self.free_at = 0.0
        self.busy_ms = 0.0
        self.resident_scenes: Dict[str, float] = {}
        self.active_sessions: Dict[str, Tuple[float, float]] = {}  # sid -> (kv_gb, last_used)
        self.peak_kv_gb = 0.0
        self.active_sessions_peak = 0
        self.handled_requests = 0
        self.cache_hits = 0
        self.evictions = 0

    def kv_used(self) -> float:
        scene_gb = len(self.resident_scenes) * 5.5
        sess_gb = sum(v[0] for v in self.active_sessions.values())
        return scene_gb + sess_gb

    def active_kv_used(self) -> float:
        return sum(v[0] for v in self.active_sessions.values())

    def touch_scene(self, scene_id: str, now: float) -> None:
        self.resident_scenes[scene_id] = now

    def enforce_budget(self, keep_scene: str, keep_session: str) -> int:
        evicted = 0
        # Evict oldest non-protected scene prefixes first
        while self.kv_used() > self.kv_budget_gb and len(self.resident_scenes) > 0:
            candidates = [(ts, sc) for sc, ts in self.resident_scenes.items() if sc != keep_scene]
            if not candidates:
                break
            candidates.sort()
            del self.resident_scenes[candidates[0][1]]
            evicted += 1
        # If still over budget, evict oldest active session KV state (thrashing!)
        while self.kv_used() > self.kv_budget_gb and len(self.active_sessions) > 0:
            candidates_s = [
                (info[1], sid) for sid, info in self.active_sessions.items() if sid != keep_session
            ]
            if not candidates_s:
                break
            candidates_s.sort()
            del self.active_sessions[candidates_s[0][1]]
            evicted += 1
        self.evictions += evicted
        return evicted


def _simulate_policy(
    policy_id: str,
    label: str,
    summary: str,
    config: Dict[str, Any],
    sessions: List[SessionSpec],
) -> Dict[str, Any]:
    worker_count = int(config["workerCount"])
    kv_budget_gb = float(config["kvBudgetGb"])
    sla_budget_ms = float(config["slaBudgetMs"])
    inject_freeze = bool(config["injectCardFreeze"])
    freeze_worker_id = int(config["freezeWorkerId"]) % worker_count
    freeze_at_ms = float(config["freezeAtMs"])
    drain_detected_at = freeze_at_ms + 110.0

    workers = [_WorkerState(i, kv_budget_gb) for i in range(worker_count)]
    session_map = {s.session_id: s for s in sessions}
    pinned_worker: Dict[str, int] = {}

    # Pending events: list of dicts; sorted on pop for exact determinism across Py/TS
    # fields: ready_ms, seq, kind, session_id, step_idx, migrated
    events: List[Dict[str, Any]] = []
    seq_counter = 0
    for s in sessions:
        events.append(
            {
                "ready_ms": s.arrival_ms,
                "seq": seq_counter,
                "kind": "context_init",
                "session_id": s.session_id,
                "step_idx": -1,
                "migrated": False,
            }
        )
        seq_counter += 1

    rr_cursor = 0
    ttff_latencies: List[float] = []
    step_latencies: List[float] = []
    sla_misses = 0
    total_steps = 0
    total_hits = 0
    total_reqs = 0
    stalled_sessions = 0
    micro_batched_steps = 0
    trace_sample: List[Dict[str, Any]] = []
    sim_end_ms = 1.0

    def _is_frozen(wid: int, t: float) -> bool:
        return inject_freeze and wid == freeze_worker_id and t >= freeze_at_ms

    def _is_drained(wid: int, t: float) -> bool:
        return inject_freeze and policy_id == "cache_aware" and wid == freeze_worker_id and t >= drain_detected_at

    def _choose_cache_aware_worker(sess: SessionSpec, now: float, exclude_wid: int = -1) -> Tuple[int, float]:
        # Candidate healthy workers
        healthy = [
            w for w in workers
            if w.worker_id != exclude_wid and not _is_drained(w.worker_id, now)
        ]
        if not healthy:
            healthy = [w for w in workers if w.worker_id != exclude_wid]

        primary_idx = _fnv1a(sess.scene_id) % len(healthy)
        secondary_idx = (_fnv1a(sess.scene_id + "#2")) % len(healthy)

        best_w = healthy[0]
        best_score = 1e18
        any_fits = False

        for i, w in enumerate(healthy):
            has_scene = sess.scene_id in w.resident_scenes
            needed_gb = sess.session_kv_gb + (0.0 if has_scene else sess.scene_prefix_gb)
            # Keep total KV (active + warm scene prefixes) inside budget without eviction thrashing
            projected_total = w.kv_used() + needed_gb
            # Allow clean LRU eviction of cold idle scenes ONLY if active sessions + this scene still fit comfortably
            min_required = w.active_kv_used() + sess.session_kv_gb + sess.scene_prefix_gb
            fits = min_required <= w.kv_budget_gb - 1.0
            if fits:
                any_fits = True

            queue_wait = max(0.0, w.free_at - now)
            prefill_est = sess.warm_prefill_ms if has_scene else sess.cold_prefill_ms
            affinity_bonus = 0.0
            if has_scene:
                affinity_bonus -= 36.0
            elif i == primary_idx:
                affinity_bonus -= 14.0
            elif i == secondary_idx:
                affinity_bonus -= 6.0

            # Active-session load spreading: replicate hot scenes to cool workers before step queues breach SLA
            target_concurrency = max(2.0, (len(sessions) / max(1.0, len(healthy))) * 0.45)
            conc_load = len(w.active_sessions)
            load_penalty = conc_load * 26.0
            if conc_load > target_concurrency:
                load_penalty += (conc_load - target_concurrency) * 65.0

            kv_ratio = projected_total / max(1.0, w.kv_budget_gb)
            # Shed hot workers smoothly before VRAM saturates or evicts warm scenes
            pressure_penalty = 0.0
            if kv_ratio > 0.72:
                pressure_penalty += (kv_ratio - 0.72) * 340.0
            if not fits:
                pressure_penalty += 2500.0

            score = (
                queue_wait * 1.8
                + prefill_est * 0.55
                + affinity_bonus
                + load_penalty
                + pressure_penalty
                + w.worker_id * 0.001
            )
            if score < best_score:
                best_score = score
                best_w = w

        if any_fits:
            return best_w.worker_id, 0.0

        # Admission backpressure: wait until active KV releases instead of evicting in-flight rollouts
        return best_w.worker_id, 75.0

    def _event_sort_key(ev: Dict[str, Any]) -> Tuple[float, int, int]:
        # Priority lane separation in cache_aware: interactive steps outrank batch context_init
        if policy_id == "cache_aware":
            sess = session_map[ev["session_id"]]
            if ev["kind"] == "step" and sess.priority == "interactive":
                prio = 0
            elif ev["kind"] == "step":
                prio = 1
            elif sess.priority == "interactive":
                prio = 2
            else:
                prio = 3
        else:
            prio = 0
        return (ev["ready_ms"], prio, ev["seq"])

    while events:
        events.sort(key=_event_sort_key)
        ev_idx = 0
        if policy_id == "cache_aware":
            earliest_t = events[0]["ready_ms"]
            # Check if an interactive step is ready within 35 ms of earliest event to prevent HoL blocking
            for idx_cand in range(min(len(events), 32)):
                cand = events[idx_cand]
                if cand["ready_ms"] > earliest_t + 35.0:
                    break
                cand_sess = session_map[cand["session_id"]]
                if cand["kind"] == "step" and cand_sess.priority == "interactive":
                    ev_idx = idx_cand
                    break

        ev = events.pop(ev_idx)
        sess = session_map[ev["session_id"]]
        now = ev["ready_ms"]

        if inject_freeze and now >= freeze_at_ms:
            workers[freeze_worker_id].status = "drained" if policy_id == "cache_aware" and now >= drain_detected_at else "frozen"

        # 1) Determine worker assignment
        note = ""
        if ev["kind"] == "context_init":
            if policy_id == "round_robin":
                wid = rr_cursor % worker_count
                rr_cursor += 1
            elif policy_id == "least_loaded":
                best = min(workers, key=lambda w: (max(0.0, w.free_at - now), w.worker_id))
                wid = best.worker_id
            elif policy_id == "prefix_sticky":
                wid = _fnv1a(sess.scene_id) % worker_count
            else:
                wid, backoff = _choose_cache_aware_worker(sess, now)
                if backoff > 0.0 and now < 9000.0:
                    # Clean admission deferral: re-enqueue without thrashing KV caches
                    ev["ready_ms"] = _r2(now + backoff)
                    events.append(ev)
                    continue
            pinned_worker[sess.session_id] = wid
        else:
            if policy_id == "round_robin":
                wid = rr_cursor % worker_count
                rr_cursor += 1
            else:
                wid = pinned_worker.get(sess.session_id, 0)

        # 2) Card-freeze handling
        if _is_frozen(wid, now):
            if policy_id == "cache_aware":
                # Fast circuit breaker drains W2 and migrates session cleanly
                detect_wait = max(0.0, drain_detected_at - now)
                new_wid, _ = _choose_cache_aware_worker(sess, now + detect_wait, exclude_wid=freeze_worker_id)
                pinned_worker[sess.session_id] = new_wid
                wid = new_wid
                now = _r2(now + detect_wait)
                note = f"Failover from drained b200-w{freeze_worker_id} -> b200-w{new_wid}"
                ev["migrated"] = True
            else:
                # Naive policy hits watchdog stall and loses session
                stalled_sessions += 1
                total_reqs += 1
                stall_total = 480.0
                if ev["kind"] == "context_init":
                    ttff_latencies.append(stall_total)
                else:
                    step_latencies.append(stall_total)
                    total_steps += 1
                    sla_misses += 1
                if len(trace_sample) < 60:
                    trace_sample.append(
                        {
                            "reqId": total_reqs,
                            "sessionId": sess.session_id,
                            "sceneId": sess.scene_id,
                            "priority": sess.priority,
                            "kind": ev["kind"],
                            "stepIdx": ev["step_idx"],
                            "workerId": wid,
                            "arrivalMs": _r2(ev["ready_ms"]),
                            "queueMs": 480.0,
                            "computeMs": 0.0,
                            "totalMs": 480.0,
                            "cacheHit": False,
                            "batchSize": 1,
                            "slaMet": False,
                            "note": f"Stalled on frozen b200-w{wid} (NCCL/CUDA hang)",
                        }
                    )
                continue

        w = workers[wid]
        start_ms = max(now, w.free_at)
        queue_ms = start_ms - now

        # 3) Compute cache hit, compute latency, micro-batching, and VRAM accounting
        batch_size = 1
        cache_hit = False

        if ev["kind"] == "context_init":
            cache_hit = sess.scene_id in w.resident_scenes
            compute_ms = sess.warm_prefill_ms if cache_hit else sess.cold_prefill_ms
            w.touch_scene(sess.scene_id, start_ms)
            w.active_sessions[sess.session_id] = (sess.session_kv_gb, start_ms)
            evicted = w.enforce_budget(sess.scene_id, sess.session_id)
            if evicted > 0 and not note:
                note = f"Evicted {evicted} cache block(s) under VRAM pressure"
            elif cache_hit and not note:
                note = "Warm scene-prefix KV hit"
            elif not note:
                note = "Cold scene-prefix encode + prefill"
        else:
            has_session_kv = sess.session_id in w.active_sessions
            has_scene = sess.scene_id in w.resident_scenes
            if has_session_kv and not ev["migrated"]:
                cache_hit = True
                compute_ms = sess.base_step_ms
                w.active_sessions[sess.session_id] = (sess.session_kv_gb, start_ms)
                w.touch_scene(sess.scene_id, start_ms)
            else:
                # Missed session KV cache (round-robin hop, prior eviction, or failover migration)
                cache_hit = False
                replay_cost = sess.warm_prefill_ms if has_scene else sess.cold_prefill_ms
                compute_ms = sess.base_step_ms + replay_cost
                w.touch_scene(sess.scene_id, start_ms)
                w.active_sessions[sess.session_id] = (sess.session_kv_gb, start_ms)
                w.enforce_budget(sess.scene_id, sess.session_id)
                if not note:
                    note = (
                        "Session KV evicted -> replay penalty"
                        if policy_id != "round_robin"
                        else "Cache-blind hop -> full KV replay"
                    )

            # Compatible-chunk micro-batching for cache_aware interactive steps
            if policy_id == "cache_aware" and sess.priority == "interactive" and cache_hit:
                # Count compatible interactive steps already ready on same worker within 14 ms window
                compat = 0
                for other in events:
                    if compat >= 3:
                        break
                    if (
                        other["kind"] == "step"
                        and other["ready_ms"] <= start_ms + 14.0
                        and pinned_worker.get(other["session_id"], -1) == wid
                        and session_map[other["session_id"]].priority == "interactive"
                    ):
                        compat += 1
                if compat > 0:
                    batch_size = 1 + compat
                    compute_ms = compute_ms / (1.0 + 0.14 * (batch_size - 1))
                    micro_batched_steps += 1
                    if not note:
                        note = f"Micro-batched x{batch_size} interactive chunk"
            elif cache_hit and not note:
                note = "Pinned rollout KV hit"

        # Add deterministic small compute jitter for non-flat ECDFs
        jitter_hash = ((_fnv1a(f"{sess.session_id}:{ev['step_idx']}:{policy_id}") % 1000) / 1000.0) - 0.5
        compute_ms = max(8.0, compute_ms * (1.0 + 0.06 * jitter_hash))

        finish_ms = start_ms + compute_ms
        total_ms = finish_ms - now

        w.free_at = finish_ms
        w.busy_ms += compute_ms
        w.handled_requests += 1
        if cache_hit:
            w.cache_hits += 1
            total_hits += 1
        cur_kv = w.kv_used()
        if cur_kv > w.peak_kv_gb:
            w.peak_kv_gb = cur_kv
        if len(w.active_sessions) > w.active_sessions_peak:
            w.active_sessions_peak = len(w.active_sessions)

        total_reqs += 1
        if finish_ms > sim_end_ms:
            sim_end_ms = finish_ms

        sla_met = True
        if ev["kind"] == "context_init":
            ttff_latencies.append(total_ms)
            # Schedule step 0
            events.append(
                {
                    "ready_ms": _r2(finish_ms + 18.0),
                    "seq": seq_counter,
                    "kind": "step",
                    "session_id": sess.session_id,
                    "step_idx": 0,
                    "migrated": False,
                }
            )
            seq_counter += 1
        else:
            step_latencies.append(total_ms)
            total_steps += 1
            sla_met = total_ms <= sla_budget_ms
            if not sla_met:
                sla_misses += 1
            next_idx = ev["step_idx"] + 1
            if next_idx < sess.steps:
                events.append(
                    {
                        "ready_ms": _r2(finish_ms + sess.step_interval_ms),
                        "seq": seq_counter,
                        "kind": "step",
                        "session_id": sess.session_id,
                        "step_idx": next_idx,
                        "migrated": False,
                    }
                )
                seq_counter += 1
            else:
                # Session finished: free per-rollout KV while keeping scene prefix cached
                if sess.session_id in w.active_sessions:
                    del w.active_sessions[sess.session_id]

        if len(trace_sample) < 60:
            trace_sample.append(
                {
                    "reqId": total_reqs,
                    "sessionId": sess.session_id,
                    "sceneId": sess.scene_id,
                    "priority": sess.priority,
                    "kind": ev["kind"],
                    "stepIdx": ev["step_idx"],
                    "workerId": wid,
                    "arrivalMs": _r2(now),
                    "queueMs": _r2(queue_ms),
                    "computeMs": _r2(compute_ms),
                    "totalMs": _r2(total_ms),
                    "cacheHit": cache_hit,
                    "batchSize": batch_size,
                    "slaMet": sla_met,
                    "note": note,
                }
            )

    ttff_sorted = sorted(ttff_latencies)
    step_sorted = sorted(step_latencies)

    # 30 evenly sampled ECDF points
    ecdf_points: List[Dict[str, float]] = []
    if step_sorted:
        for i in range(30):
            q = i / 29.0
            ecdf_points.append({"latencyMs": _r2(_quantile(step_sorted, q)), "cdf": _r4(q)})

    worker_snapshots: List[Dict[str, Any]] = []
    util_sum = 0.0
    total_evictions = 0
    for w in workers:
        util_pct = min(100.0, (w.busy_ms / max(1.0, sim_end_ms)) * 100.0)
        util_sum += util_pct
        total_evictions += w.evictions
        worker_snapshots.append(
            {
                "workerId": w.worker_id,
                "name": w.name,
                "status": w.status,
                "peakKvGb": _r2(min(w.kv_budget_gb * 1.15, w.peak_kv_gb)),
                "kvBudgetGb": _r2(w.kv_budget_gb),
                "residentScenes": sorted(w.resident_scenes.keys()),
                "activeSessionsPeak": w.active_sessions_peak,
                "handledRequests": w.handled_requests,
                "cacheHits": w.cache_hits,
                "evictions": w.evictions,
                "utilPct": _r2(util_pct),
            }
        )

    return {
        "policyId": policy_id,
        "label": label,
        "summary": summary,
        "cacheHitRate": _r4(total_hits / max(1, total_reqs)),
        "ttffP50Ms": _r2(_quantile(ttff_sorted, 0.50)),
        "ttffP95Ms": _r2(_quantile(ttff_sorted, 0.95)),
        "ttffP99Ms": _r2(_quantile(ttff_sorted, 0.99)),
        "stepP50Ms": _r2(_quantile(step_sorted, 0.50)),
        "stepP95Ms": _r2(_quantile(step_sorted, 0.95)),
        "stepP99Ms": _r2(_quantile(step_sorted, 0.99)),
        "slaMissRate": _r4(sla_misses / max(1, total_steps)),
        "kvEvictions": total_evictions,
        "stalledSessions": stalled_sessions,
        "meanGpuUtilPct": _r2(util_sum / max(1, worker_count)),
        "throughputStepsPerSec": _r2(total_steps / max(0.001, sim_end_ms / 1000.0)),
        "totalRequests": total_reqs,
        "microBatchedSteps": micro_batched_steps,
        "ecdfPoints": ecdf_points,
        "workers": worker_snapshots,
        "traceSample": trace_sample,
    }


def compare_policies(config: Dict[str, Any]) -> Dict[str, Any]:
    sessions = generate_workload(config)
    results = [
        _simulate_policy(pid, label, summary, config, sessions)
        for pid, label, summary in POLICY_SPECS
    ]
    return {
        "config": dict(config),
        "sessionCount": len(sessions),
        "uniqueScenes": len({s.scene_id for s in sessions}),
        "policies": results,
    }
