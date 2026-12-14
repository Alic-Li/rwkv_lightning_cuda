import type {
  OnlineRLCacheStats,
  OnlineRLHealth,
  OnlineRLMethod,
  OnlineRLPolicyInfo,
} from "@/lib/api/types";

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function asNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function asString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function asBoolean(value: unknown, fallback = false): boolean {
  return typeof value === "boolean" ? value : fallback;
}

function parseCache(raw: unknown): OnlineRLCacheStats | undefined {
  const rec = asRecord(raw);
  if (!rec) return undefined;
  return {
    capacity: asNumber(rec.capacity),
    effective_capacity: asNumber(rec.effective_capacity),
    ram_bytes: asNumber(rec.ram_bytes),
    vram_bytes: asNumber(rec.vram_bytes),
    memory_limit_bytes: asNumber(rec.memory_limit_bytes),
    entry_bytes: asNumber(rec.entry_bytes),
    cached_prefixes: asNumber(rec.cached_prefixes),
    used_bytes: asNumber(rec.used_bytes),
    free_slots: asNumber(rec.free_slots),
    hits: asNumber(rec.hits),
    misses: asNumber(rec.misses),
    evictions: asNumber(rec.evictions),
    retired_prefixes: asNumber(rec.retired_prefixes),
  };
}

function asVersionString(value: unknown, fallback = ""): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" && Number.isFinite(value)) return String(value);
  return fallback;
}

function parsePolicies(raw: unknown): OnlineRLPolicyInfo[] {
  if (!Array.isArray(raw)) return [];
  const out: OnlineRLPolicyInfo[] = [];
  for (const item of raw) {
    const rec = asRecord(item);
    if (!rec) continue;
    out.push({
      version: asVersionString(rec.version),
      step: asNumber(rec.step),
      cache_enabled: asBoolean(rec.cache_enabled),
      cached_prefixes: asNumber(rec.cached_prefixes),
      cache_bytes: asNumber(rec.cache_bytes),
    });
  }
  return out;
}

/** Normalize the raw `/health` payload from `rwkv_*_tune_server`. */
export function parseOnlineRLHealth(raw: unknown): OnlineRLHealth | null {
  const rec = asRecord(raw);
  if (!rec || asString(rec.status) !== "ok") return null;
  const stop = Array.isArray(rec.default_stop)
    ? rec.default_stop.filter((v): v is string => typeof v === "string")
    : [];
  return {
    status: "ok",
    mode: asString(rec.mode, "miss"),
    role: asString(rec.role, "colocated"),
    continuous_batching: asBoolean(rec.continuous_batching),
    max_policy_lag: asNumber(rec.max_policy_lag),
    dtype: asString(rec.dtype, "bfloat16"),
    gemm_mode: asString(rec.gemm_mode, "bf16"),
    max_grad_norm: asNumber(rec.max_grad_norm),
    step: asNumber(rec.step),
    policy_version: asVersionString(rec.policy_version),
    published_step: asNumber(rec.published_step),
    reference_version: asVersionString(rec.reference_version),
    reference_step: asNumber(rec.reference_step),
    reference_cache_enabled: asBoolean(rec.reference_cache_enabled),
    reference_cached_prefixes: asNumber(rec.reference_cached_prefixes),
    reference_cache_bytes: asNumber(rec.reference_cache_bytes),
    chunk: asNumber(rec.chunk),
    ctx: asNumber(rec.ctx),
    vocab_size: asNumber(rec.vocab_size),
    max_batch: asNumber(rec.max_batch),
    micro_bsz: asNumber(rec.micro_bsz),
    default_max_tokens: asNumber(rec.default_max_tokens),
    default_stop: stop,
    cache: parseCache(rec.cache),
    policies: parsePolicies(rec.policies),
  };
}

/** Hit rate in [0, 100], or null when no lookups have been served yet. */
export function onlineRLCacheHitRate(
  cache: OnlineRLCacheStats | undefined,
): number | null {
  if (!cache) return null;
  const total = cache.hits + cache.misses;
  if (total <= 0) return null;
  return (cache.hits / total) * 100;
}

/** Number of learner updates that have not been published to rollout yet. */
export function onlineRLPendingSteps(health: OnlineRLHealth | null): number {
  if (!health) return 0;
  return Math.max(0, health.step - health.published_step);
}

export function onlineRLPublishPending(health: OnlineRLHealth | null): boolean {
  return onlineRLPendingSteps(health) > 0;
}

/**
 * Shorten 32-hex fingerprint versions like
 * `607adabd1d91bb4735a7fa180037d132:1:5` to `607adabd…:1:5` for KPI cards.
 */
export function compactPolicyVersion(version: string): string {
  if (!version) return "—";
  const sep = version.indexOf(":");
  if (sep > 10) {
    return `${version.slice(0, 8)}…${version.slice(sep)}`;
  }
  return version.length > 18 ? `${version.slice(0, 14)}…` : version;
}

/**
 * Control gating mirroring `runtimeButtonState`:
 * - a managed process stays stoppable while starting (`managed && !running`),
 * - an external process (`!managed && running`) cannot be started or stopped.
 */
export function onlineRLButtonState({
  reachableAgent,
  busy,
  managed,
  running,
  canStart,
}: {
  reachableAgent: boolean;
  busy: boolean;
  managed: boolean;
  running: boolean;
  canStart: boolean;
}) {
  const locked = !reachableAgent || busy;
  return {
    startDisabled: locked || !canStart || managed || running,
    stopDisabled: locked || !managed,
  };
}

export function buildOnlineRLCliCommand(
  baseUrl: string,
  method: OnlineRLMethod,
): string {
  const clean = (baseUrl || "http://127.0.0.1:8848").replace(/\/+$/, "");
  const modeLabel =
    method === "state" ? "state" : method === "nora" ? "nora" : "miss";
  return [
    `python -c "from tools.online_rl import Client;`,
    `c = Client('${clean}');`,
    `print('${modeLabel}:', c.call('/health'))"`,
  ].join(" ");
}

export interface LogprobSummary {
  count: number;
  sum: number;
  mean: number;
  min: number;
}

export function summarizeLogprobs(
  logprobs: readonly number[] | undefined,
): LogprobSummary | null {
  if (!logprobs || logprobs.length === 0) return null;
  let sum = 0;
  let min = Infinity;
  let count = 0;
  for (const v of logprobs) {
    if (!Number.isFinite(v)) continue;
    sum += v;
    if (v < min) min = v;
    count++;
  }
  if (count === 0) return null;
  return { count, sum, mean: sum / count, min };
}
