import type {
  ActiveRequestInfo,
  AdapterListResponse,
  PrefixCacheStats,
  PrefillQueueStats,
  ServerStatus,
  ThroughputStats,
} from "@/lib/api/types";

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function num(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function str(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function parseRequest(raw: unknown): ActiveRequestInfo | null {
  const r = asRecord(raw);
  if (!r || typeof r.id !== "string" || !r.id) return null;
  return {
    id: r.id,
    endpoint: str(r.endpoint),
    model: str(r.model),
    state_key: str(r.state_key) || undefined,
    created: typeof r.created === "number" ? r.created : undefined,
    finished: typeof r.finished === "number" ? r.finished : undefined,
    prompt_tokens: num(r.prompt_tokens),
    prefilled_tokens: num(r.prefilled_tokens),
    generated_tokens: num(r.generated_tokens),
    max_tokens: num(r.max_tokens),
    stop_requested: Boolean(r.stop_requested),
    pause_requested: Boolean(r.pause_requested),
    prefill_progress: num(r.prefill_progress),
    prefill_speed: num(r.prefill_speed),
    decode_speed: num(r.decode_speed),
  };
}

/**
 * Safely normalizes an untyped `runtime.backend` snapshot or `/v1/server/status`
 * response into a structured `ServerStatus`. Returns null when offline/empty.
 */
export function parseServerStatus(raw: unknown): ServerStatus | null {
  const obj = asRecord(raw);
  if (!obj) return null;

  const pcObj = asRecord(obj.prefix_cache);
  const prefix_cache: PrefixCacheStats | undefined = pcObj
    ? {
        hits: num(pcObj.hits),
        misses: num(pcObj.misses),
        evictions: num(pcObj.evictions),
        used_slots: num(pcObj.used_slots),
        capacity_slots: num(pcObj.capacity_slots),
      }
    : undefined;

  const tpObj = asRecord(obj.throughput);
  const throughput: ThroughputStats | undefined = tpObj
    ? {
        prompt_tokens: num(tpObj.prompt_tokens),
        cached_prompt_tokens: num(tpObj.cached_prompt_tokens),
        generated_tokens: num(tpObj.generated_tokens),
        prefill_ms: num(tpObj.prefill_ms),
        decode_ms: num(tpObj.decode_ms),
      }
    : undefined;

  const pqObj = asRecord(obj.prefill_queue);
  const prefill_queue: PrefillQueueStats | undefined = pqObj
    ? {
        hard_max_bsz: num(pqObj.hard_max_bsz),
        dynamic_max_bsz: num(pqObj.dynamic_max_bsz),
        reserved_bsz: num(pqObj.reserved_bsz),
        available_bsz: num(pqObj.available_bsz),
        queued_requests: num(pqObj.queued_requests),
        free_vram_bytes: num(pqObj.free_vram_bytes),
        total_vram_bytes: num(pqObj.total_vram_bytes),
        reserve_vram_bytes: num(pqObj.reserve_vram_bytes),
        bytes_per_bsz: num(pqObj.bytes_per_bsz),
        reserved_vram_bytes: num(pqObj.reserved_vram_bytes),
        resident_prefill_arena_bytes: num(pqObj.resident_prefill_arena_bytes),
        resident_prefill_lt_bytes: num(pqObj.resident_prefill_lt_bytes),
      }
    : undefined;

  const active_requests = Array.isArray(obj.active_requests)
    ? obj.active_requests
        .map(parseRequest)
        .filter((item): item is ActiveRequestInfo => item !== null)
    : [];

  const modelObj = asRecord(obj.model);
  return {
    status: str(obj.status, "unknown"),
    dynamic_loading:
      typeof obj.dynamic_loading === "boolean" ? obj.dynamic_loading : undefined,
    api_version: str(obj.api_version) || undefined,
    engine_version: str(obj.engine_version) || undefined,
    model: modelObj
      ? {
          id: typeof modelObj.id === "string" ? modelObj.id : null,
          name: typeof modelObj.name === "string" ? modelObj.name : null,
          path: typeof modelObj.path === "string" ? modelObj.path : null,
          loaded: Boolean(modelObj.loaded),
        }
      : undefined,
    prefill_chunk_size:
      typeof obj.prefill_chunk_size === "number"
        ? obj.prefill_chunk_size
        : undefined,
    max_decode_batch_size:
      typeof obj.max_decode_batch_size === "number"
        ? obj.max_decode_batch_size
        : undefined,
    prefix_cache,
    throughput,
    prefill_queue,
    active_requests,
    last_request: parseRequest(obj.last_request),
  };
}

/** Hit rate percentage (0..100), or null when no lookups have occurred yet. */
export function ratioPercent(numerator: number, denominator: number): number | null {
  if (!Number.isFinite(numerator) || !Number.isFinite(denominator) || denominator <= 0) {
    return null;
  }
  return Math.max(0, Math.min(100, (numerator / denominator) * 100));
}

export function prefixCacheHitRate(pc?: PrefixCacheStats): number | null {
  if (!pc) return null;
  return ratioPercent(pc.hits, pc.hits + pc.misses);
}

export function prefixCacheSlotUsage(pc?: PrefixCacheStats): number | null {
  if (!pc) return null;
  return ratioPercent(pc.used_slots, pc.capacity_slots);
}

export function cachedPromptRate(tp?: ThroughputStats): number | null {
  if (!tp) return null;
  return ratioPercent(tp.cached_prompt_tokens, tp.prompt_tokens);
}

/** Tokens per second computed from cumulative token count and elapsed ms. */
export function averageTokensPerSecond(tokens: number, elapsedMs: number): number | null {
  if (!Number.isFinite(tokens) || !Number.isFinite(elapsedMs) || elapsedMs <= 0 || tokens <= 0) {
    return null;
  }
  return (tokens * 1000) / elapsedMs;
}

export function adapterGpuHitRate(list?: AdapterListResponse | null): number | null {
  if (!list) return null;
  const hits = list.gpu_hits ?? 0;
  const misses = list.gpu_misses ?? 0;
  return ratioPercent(hits, hits + misses);
}

/** Normalizes adapter method label ("nora" -> "NoRA", default "MiSS"). */
export function adapterMethodLabel(method?: string): string {
  if (!method) return "MiSS";
  const lower = method.toLowerCase();
  if (lower === "nora") return "NoRA";
  if (lower === "miss") return "MiSS";
  return method;
}
