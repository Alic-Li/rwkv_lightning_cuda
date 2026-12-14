import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  Check,
  Database,
  HardDrive,
  Info,
  Layers,
  RefreshCw,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import { useCurrent } from "@/app/use-current";
import { PageHeader } from "@/components/common";
import { modelName, runtimeLabel, runtimeTone } from "@/components/node-status";
import { Badge, StatusPill } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Field } from "@/components/ui/field";
import { FileDrop } from "@/components/ui/file-drop";
import { Input, MonoInput } from "@/components/ui/input";
import { Notice, Separator } from "@/components/ui/primitives";
import { adapterIDFromFilename } from "@/lib/api/client";
import { inferenceApi } from "@/lib/api/inference";
import { runtimeApi } from "@/lib/api/runtime";
import type {
  ActiveRequestInfo,
  AdapterEntry,
  AdapterListResponse,
  ServerStatus,
  UploadedState,
} from "@/lib/api/types";
import { basename, formatBytes, formatCount } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import {
  adapterGpuHitRate,
  adapterMethodLabel,
  averageTokensPerSecond,
  cachedPromptRate,
  parseServerStatus,
  prefixCacheHitRate,
  prefixCacheSlotUsage,
  ratioPercent,
} from "@/lib/observability";
import { navigate } from "@/lib/router";
import { cn } from "@/lib/utils";
import { hasCapability } from "@/stores/backends";
import { useNodes } from "@/stores/nodes";
import { useSettings } from "@/stores/settings";
import { toast, useUI } from "@/stores/ui";
import { NoNodeNotice } from "@/pages/nodes-page";

const describe = (cause: unknown) =>
  cause instanceof Error ? cause.message : String(cause);

function formatPct(value: number | null) {
  return value === null ? "—" : `${value.toFixed(1)}%`;
}

function formatTokS(value: number | null) {
  if (value === null || !Number.isFinite(value) || value <= 0) return "—";
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} tok/s`;
}

function MeterBar({
  percent,
  tone = "accent",
}: {
  percent: number | null;
  tone?: "accent" | "ok" | "warn";
}) {
  const width = percent === null ? 0 : Math.max(0, Math.min(100, percent));
  const fill =
    tone === "ok"
      ? "bg-ok"
      : tone === "warn"
        ? "bg-warn"
        : "bg-foreground/75";
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
      <div
        className={cn("h-full rounded-full transition-[width] duration-300", fill)}
        style={{ width: `${width}%` }}
      />
    </div>
  );
}

function StatCell({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub?: string;
}) {
  return (
    <div className="rounded-lg border border-border/70 bg-muted/30 px-3 py-2.5">
      <div className="text-[11px] text-muted-foreground">{label}</div>
      <div className="mt-1 font-mono text-[16px] font-semibold tracking-tight tabular-nums">
        {value}
      </div>
      {sub && (
        <div className="mt-0.5 truncate font-mono text-[11px] text-muted-foreground tabular-nums">
          {sub}
        </div>
      )}
    </div>
  );
}

/**
 * Runtime observability & hot-loadable resource workbench:
 * Prefix Cache metrics, Prefill admission & throughput, in-flight requests,
 * hot-loaded MiSS / NoRA adapters, and uploaded initial states.
 */
export function CachePage() {
  const { t } = useI18n();
  const { backendId, backend, runtime } = useCurrent();
  const refreshNode = useNodes((s) => s.refresh);
  const generation = useSettings((s) => s.generation);
  const setGeneration = useSettings((s) => s.setGeneration);
  const openFsBrowser = useUI((s) => s.openFsBrowser);

  const inferenceOnly = backend?.kind === "inference_only";
  const canBrowseFs = hasCapability(backend, "fs");
  const canImportState = hasCapability(backend, "state_import");

  const [directStatus, setDirectStatus] = useState<ServerStatus | null>(null);
  const [adapters, setAdapters] = useState<AdapterListResponse | null>(null);
  const [states, setStates] = useState<UploadedState[]>([]);
  const [refreshing, setRefreshing] = useState(false);
  const [revision, setRevision] = useState(0);

  // Adapter forms
  const [registerId, setRegisterId] = useState("");
  const [adapterPath, setAdapterPath] = useState("");
  const [uploadId, setUploadId] = useState("");
  const [metadata, setMetadata] = useState<File>();
  const [adapterBusy, setAdapterBusy] = useState(false);

  // State forms
  const [statePath, setStatePath] = useState("");
  const [stateBusy, setStateBusy] = useState(false);

  // Stopping request state
  const [stoppingId, setStoppingId] = useState<string | null>(null);

  const agentStatus = useMemo(
    () => parseServerStatus(runtime?.backend),
    [runtime?.backend],
  );
  const status = inferenceOnly ? directStatus : agentStatus;
  const serviceReady = inferenceOnly
    ? status?.status === "running"
    : runtime?.status === "ready";

  // Poll /v1/server/status directly only on inference_only nodes (Agent nodes
  // already piggyback /v1/server/status inside runtime.backend every 1.6s).
  useEffect(() => {
    if (!backendId || !inferenceOnly) {
      setDirectStatus(null);
      return;
    }
    let active = true;
    const poll = async (signal?: AbortSignal) => {
      try {
        const res = await inferenceApi.serverStatus(backendId, signal);
        if (active) setDirectStatus(parseServerStatus(res));
      } catch {
        if (active) setDirectStatus(null);
      }
    };
    const controller = new AbortController();
    void poll(controller.signal);
    const timer = window.setInterval(() => void poll(), 2000);
    return () => {
      active = false;
      controller.abort();
      window.clearInterval(timer);
    };
  }, [backendId, inferenceOnly, revision]);

  // Fetch adapters and uploaded states when the inference service is ready.
  useEffect(() => {
    if (!backendId || !serviceReady) {
      setAdapters(null);
      setStates([]);
      return;
    }
    const controller = new AbortController();
    setRefreshing(true);
    Promise.allSettled([
      inferenceApi.listAdapters(backendId, controller.signal),
      inferenceApi.listStates(backendId, controller.signal),
    ])
      .then(([adapterRes, stateRes]) => {
        if (controller.signal.aborted) return;
        if (adapterRes.status === "fulfilled") {
          setAdapters(adapterRes.value ?? null);
        }
        if (stateRes.status === "fulfilled") {
          setStates(stateRes.value?.data ?? []);
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setRefreshing(false);
      });
    return () => controller.abort();
  }, [backendId, serviceReady, revision]);

  const triggerRefresh = useCallback(() => {
    if (!backendId) return;
    setRevision((v) => v + 1);
    if (!inferenceOnly) void refreshNode(backendId);
  }, [backendId, inferenceOnly, refreshNode]);

  const stopReq = async (requestId = "") => {
    if (!backendId) return;
    setStoppingId(requestId || "__all__");
    try {
      await inferenceApi.stopRequest(backendId, requestId);
      toast.success(t("cache.requestStopped"));
      triggerRefresh();
    } catch (cause) {
      toast.error(t("toast.failed", { error: describe(cause) }));
    } finally {
      setStoppingId(null);
    }
  };

  const selectAdapter = (id: string, version: string) => {
    if (generation.adapter_id === id && generation.adapter_version === version) {
      setGeneration({ adapter_id: "", adapter_version: "", adapter_scale: "" });
      return;
    }
    setGeneration({
      adapter_id: id,
      adapter_version: version,
      adapter_scale: "",
    });
  };

  const registerAdapter = async () => {
    const id = registerId.trim();
    const target = adapterPath.trim();
    if (!backendId || !id || !target) return;
    setAdapterBusy(true);
    try {
      const result = await inferenceApi.registerAdapter(backendId, id, target);
      const registeredId = result?.adapter_id ?? id;
      const registeredVer = result?.version ?? "";
      toast.success(
        t("toast.adapterRegistered", {
          id: registeredId,
          version: registeredVer,
        }),
      );
      setRegisterId("");
      setAdapterPath("");
      triggerRefresh();
    } catch (cause) {
      toast.error(t("toast.failed", { error: describe(cause) }));
    } finally {
      setAdapterBusy(false);
    }
  };

  const uploadAdapter = async (file: File) => {
    if (!backendId) return;
    const id = uploadId.trim() || adapterIDFromFilename(file.name);
    setAdapterBusy(true);
    try {
      const result = await inferenceApi.uploadAdapter(
        backendId,
        id,
        file,
        metadata,
      );
      toast.success(
        t("toast.adapterRegistered", {
          id: result?.adapter_id ?? id,
          version: result?.version ?? "",
        }),
      );
      setUploadId("");
      setMetadata(undefined);
      triggerRefresh();
    } catch (cause) {
      toast.error(t("toast.failed", { error: describe(cause) }));
    } finally {
      setAdapterBusy(false);
    }
  };

  const deleteAdapter = async (entry: AdapterEntry) => {
    if (!backendId) return;
    if (
      !window.confirm(
        t("adapter.deleteConfirm", { id: entry.id, version: entry.version }),
      )
    )
      return;
    setAdapterBusy(true);
    try {
      await inferenceApi.deleteAdapter(backendId, entry);
      if (
        generation.adapter_id === entry.id &&
        generation.adapter_version === entry.version
      ) {
        setGeneration({ adapter_id: "", adapter_version: "", adapter_scale: "" });
      }
      toast.success(t("toast.adapterDeleted", { id: entry.id }));
      triggerRefresh();
    } catch (cause) {
      toast.error(t("toast.failed", { error: describe(cause) }));
    } finally {
      setAdapterBusy(false);
    }
  };

  const importState = async () => {
    const target = statePath.trim();
    if (!backendId || !target) return;
    setStateBusy(true);
    try {
      await runtimeApi.importState(backendId, target);
      toast.success(t("toast.stateUploaded", { name: basename(target) }));
      setStatePath("");
      triggerRefresh();
    } catch (cause) {
      toast.error(t("toast.failed", { error: describe(cause) }));
    } finally {
      setStateBusy(false);
    }
  };

  const uploadState = async (file: File) => {
    if (!backendId) return;
    setStateBusy(true);
    try {
      await inferenceApi.uploadState(backendId, file);
      toast.success(t("toast.stateUploaded", { name: file.name }));
      triggerRefresh();
    } catch (cause) {
      toast.error(t("toast.failed", { error: describe(cause) }));
    } finally {
      setStateBusy(false);
    }
  };

  const deleteState = async (entry: UploadedState) => {
    if (!backendId) return;
    if (!window.confirm(t("state.deleteConfirm", { name: entry.filename })))
      return;
    setStateBusy(true);
    try {
      await inferenceApi.deleteState(backendId, entry.state_id);
      if (generation.state_id === entry.state_id) {
        setGeneration({ state_id: "" });
      }
      toast.success(t("toast.stateDeleted", { name: entry.filename }));
      triggerRefresh();
    } catch (cause) {
      toast.error(t("toast.failed", { error: describe(cause) }));
    } finally {
      setStateBusy(false);
    }
  };

  const pc = status?.prefix_cache;
  const tp = status?.throughput;
  const pq = status?.prefill_queue;
  const activeRequests: ActiveRequestInfo[] = status?.active_requests ?? [];
  const lastRequest = status?.last_request ?? null;

  const hitRate = prefixCacheHitRate(pc);
  const slotUsage = prefixCacheSlotUsage(pc);
  const promptReuse = cachedPromptRate(tp);
  const prefillTokS = averageTokensPerSecond(
    (tp?.prompt_tokens ?? 0) - (tp?.cached_prompt_tokens ?? 0),
    tp?.prefill_ms ?? 0,
  );
  const decodeTokS = averageTokensPerSecond(
    tp?.generated_tokens ?? 0,
    tp?.decode_ms ?? 0,
  );
  const admissionPct = pq
    ? ratioPercent(pq.reserved_bsz, pq.dynamic_max_bsz)
    : null;
  const residentWsBytes =
    (pq?.resident_prefill_arena_bytes ?? 0) +
    (pq?.resident_prefill_lt_bytes ?? 0);
  const gpuAdapterHitRate = adapterGpuHitRate(adapters);
  const adapterEntries = adapters?.data ?? [];

  const activeModel =
    status?.model?.name || status?.model?.id || modelName(runtime);

  return (
    <div className="max-w-[1240px] px-6 pt-5.5 pb-10">
      <PageHeader
        eyebrow={backend?.name ?? "—"}
        title={t("cache.title")}
        description={t("cache.subtitle")}
        actions={
          <Button
            variant="outline"
            size="sm"
            disabled={!backendId || refreshing}
            onClick={triggerRefresh}
          >
            <RefreshCw
              className={cn("size-3.5", refreshing && "animate-spin")}
            />
            {t("common.refresh")}
          </Button>
        }
      />

      <NoNodeNotice />

      {backend && (
        <div className="mt-4 flex flex-wrap items-center gap-3 rounded-xl border border-border bg-card px-4 py-2.5 text-[12.5px]">
          <StatusPill
            tone={
              serviceReady
                ? "ok"
                : runtime
                  ? runtimeTone(runtime)
                  : "idle"
            }
            label={
              serviceReady
                ? t("status.ready")
                : runtime
                  ? runtimeLabel(t, runtime)
                  : t("status.offline")
            }
          />
          {activeModel && (
            <span className="truncate font-mono text-[12px] text-foreground">
              {activeModel}
            </span>
          )}
          {status?.prefill_chunk_size !== undefined && (
            <Badge className="font-mono text-[11px]">
              chunk={status.prefill_chunk_size}
            </Badge>
          )}
          {status?.max_decode_batch_size !== undefined && (
            <Badge className="font-mono text-[11px]">
              decode_bsz={status.max_decode_batch_size}
            </Badge>
          )}
          {!serviceReady && (
            <Button
              variant="ghost"
              size="sm"
              className="ml-auto h-7 text-[12px]"
              onClick={() => navigate("runtime")}
            >
              {t("cache.openRuntime")}
            </Button>
          )}
        </div>
      )}

      {backend && !serviceReady && (
        <Notice
          tone="info"
          className="mt-4"
          icon={<Info className="size-3.5" />}
        >
          {t("cache.offlineNotice")}
        </Notice>
      )}

      {/* Row 1: Prefix Cache + Throughput & Prefill Admission */}
      <div className="mt-4 grid gap-3.5 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-1.5">
              <Database className="size-3.5 text-muted-foreground" />
              {t("cache.prefixTitle")}
            </CardTitle>
            {pc && (
              <span className="font-mono text-[11.5px] text-muted-foreground tabular-nums">
                {pc.used_slots} / {pc.capacity_slots} slots
              </span>
            )}
          </CardHeader>
          <CardContent className="grid gap-3.5">
            <div className="grid grid-cols-3 gap-2.5">
              <StatCell
                label={t("cache.hitRate")}
                value={formatPct(hitRate)}
                sub={
                  pc
                    ? `${formatCount(pc.hits)} / ${formatCount(pc.hits + pc.misses)}`
                    : undefined
                }
              />
              <StatCell
                label={t("cache.slotUsage")}
                value={formatPct(slotUsage)}
                sub={pc ? `${pc.used_slots} / ${pc.capacity_slots}` : undefined}
              />
              <StatCell
                label={t("cache.cachedPrompt")}
                value={formatPct(promptReuse)}
                sub={
                  tp
                    ? `${formatCount(tp.cached_prompt_tokens)} / ${formatCount(tp.prompt_tokens)}`
                    : undefined
                }
              />
            </div>

            <div className="grid gap-2">
              <div className="flex items-center justify-between text-[11.5px] text-muted-foreground">
                <span>{t("cache.slotUsage")}</span>
                <span className="font-mono tabular-nums">
                  {pc ? `${pc.used_slots} / ${pc.capacity_slots}` : "—"}
                </span>
              </div>
              <MeterBar
                percent={slotUsage}
                tone={
                  slotUsage !== null && slotUsage > 85 ? "warn" : "ok"
                }
              />
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[12px] text-muted-foreground">
              <span>
                {t("cache.hits")}:{" "}
                <strong className="font-mono font-medium text-foreground tabular-nums">
                  {formatCount(pc?.hits)}
                </strong>
              </span>
              <span>
                {t("cache.misses")}:{" "}
                <strong className="font-mono font-medium text-foreground tabular-nums">
                  {formatCount(pc?.misses)}
                </strong>
              </span>
              <span>
                {t("cache.evictions")}:{" "}
                <strong className="font-mono font-medium text-foreground tabular-nums">
                  {formatCount(pc?.evictions)}
                </strong>
              </span>
            </div>

            {serviceReady && pc && pc.capacity_slots === 0 && (
              <Notice tone="info" icon={<Info className="size-3.5" />}>
                {t("cache.disabledHint")}
              </Notice>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-1.5">
              <Zap className="size-3.5 text-muted-foreground" />
              {t("cache.throughputTitle")}
            </CardTitle>
            {pq && (
              <span className="font-mono text-[11.5px] text-muted-foreground tabular-nums">
                {t("cache.queued")}: {pq.queued_requests}
              </span>
            )}
          </CardHeader>
          <CardContent className="grid gap-3.5">
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              <StatCell
                label={t("cache.prefillSpeed")}
                value={formatTokS(prefillTokS)}
                sub={`${formatCount(tp?.prompt_tokens)} tok`}
              />
              <StatCell
                label={t("cache.decodeSpeed")}
                value={formatTokS(decodeTokS)}
                sub={`${formatCount(tp?.generated_tokens)} tok`}
              />
              <StatCell
                label={t("cache.residentWs")}
                value={pq ? formatBytes(residentWsBytes) : "—"}
                sub={
                  pq
                    ? `arena ${formatBytes(pq.resident_prefill_arena_bytes)}`
                    : undefined
                }
              />
              <StatCell
                label={t("cache.vramFree")}
                value={pq ? formatBytes(pq.free_vram_bytes) : "—"}
                sub={
                  pq
                    ? `/ ${formatBytes(pq.total_vram_bytes)}`
                    : undefined
                }
              />
            </div>

            <div className="grid gap-2">
              <div className="flex items-center justify-between text-[11.5px] text-muted-foreground">
                <span>{t("cache.admission")}</span>
                <span className="font-mono tabular-nums">
                  {pq
                    ? `${pq.reserved_bsz} / ${pq.dynamic_max_bsz} (${t("cache.hardCap")} ${pq.hard_max_bsz})`
                    : "—"}
                </span>
              </div>
              <MeterBar
                percent={admissionPct}
                tone={
                  admissionPct !== null && admissionPct > 80
                    ? "warn"
                    : "accent"
                }
              />
            </div>

            <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[12px] text-muted-foreground">
              <span>
                {t("cache.reservedVram")}:{" "}
                <strong className="font-mono font-medium text-foreground tabular-nums">
                  {pq ? formatBytes(pq.reserved_vram_bytes) : "—"}
                </strong>
              </span>
              <span>
                {t("cache.promptTokens")}:{" "}
                <strong className="font-mono font-medium text-foreground tabular-nums">
                  {formatCount(tp?.prompt_tokens)}
                </strong>
              </span>
              <span>
                {t("cache.generatedTokens")}:{" "}
                <strong className="font-mono font-medium text-foreground tabular-nums">
                  {formatCount(tp?.generated_tokens)}
                </strong>
              </span>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Row 2: In-flight Active Requests */}
      <Card className="mt-3.5">
        <CardHeader>
          <CardTitle className="flex items-center gap-1.5">
            <Activity className="size-3.5 text-muted-foreground" />
            {t("cache.activeTitle")}
            <Badge className="ml-1 font-mono text-[11px]">
              {t("cache.activeCount", { count: activeRequests.length })}
            </Badge>
          </CardTitle>
          {activeRequests.length > 0 && (
            <Button
              variant="outline"
              size="sm"
              className="h-7 text-[11.5px]"
              disabled={stoppingId !== null}
              onClick={() => void stopReq("")}
            >
              <Square className="size-3" />
              {t("cache.stopAll")}
            </Button>
          )}
        </CardHeader>
        <CardContent>
          {activeRequests.length === 0 ? (
            <div className="flex flex-wrap items-center justify-between gap-2 text-[12.5px] text-muted-foreground">
              <span>{t("cache.activeEmpty")}</span>
              {lastRequest && (
                <span className="font-mono text-[11.5px] tabular-nums">
                  {t("cache.lastRequest")}: {lastRequest.endpoint || lastRequest.id} ·{" "}
                  {lastRequest.prompt_tokens} in / {lastRequest.generated_tokens} out
                  {lastRequest.decode_speed > 0
                    ? ` · ${lastRequest.decode_speed.toFixed(1)} tok/s`
                    : ""}
                </span>
              )}
            </div>
          ) : (
            <div className="grid gap-2">
              {activeRequests.map((req) => (
                <div
                  key={req.id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border bg-muted/25 px-3 py-2 text-[12px]"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="truncate font-mono font-medium text-foreground">
                        {req.id}
                      </span>
                      {req.endpoint && (
                        <Badge className="font-mono text-[10.5px]">
                          {req.endpoint}
                        </Badge>
                      )}
                    </div>
                    <div className="mt-0.5 flex flex-wrap gap-x-3 font-mono text-[11px] text-muted-foreground tabular-nums">
                      <span>
                        prefill {req.prefilled_tokens}/{req.prompt_tokens}
                      </span>
                      <span>
                        gen {req.generated_tokens}/{req.max_tokens}
                      </span>
                      {req.prefill_speed > 0 && (
                        <span>P: {req.prefill_speed.toFixed(0)} tok/s</span>
                      )}
                      {req.decode_speed > 0 && (
                        <span>D: {req.decode_speed.toFixed(1)} tok/s</span>
                      )}
                    </div>
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    className="h-7 text-[11.5px]"
                    disabled={stoppingId !== null}
                    onClick={() => void stopReq(req.id)}
                  >
                    <Square className="size-3" />
                    {t("cache.stopRequest")}
                  </Button>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Row 3: Hot-loaded Adapters (MiSS / NoRA) & Uploaded Initial States */}
      <div className="mt-3.5 grid gap-3.5 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-1.5">
              <Layers className="size-3.5 text-muted-foreground" />
              {t("cache.adaptersTitle")}
            </CardTitle>
            <span className="font-mono text-[11.5px] text-muted-foreground tabular-nums">
              {adapterEntries.length}
            </span>
          </CardHeader>
          <CardContent className="grid gap-3.5">
            {adapters && (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                <StatCell
                  label={t("adapter.ram")}
                  value={formatBytes(adapters.ram_bytes)}
                  sub={
                    adapters.ram_hits !== undefined
                      ? `hits ${formatCount(adapters.ram_hits)}`
                      : undefined
                  }
                />
                <StatCell
                  label={t("adapter.gpu")}
                  value={formatBytes(adapters.gpu_bytes)}
                  sub={
                    adapters.gpu_peak_bytes !== undefined
                      ? `${t("cache.gpuPeak")} ${formatBytes(adapters.gpu_peak_bytes)}`
                      : undefined
                  }
                />
                <StatCell
                  label={t("cache.gpuHitRate")}
                  value={formatPct(gpuAdapterHitRate)}
                  sub={
                    adapters.gpu_hits !== undefined
                      ? `${adapters.gpu_hits} / ${(adapters.gpu_hits ?? 0) + (adapters.gpu_misses ?? 0)}`
                      : undefined
                  }
                />
                <StatCell
                  label={t("adapter.uploads")}
                  value={formatCount(adapters.uploads)}
                  sub={
                    adapters.h2d_ms !== undefined
                      ? `${t("cache.h2dTotal")} ${adapters.h2d_ms.toFixed(1)} ms`
                      : undefined
                  }
                />
              </div>
            )}

            {adapterEntries.length === 0 ? (
              <p className="text-[12.5px] text-muted-foreground">
                {t("adapter.empty")}
              </p>
            ) : (
              <div className="grid gap-2">
                {adapterEntries.map((entry) => {
                  const active =
                    generation.adapter_id === entry.id &&
                    generation.adapter_version === entry.version;
                  const method = adapterMethodLabel(entry.manifest?.method);
                  const targetsLen = Array.isArray(entry.manifest?.targets)
                    ? entry.manifest.targets.length
                    : 0;
                  return (
                    <div
                      key={`${entry.id}:${entry.version}`}
                      className={cn(
                        "flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[12px]",
                        active
                          ? "border-foreground/35 bg-muted/50"
                          : "border-border bg-background",
                      )}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="truncate font-mono font-medium">
                            {entry.id}
                          </span>
                          <Badge className="font-mono text-[10.5px]">
                            {method}
                          </Badge>
                          <span className="font-mono text-[11px] text-muted-foreground">
                            {entry.version}
                          </span>
                        </div>
                        <div className="mt-0.5 flex flex-wrap gap-x-3 font-mono text-[11px] text-muted-foreground tabular-nums">
                          <span>rank={entry.manifest?.rank ?? "—"}</span>
                          <span>
                            scale={entry.manifest?.scale ?? entry.manifest?.alpha ?? "—"}
                          </span>
                          {targetsLen > 0 && (
                            <span>
                              {t("cache.targetsCount", { count: targetsLen })}
                            </span>
                          )}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <Button
                          variant={active ? "secondary" : "outline"}
                          size="sm"
                          className="h-7 text-[11.5px]"
                          onClick={() => selectAdapter(entry.id, entry.version)}
                        >
                          {active && <Check className="size-3" />}
                          {active ? t("cache.inUse") : t("cache.useInChat")}
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-7 w-7 p-0 text-muted-foreground hover:text-bad"
                          disabled={adapterBusy}
                          aria-label={t("common.delete")}
                          onClick={() => void deleteAdapter(entry)}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <Separator />

            <div className="grid gap-3">
              <div className="text-[12px] font-medium text-foreground">
                {t("adapter.registerPath")}
              </div>
              <div className="grid gap-2 sm:grid-cols-[140px_minmax(0,1fr)_auto]">
                <MonoInput
                  placeholder={t("adapter.id")}
                  value={registerId}
                  disabled={!serviceReady || adapterBusy}
                  onChange={(e) => setRegisterId(e.target.value)}
                />
                <div className="flex gap-1.5">
                  <MonoInput
                    placeholder="/path/to/adapter-final.pth"
                    value={adapterPath}
                    disabled={!serviceReady || adapterBusy}
                    onChange={(e) => setAdapterPath(e.target.value)}
                  />
                  {canBrowseFs && (
                    <Button
                      variant="outline"
                      size="sm"
                      className="shrink-0"
                      disabled={!serviceReady || adapterBusy}
                      onClick={() =>
                        openFsBrowser((picked) => {
                          setAdapterPath(picked);
                          if (!registerId.trim()) {
                            setRegisterId(
                              adapterIDFromFilename(basename(picked)),
                            );
                          }
                        }, adapterPath)
                      }
                    >
                      <HardDrive className="size-3.5" />
                    </Button>
                  )}
                </div>
                <Button
                  size="sm"
                  disabled={
                    !serviceReady ||
                    adapterBusy ||
                    !registerId.trim() ||
                    !adapterPath.trim()
                  }
                  onClick={() => void registerAdapter()}
                >
                  {t("common.add")}
                </Button>
              </div>

              <div className="grid gap-2 sm:grid-cols-2">
                <Field label={t("adapter.id")}>
                  <Input
                    placeholder={t("common.optional")}
                    value={uploadId}
                    disabled={!serviceReady || adapterBusy}
                    onChange={(e) => setUploadId(e.target.value)}
                  />
                </Field>
                <FileDrop
                  accept=".json"
                  file={metadata}
                  disabled={!serviceReady || adapterBusy}
                  label={t("adapter.uploadJson")}
                  onFile={(file) => setMetadata(file)}
                />
              </div>
              <FileDrop
                accept=".pth"
                disabled={!serviceReady || adapterBusy}
                label={t("adapter.uploadPth")}
                onFile={(file) => {
                  if (file) void uploadAdapter(file);
                }}
              />
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-1.5">
              <HardDrive className="size-3.5 text-muted-foreground" />
              {t("cache.statesTitle")}
            </CardTitle>
            <span className="font-mono text-[11.5px] text-muted-foreground tabular-nums">
              {states.length}
            </span>
          </CardHeader>
          <CardContent className="grid gap-3.5">
            {states.length === 0 ? (
              <p className="text-[12.5px] text-muted-foreground">
                {t("cache.statesEmpty")}
              </p>
            ) : (
              <div className="grid gap-2">
                {states.map((entry) => {
                  const active = generation.state_id === entry.state_id;
                  const dims =
                    entry.layers && entry.heads && entry.head_size
                      ? `${entry.layers}L × ${entry.heads}H × ${entry.head_size}`
                      : "";
                  return (
                    <div
                      key={entry.state_id}
                      className={cn(
                        "flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-2 text-[12px]",
                        active
                          ? "border-foreground/35 bg-muted/50"
                          : "border-border bg-background",
                      )}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="truncate font-mono font-medium">
                          {entry.original_filename || entry.filename}
                        </div>
                        <div className="mt-0.5 flex flex-wrap gap-x-3 font-mono text-[11px] text-muted-foreground tabular-nums">
                          <span>{entry.state_id}</span>
                          <span>{formatBytes(entry.size_bytes)}</span>
                          {dims && <span>{dims}</span>}
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <Button
                          variant={active ? "secondary" : "outline"}
                          size="sm"
                          className="h-7 text-[11.5px]"
                          onClick={() =>
                            setGeneration({
                              state_id: active ? "" : entry.state_id,
                            })
                          }
                        >
                          {active && <Check className="size-3" />}
                          {active
                            ? t("cache.clearSelection")
                            : t("cache.selectState")}
                        </Button>
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-7 w-7 p-0 text-muted-foreground hover:text-bad"
                          disabled={stateBusy}
                          aria-label={t("common.delete")}
                          onClick={() => void deleteState(entry)}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <Separator />

            <div className="grid gap-3">
              {canImportState && (
                <div className="grid gap-2">
                  <div className="text-[12px] font-medium text-foreground">
                    {t("cache.importPath")}
                  </div>
                  <div className="flex gap-1.5">
                    <MonoInput
                      placeholder="/path/to/state.pth"
                      value={statePath}
                      disabled={!serviceReady || stateBusy}
                      onChange={(e) => setStatePath(e.target.value)}
                    />
                    {canBrowseFs && (
                      <Button
                        variant="outline"
                        size="sm"
                        className="shrink-0"
                        disabled={!serviceReady || stateBusy}
                        onClick={() =>
                          openFsBrowser(
                            (picked) => setStatePath(picked),
                            statePath,
                          )
                        }
                      >
                        <HardDrive className="size-3.5" />
                      </Button>
                    )}
                    <Button
                      size="sm"
                      disabled={!serviceReady || stateBusy || !statePath.trim()}
                      onClick={() => void importState()}
                    >
                      {t("common.add")}
                    </Button>
                  </div>
                </div>
              )}

              <FileDrop
                accept=".pth"
                disabled={!serviceReady || stateBusy}
                label={t("state.upload")}
                onFile={(file) => {
                  if (file) void uploadState(file);
                }}
              />
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
