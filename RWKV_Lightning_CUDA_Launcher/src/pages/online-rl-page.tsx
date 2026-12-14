import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  CheckCircle2,
  FlaskConical,
  Info,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  ScrollText,
  Send,
  Square,
  TriangleAlert,
  UploadCloud,
  Zap,
} from "lucide-react";
import { useCurrent } from "@/app/use-current";
import { CopyButton, PageHeader, PathField } from "@/components/common";
import { DeviceSelector } from "@/components/device-selector";
import { Badge, StatusDot, StatusPill } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { CheckboxField, Field, Segmented } from "@/components/ui/field";
import { Input, MonoInput, Textarea } from "@/components/ui/input";
import {
  CodeBlock,
  EmptyState,
  Metric,
  Notice,
  Progress,
  Separator,
} from "@/components/ui/primitives";
import { Select } from "@/components/ui/select";
import {
  applyDevice,
  deviceSelection,
  onlineRLDefaultOutput,
  onlineRLDefaultPort,
} from "@/lib/api/launcher";
import { onlineRLApi } from "@/lib/api/online-rl";
import {
  MISS_TARGETS,
  type DeviceSelection,
  type OnlineRLCompletionsResponse,
  type OnlineRLConfig,
  type OnlineRLGemmMode,
  type OnlineRLMethod,
  type OnlineRLPublishResponse,
  type OnlineRLRole,
} from "@/lib/api/types";
import { formatBytes, formatCount, formatNumber } from "@/lib/format";
import { useI18n } from "@/lib/i18n";
import {
  buildOnlineRLCliCommand,
  compactPolicyVersion,
  onlineRLButtonState,
  onlineRLCacheHitRate,
  onlineRLPendingSteps,
  onlineRLPublishPending,
  parseOnlineRLHealth,
  summarizeLogprobs,
} from "@/lib/online-rl";
import { useAction } from "@/lib/use-action";
import { cn } from "@/lib/utils";
import { hasCapability } from "@/stores/backends";
import {
  resetOnlineRLParameters,
  useOnlineRLForm,
  useOnlineRLFormEntry,
} from "@/stores/forms";
import { useNodeBusy, useNodes } from "@/stores/nodes";
import { toast, useLogDock } from "@/stores/ui";

const DEFAULT_PORTS = new Set(["8848", "8849", "8850"]);
const DEFAULT_OUTPUTS = new Set([
  "./online-rl-output/miss",
  "./online-rl-output/state",
  "./online-rl-output/nora",
]);

function binaryNameFor(method: OnlineRLMethod) {
  switch (method) {
    case "state":
      return "rwkv_state_tune_server";
    case "nora":
      return "rwkv_nora_tune_server";
    default:
      return "rwkv_miss_tune_server";
  }
}

function parseIntInput(raw: string, fallback: number) {
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) ? n : fallback;
}

function parseFloatInput(raw: string, fallback: number) {
  const n = Number.parseFloat(raw);
  return Number.isFinite(n) ? n : fallback;
}

export function OnlineRLPage() {
  const { t } = useI18n();
  const { backendId, backend, hasAgent, onlineRL } = useCurrent();
  const nodeBusy = useNodeBusy(backendId);
  const { config, devices } = useOnlineRLFormEntry(backendId);
  const setField = useOnlineRLForm((s) => s.set);
  const setDeviceSelection = useOnlineRLForm((s) => s.setDevices);
  const seedForm = useOnlineRLForm((s) => s.seed);
  const run = useAction();

  const set = useCallback(
    (patch: Partial<OnlineRLConfig>) => setField(backendId, patch),
    [backendId, setField],
  );
  const setDevices = useCallback(
    (selection: DeviceSelection) => setDeviceSelection(backendId, selection),
    [backendId, setDeviceSelection],
  );

  // Seed once from a managed or previously configured server on this node.
  useEffect(() => {
    if (!backendId || !onlineRL?.config?.model) return;
    seedForm(backendId, {
      config: onlineRL.config,
      devices: deviceSelection(
        onlineRL.visible_devices ? onlineRL.visible_devices : undefined,
      ),
    });
  }, [backendId, onlineRL, seedForm]);

  // Publish state
  const [publishSave, setPublishSave] = useState(false);
  const [publishCheckpoint, setPublishCheckpoint] = useState(false);
  const [publishing, setPublishing] = useState(false);
  const [lastPublish, setLastPublish] =
    useState<OnlineRLPublishResponse | null>(null);
  const [probing, setProbing] = useState(false);

  // Rollout debugger state
  const [prompt, setPrompt] = useState("");
  const [temperature, setTemperature] = useState(1.0);
  const [rolloutMaxTokens, setRolloutMaxTokens] = useState(128);
  const [seedInput, setSeedInput] = useState("");
  const [policyVersionInput, setPolicyVersionInput] = useState("");
  const [useCache, setUseCache] = useState(true);
  const [tokenizing, setTokenizing] = useState(false);
  const [rollingOut, setRollingOut] = useState(false);
  const [tokenPreview, setTokenPreview] = useState<number[] | null>(null);
  const [rolloutResult, setRolloutResult] =
    useState<OnlineRLCompletionsResponse | null>(null);

  // Reset per-node transient responses when switching nodes.
  useEffect(() => {
    setLastPublish(null);
    setTokenPreview(null);
    setRolloutResult(null);
  }, [backendId]);

  const hostDialog = hasCapability(backend, "host_dialog");
  const supportsMiss =
    onlineRL?.miss_available ?? hasCapability(backend, "online_rl_miss");
  const supportsState =
    onlineRL?.state_available ?? hasCapability(backend, "online_rl_state");
  const supportsNora =
    onlineRL?.nora_available ?? hasCapability(backend, "online_rl_nora");
  const anySupported = supportsMiss || supportsState || supportsNora;
  const methodSupported =
    config.method === "state"
      ? supportsState
      : config.method === "nora"
        ? supportsNora
        : supportsMiss;

  const health = useMemo(
    () => parseOnlineRLHealth(onlineRL?.health),
    [onlineRL?.health],
  );
  const isReady = onlineRL?.status === "ready" || Boolean(health);
  const managed = Boolean(onlineRL?.managed);
  const running = Boolean(onlineRL?.running);
  const isExternal = isReady && !managed;
  const activePort = managed
    ? onlineRL?.config?.port || onlineRLDefaultPort(config.method)
    : config.port.trim() || onlineRLDefaultPort(config.method);
  const baseUrl =
    isReady && onlineRL?.base_url
      ? onlineRL.base_url
      : `http://127.0.0.1:${activePort}`;

  const portNum = Number.parseInt(config.port.trim(), 10);
  const portValid = Number.isInteger(portNum) && portNum >= 1 && portNum <= 65535;
  const usesColdInit =
    config.method !== "state" &&
    !config.adapter.trim() &&
    !config.resume.trim();
  const numbersValid =
    config.ctx >= 1 &&
    config.chunk >= 1 &&
    config.chunk <= config.ctx &&
    config.max_batch >= 1 &&
    config.max_batch <= 128 &&
    config.micro_bsz >= 1 &&
    config.micro_bsz <= config.max_batch &&
    config.max_tokens >= 1 &&
    config.keep_versions >= 1 &&
    config.keep_versions <= 32 &&
    config.max_policy_lag >= 0 &&
    config.max_policy_lag <= 30 &&
    (!usesColdInit ||
      (config.rank >= 1 && config.rank <= 1024 && config.alpha >= 0));
  const noraAlphaValid =
    !usesColdInit ||
    config.method !== "nora" ||
    config.alpha === config.rank;

  const modelTrim = config.model.trim();
  const modelIsPth = /\.pth$/i.test(modelTrim);

  const startBlocker = !backendId
    ? t("onlineRL.needNode")
    : !hasAgent
      ? t("onlineRL.needAgent")
      : !methodSupported
        ? t("onlineRL.needCapability")
        : !modelTrim
          ? t("onlineRL.needModel")
          : !modelIsPth
            ? t("onlineRL.needPth")
            : !config.output.trim()
              ? t("onlineRL.needOutput")
              : !portValid
                ? t("onlineRL.needPort")
                : !noraAlphaValid
                  ? t("onlineRL.needNoraAlpha")
                  : !numbersValid
                    ? t("onlineRL.needNumbers")
                    : nodeBusy
                      ? t("onlineRL.busy")
                      : "";

  const controls = onlineRLButtonState({
    reachableAgent: Boolean(backend?.reachable) && hasAgent,
    busy: nodeBusy,
    managed,
    running,
    canStart: startBlocker === "",
  });

  const deviceLabel =
    onlineRL?.visible_devices ||
    (devices.mode === "explicit" ? devices.value : "") ||
    t("common.auto");

  const statusTone =
    onlineRL?.status === "starting" || onlineRL?.status === "stopping"
      ? "warn"
      : isReady
        ? "ok"
        : onlineRL?.status === "error"
          ? "bad"
          : "idle";

  const statusText =
    onlineRL?.status === "starting"
      ? t("onlineRL.statusStarting")
      : onlineRL?.status === "stopping"
        ? t("onlineRL.statusStopping")
        : isExternal
          ? t("onlineRL.statusExternal")
          : isReady
            ? t("onlineRL.statusReady", { device: deviceLabel })
            : onlineRL?.status === "error"
              ? `${t("onlineRL.statusError")}${onlineRL.error ? `: ${onlineRL.error}` : ""}`
              : t("onlineRL.statusIdle");

  const switchMethod = (method: OnlineRLMethod) => {
    if (method === config.method) return;
    const patch: Partial<OnlineRLConfig> = { method };
    if (!config.port.trim() || DEFAULT_PORTS.has(config.port.trim())) {
      patch.port = onlineRLDefaultPort(method);
    }
    if (!config.output.trim() || DEFAULT_OUTPUTS.has(config.output.trim())) {
      patch.output = onlineRLDefaultOutput(method);
    }
    if (method === "nora") {
      patch.alpha = config.rank;
    }
    set(patch);
  };

  const handleStart = () => {
    if (!backendId) return;
    void run(
      () =>
        useNodes
          .getState()
          .startOnlineRL(backendId, applyDevice(config, devices)),
      t("onlineRL.started"),
    );
  };

  const handleStop = () => {
    if (!backendId) return;
    void run(
      () => useNodes.getState().stopOnlineRL(backendId),
      t("onlineRL.stopped"),
    );
  };

  const handleProbe = async () => {
    if (!backendId || !hasAgent) return;
    setProbing(true);
    try {
      await useNodes
        .getState()
        .refreshOnlineRL(backendId, managed ? undefined : activePort);
    } catch (error) {
      toast.error(
        t("toast.failed", {
          error: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      setProbing(false);
    }
  };

  const handlePublish = async () => {
    if (!backendId || !isReady) return;
    setPublishing(true);
    try {
      const result = await onlineRLApi.publish(
        backendId,
        { save: publishSave, checkpoint: publishCheckpoint },
        managed ? undefined : activePort,
      );
      setLastPublish(result);
      toast.success(
        t("onlineRL.publishSuccess", {
          version: result.policy_version,
          step: result.step,
        }),
      );
      await useNodes
        .getState()
        .refreshOnlineRL(backendId, managed ? undefined : activePort)
        .catch(() => undefined);
    } catch (error) {
      toast.error(
        t("toast.failed", {
          error: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      setPublishing(false);
    }
  };

  const handleTokenize = async () => {
    if (!backendId || !isReady || !prompt) return;
    setTokenizing(true);
    try {
      const res = await onlineRLApi.tokenize(
        backendId,
        prompt,
        managed ? undefined : activePort,
      );
      setTokenPreview(res.tokens ?? []);
    } catch (error) {
      toast.error(
        t("toast.failed", {
          error: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      setTokenizing(false);
    }
  };

  const handleRollout = async () => {
    if (!backendId || !isReady || !prompt) return;
    setRollingOut(true);
    try {
      const portArg = managed ? undefined : activePort;
      const tok = await onlineRLApi.tokenize(backendId, prompt, portArg);
      const tokens = tok.tokens ?? [];
      setTokenPreview(tokens);
      const parsedSeed = seedInput.trim()
        ? Number.parseInt(seedInput.trim(), 10)
        : undefined;
      const versionArg = policyVersionInput.trim();
      const res = await onlineRLApi.completions(
        backendId,
        {
          prompts: [tokens],
          max_tokens: Math.max(1, rolloutMaxTokens),
          temperature: Math.max(0.01, temperature),
          use_cache: useCache,
          ...(parsedSeed !== undefined && Number.isFinite(parsedSeed)
            ? { seed: parsedSeed }
            : {}),
          ...(versionArg ? { policy_version: versionArg } : {}),
        },
        portArg,
      );
      setRolloutResult(res);
      void useNodes
        .getState()
        .refreshOnlineRL(backendId, portArg)
        .catch(() => undefined);
    } catch (error) {
      toast.error(
        t("toast.failed", {
          error: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      setRollingOut(false);
    }
  };

  // Targets chip helpers
  const activeTargets = useMemo(() => {
    const raw = config.targets.trim();
    if (!raw || raw.toLowerCase() === "all") return new Set<string>(["all"]);
    return new Set(
      raw
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean),
    );
  }, [config.targets]);

  const toggleTarget = (target: string) => {
    if (target === "all") {
      set({ targets: "all" });
      return;
    }
    const next = new Set(activeTargets);
    next.delete("all");
    if (next.has(target)) next.delete(target);
    else next.add(target);
    if (next.size === 0 || next.size === MISS_TARGETS.length) {
      set({ targets: "all" });
    } else {
      set({ targets: [...next].join(",") });
    }
  };

  const pendingSteps = onlineRLPendingSteps(health);
  const publishPending = onlineRLPublishPending(health);
  const hitRate = onlineRLCacheHitRate(health?.cache);
  const cacheMemTotal =
    health?.cache?.memory_limit_bytes ||
    (health?.cache ? health.cache.ram_bytes + health.cache.vram_bytes : 0);
  const isLearnerOnly = health?.role === "learner";
  const firstCompletion = rolloutResult?.completions?.[0];
  const lpSummary = useMemo(
    () => summarizeLogprobs(firstCompletion?.logprobs),
    [firstCompletion?.logprobs],
  );
  const cliSnippet = useMemo(
    () => buildOnlineRLCliCommand(baseUrl, config.method),
    [baseUrl, config.method],
  );

  return (
    <div className="max-w-[1220px] px-6 pt-5.5 pb-10">
      <PageHeader
        eyebrow={backend?.name}
        title={t("onlineRL.title")}
        description={t("onlineRL.subtitle")}
        actions={
          <div className="flex items-center gap-2">
            <Badge variant="mono">{baseUrl}</Badge>
            <CopyButton text={baseUrl} />
            {hasAgent && (
              <Button
                size="xs"
                variant="outline"
                disabled={probing}
                onClick={() => void handleProbe()}
              >
                <RefreshCw
                  className={cn("size-3", probing && "animate-spin")}
                />
                {t("onlineRL.probePort")}
              </Button>
            )}
          </div>
        }
      />

      {hasAgent && !anySupported && (
        <Notice
          tone="warning"
          className="mt-4"
          icon={<TriangleAlert className="size-3.5" />}
        >
          {t("onlineRL.unsupported")}
        </Notice>
      )}
      {hasAgent && anySupported && !methodSupported && (
        <Notice
          tone="warning"
          className="mt-3"
          icon={<TriangleAlert className="size-3.5" />}
        >
          {t("onlineRL.methodUnsupported", {
            binary: binaryNameFor(config.method),
          })}
        </Notice>
      )}
      {isExternal && (
        <Notice
          tone="info"
          className="mt-3"
          icon={<Info className="size-3.5" />}
        >
          {t("onlineRL.externalHint")}
        </Notice>
      )}

      {/* Control Strip */}
      <div className="mt-5 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-border bg-card px-3 py-2.5 shadow-flat">
        <Segmented<OnlineRLMethod>
          size="sm"
          value={config.method}
          disabled={managed}
          onChange={switchMethod}
          options={[
            { value: "miss", label: t("onlineRL.methodMiss") },
            { value: "state", label: t("onlineRL.methodState") },
            { value: "nora", label: t("onlineRL.methodNora") },
          ]}
        />
        <span className="flex min-w-0 flex-1 items-center gap-2 text-[12px] text-muted-foreground">
          <StatusDot
            tone={statusTone}
            pulse={
              onlineRL?.status === "starting" || onlineRL?.status === "stopping"
            }
          />
          <span
            className="truncate"
            title={startBlocker || onlineRL?.error || undefined}
          >
            {managed || isReady
              ? statusText
              : startBlocker
                ? t("onlineRL.cannotStart", { reason: startBlocker })
                : statusText}
          </span>
        </span>
        <div className="flex items-center gap-1.5">
          <Button
            size="sm"
            variant="ghost"
            onClick={() => useLogDock.getState().show("online_rl")}
          >
            <ScrollText className="size-3.5" />
            {t("onlineRL.logs")}
          </Button>
          {managed ? (
            <Button
              size="sm"
              disabled={controls.stopDisabled}
              onClick={handleStop}
            >
              <Square className="size-3.5" />
              {t("onlineRL.stop")}
            </Button>
          ) : (
            <Button
              variant="default"
              size="sm"
              disabled={controls.startDisabled}
              title={startBlocker || undefined}
              onClick={handleStart}
            >
              <Play className="size-3.5" />
              {t("onlineRL.start")}
            </Button>
          )}
        </div>
      </div>

      {/* Main Two-Column Grid */}
      <div className="mt-3.5 grid items-start gap-3.5 lg:grid-cols-[minmax(0,1.08fr)_minmax(0,1fr)]">
        {/* Left: Server Configuration */}
        <Card>
          <CardHeader className="justify-between">
            <CardTitle>{t("onlineRL.configTitle")}</CardTitle>
            <Button
              size="xs"
              variant="ghost"
              disabled={managed}
              onClick={() => resetOnlineRLParameters(backendId)}
            >
              <RotateCcw className="size-3" />
              {t("common.reset")}
            </Button>
          </CardHeader>
          <CardContent className="grid gap-4 py-4">
            {/* Section 1: Files */}
            <div className="grid gap-3">
              <h3 className="text-[12.5px] font-semibold">
                {t("onlineRL.sectionFiles")}
              </h3>
              <PathField
                label={t("onlineRL.baseModel")}
                value={config.model}
                onChange={(model) => set({ model })}
                placeholder="/models/rwkv7-g1.pth"
                backendId={backendId}
                hostDialog={hostDialog}
              />
              <div className="grid gap-3 sm:grid-cols-2">
                <PathField
                  label={t("onlineRL.output")}
                  value={config.output}
                  onChange={(output) => set({ output })}
                  placeholder={onlineRLDefaultOutput(config.method)}
                  backendId={backendId}
                  hostDialog={hostDialog}
                />
                <PathField
                  label={t("onlineRL.vocab")}
                  value={config.vocab}
                  onChange={(vocab) => set({ vocab })}
                  placeholder="./rwkv_vocab_v20230424.txt"
                  backendId={backendId}
                  hostDialog={hostDialog}
                />
              </div>

              <details className="rounded-lg border border-border bg-background/50 px-3 py-2">
                <summary className="cursor-pointer text-xs font-medium text-muted-foreground select-none hover:text-foreground">
                  {t("onlineRL.coldStart")}
                </summary>
                <div className="mt-3 grid gap-3">
                  {config.method !== "state" && (
                    <PathField
                      label={t("onlineRL.adapter")}
                      value={config.adapter}
                      onChange={(adapter) => set({ adapter })}
                      placeholder={t("common.optional")}
                      backendId={backendId}
                      hostDialog={hostDialog}
                    />
                  )}
                  <PathField
                    label={t("onlineRL.state")}
                    value={config.state}
                    onChange={(state) => set({ state })}
                    placeholder={t("common.optional")}
                    backendId={backendId}
                    hostDialog={hostDialog}
                  />
                  <PathField
                    label={t("onlineRL.resume")}
                    value={config.resume}
                    onChange={(resume) => set({ resume })}
                    placeholder={t("common.optional")}
                    backendId={backendId}
                    hostDialog={hostDialog}
                  />
                </div>
              </details>
            </div>

            <Separator />

            {/* Section 2: Role, Precision & Cache */}
            <div className="grid gap-3">
              <h3 className="text-[12.5px] font-semibold">
                {t("onlineRL.sectionRuntime")}
              </h3>
              <div className="grid gap-3 sm:grid-cols-2">
                <DeviceSelector
                  label={t("onlineRL.device")}
                  selection={devices}
                  onChange={setDevices}
                />
                <Field label={t("onlineRL.port")}>
                  <MonoInput
                    value={config.port}
                    disabled={managed}
                    placeholder={onlineRLDefaultPort(config.method)}
                    onChange={(e) => set({ port: e.target.value })}
                  />
                </Field>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <Field label={t("onlineRL.role")}>
                  <Select
                    value={config.role}
                    disabled={managed}
                    onChange={(e) =>
                      set({ role: e.target.value as OnlineRLRole })
                    }
                  >
                    <option value="colocated">
                      {t("onlineRL.roleColocated")}
                    </option>
                    <option value="actor">{t("onlineRL.roleActor")}</option>
                    <option value="learner">{t("onlineRL.roleLearner")}</option>
                  </Select>
                </Field>
                <Field label={t("onlineRL.gemmMode")}>
                  <Select
                    value={config.gemm_mode}
                    disabled={managed}
                    onChange={(e) =>
                      set({ gemm_mode: e.target.value as OnlineRLGemmMode })
                    }
                  >
                    <option value="bf16">{t("onlineRL.gemmBf16")}</option>
                    <option value="auto">{t("onlineRL.gemmAuto")}</option>
                    <option value="strict">{t("onlineRL.gemmStrict")}</option>
                  </Select>
                </Field>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                <Field
                  label={t("onlineRL.prefixCacheCapacity")}
                  hint={t("onlineRL.prefixCacheHint")}
                >
                  <MonoInput
                    value={config.prefix_cache_capacity}
                    disabled={managed}
                    placeholder="vram:0G,ram:2G"
                    onChange={(e) =>
                      set({ prefix_cache_capacity: e.target.value })
                    }
                  />
                </Field>
                <Field label={t("onlineRL.maxPolicyLag")}>
                  <Input
                    type="number"
                    min={0}
                    max={30}
                    step={1}
                    disabled={managed}
                    value={config.max_policy_lag}
                    onChange={(e) =>
                      set({
                        max_policy_lag: parseIntInput(e.target.value, 0),
                      })
                    }
                  />
                </Field>
              </div>
              <CheckboxField
                label={t("onlineRL.continuousBatching")}
                hint={t("onlineRL.continuousBatchingHint")}
                checked={config.continuous_batching}
                disabled={managed}
                onChange={(e) =>
                  set({ continuous_batching: e.target.checked })
                }
              />
            </div>

            <Separator />

            {/* Section 3: Sequence, Batching & Versions */}
            <div className="grid gap-3">
              <h3 className="text-[12.5px] font-semibold">
                {t("onlineRL.sectionSequence")}
              </h3>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                <Field label={t("onlineRL.ctx")}>
                  <Input
                    type="number"
                    min={1}
                    step={64}
                    disabled={managed}
                    value={config.ctx}
                    onChange={(e) =>
                      set({ ctx: parseIntInput(e.target.value, config.ctx) })
                    }
                  />
                </Field>
                <Field label={t("onlineRL.chunk")}>
                  <Input
                    type="number"
                    min={1}
                    max={config.ctx}
                    step={16}
                    disabled={managed}
                    value={config.chunk}
                    onChange={(e) =>
                      set({
                        chunk: parseIntInput(e.target.value, config.chunk),
                      })
                    }
                  />
                </Field>
                <Field label={t("onlineRL.maxBatch")}>
                  <Input
                    type="number"
                    min={1}
                    max={128}
                    step={1}
                    disabled={managed}
                    value={config.max_batch}
                    onChange={(e) =>
                      set({
                        max_batch: parseIntInput(
                          e.target.value,
                          config.max_batch,
                        ),
                      })
                    }
                  />
                </Field>
                <Field label={t("onlineRL.microBsz")}>
                  <Input
                    type="number"
                    min={1}
                    max={config.max_batch}
                    step={1}
                    disabled={managed}
                    value={config.micro_bsz}
                    onChange={(e) =>
                      set({
                        micro_bsz: parseIntInput(
                          e.target.value,
                          config.micro_bsz,
                        ),
                      })
                    }
                  />
                </Field>
                <Field label={t("onlineRL.maxTokens")}>
                  <Input
                    type="number"
                    min={1}
                    step={64}
                    disabled={managed}
                    value={config.max_tokens}
                    onChange={(e) =>
                      set({
                        max_tokens: parseIntInput(
                          e.target.value,
                          config.max_tokens,
                        ),
                      })
                    }
                  />
                </Field>
                <Field label={t("onlineRL.keepVersions")}>
                  <Input
                    type="number"
                    min={1}
                    max={32}
                    step={1}
                    disabled={managed}
                    value={config.keep_versions}
                    onChange={(e) =>
                      set({
                        keep_versions: parseIntInput(
                          e.target.value,
                          config.keep_versions,
                        ),
                      })
                    }
                  />
                </Field>
              </div>
            </div>

            {/* Section 4: MiSS / NoRA Adapter Init */}
            {config.method !== "state" && (
              <>
                <Separator />
                <div className="grid gap-3">
                  <h3 className="text-[12.5px] font-semibold">
                    {t("onlineRL.sectionAdapter")}
                  </h3>
                  {!usesColdInit ? (
                    <p className="text-xs text-muted-foreground">
                      {t("onlineRL.adapterSkippedHint")}
                    </p>
                  ) : (
                    <>
                      <div className="grid gap-3 sm:grid-cols-2">
                        <Field label={t("onlineRL.rank")}>
                          <Input
                            type="number"
                            min={1}
                            max={1024}
                            step={1}
                            disabled={managed}
                            value={config.rank}
                            onChange={(e) => {
                              const rank = parseIntInput(
                                e.target.value,
                                config.rank,
                              );
                              set(
                                config.method === "nora"
                                  ? { rank, alpha: rank }
                                  : { rank },
                              );
                            }}
                          />
                        </Field>
                        <Field
                          label={t("onlineRL.alpha")}
                          hint={
                            config.method === "nora"
                              ? t("onlineRL.noraAlphaHint")
                              : undefined
                          }
                        >
                          <Input
                            type="number"
                            min={0}
                            step="any"
                            disabled={managed || config.method === "nora"}
                            value={
                              config.method === "nora"
                                ? config.rank
                                : config.alpha
                            }
                            onChange={(e) =>
                              set({
                                alpha: parseFloatInput(
                                  e.target.value,
                                  config.alpha,
                                ),
                              })
                            }
                          />
                        </Field>
                      </div>
                      <Field label={t("onlineRL.targets")}>
                        <div className="flex flex-wrap gap-1.5">
                          <button
                            type="button"
                            disabled={managed}
                            onClick={() => toggleTarget("all")}
                            className={cn(
                              "rounded-md border px-2 py-1 text-[11.5px] font-medium transition-colors disabled:opacity-50",
                              activeTargets.has("all")
                                ? "border-foreground bg-foreground text-background"
                                : "border-border bg-background text-muted-foreground hover:bg-muted",
                            )}
                          >
                            {t("onlineRL.targetsAll")}
                          </button>
                          {MISS_TARGETS.map((target) => {
                            const selected =
                              !activeTargets.has("all") &&
                              activeTargets.has(target);
                            return (
                              <button
                                key={target}
                                type="button"
                                disabled={managed}
                                onClick={() => toggleTarget(target)}
                                className={cn(
                                  "rounded-md border px-2 py-1 font-mono text-[11px] transition-colors disabled:opacity-50",
                                  selected
                                    ? "border-foreground bg-foreground text-background"
                                    : "border-border bg-background text-muted-foreground hover:bg-muted",
                                )}
                              >
                                {target.replace(/\.weight$/, "")}
                              </button>
                            );
                          })}
                        </div>
                      </Field>
                    </>
                  )}
                </div>
              </>
            )}
          </CardContent>
        </Card>

        {/* Right Column: Live Telemetry + Policy Publish + Rollout Debugger */}
        <div className="grid gap-3.5">
          {/* Card 1: Telemetry & Publish */}
          <Card>
            <CardHeader className="justify-between">
              <div className="flex items-center gap-2">
                <Activity className="size-4 text-muted-foreground" />
                <CardTitle>{t("onlineRL.telemetryTitle")}</CardTitle>
              </div>
              {health && (
                <div className="flex flex-wrap items-center gap-1.5">
                  <Badge variant="mono">{health.mode}</Badge>
                  <Badge variant="outline">{health.role}</Badge>
                  <Badge variant="mono">{health.gemm_mode}</Badge>
                  {health.continuous_batching && (
                    <Badge variant="info">CB</Badge>
                  )}
                </div>
              )}
            </CardHeader>
            <CardContent className="grid gap-4 py-4">
              {!health ? (
                <div className="grid gap-3">
                  <EmptyState
                    icon={<Zap className="size-7" />}
                    title={t("onlineRL.telemetryEmptyTitle")}
                    body={t("onlineRL.telemetryEmptyBody")}
                    className="py-8"
                  />
                  <div className="grid gap-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-muted-foreground">
                        {t("onlineRL.pythonSnippet")}
                      </span>
                      <CopyButton text={cliSnippet} />
                    </div>
                    <CodeBlock>{cliSnippet}</CodeBlock>
                  </div>
                </div>
              ) : (
                <>
                  {/* KPI Strip */}
                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                    <Metric
                      label={t("onlineRL.policyVersion")}
                      value={
                        <span
                          className="block truncate text-[14px]"
                          title={health.policy_version}
                        >
                          {compactPolicyVersion(health.policy_version)}
                        </span>
                      }
                    />
                    <Metric
                      label={t("onlineRL.learnerStep")}
                      value={formatCount(health.step)}
                    />
                    <Metric
                      label={t("onlineRL.publishedStep")}
                      value={formatCount(health.published_step)}
                    />
                    <Metric
                      label={t("onlineRL.reference")}
                      value={
                        <span
                          className="block truncate text-[14px]"
                          title={health.reference_version}
                        >
                          {compactPolicyVersion(health.reference_version)}
                        </span>
                      }
                    />
                  </div>

                  {/* Sync indicator + Publish action */}
                  <div className="grid gap-2.5 rounded-lg border border-border bg-background p-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold">
                        {t("onlineRL.publishTitle")}
                      </span>
                      {publishPending ? (
                        <StatusPill
                          tone="warn"
                          label={t("onlineRL.publishPending", {
                            steps: pendingSteps,
                          })}
                        />
                      ) : (
                        <StatusPill
                          tone="ok"
                          label={t("onlineRL.publishSynced")}
                        />
                      )}
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-3.5">
                        <CheckboxField
                          label={t("onlineRL.publishSave")}
                          checked={publishSave}
                          onChange={(e) => setPublishSave(e.target.checked)}
                        />
                        <CheckboxField
                          label={t("onlineRL.publishCheckpoint")}
                          checked={publishCheckpoint}
                          onChange={(e) =>
                            setPublishCheckpoint(e.target.checked)
                          }
                        />
                      </div>
                      <Button
                        size="sm"
                        variant="default"
                        disabled={publishing || !isReady}
                        onClick={() => void handlePublish()}
                      >
                        {publishing ? (
                          <Loader2 className="size-3.5 animate-spin" />
                        ) : (
                          <UploadCloud className="size-3.5" />
                        )}
                        {publishing
                          ? t("onlineRL.publishing")
                          : t("onlineRL.publishAction")}
                      </Button>
                    </div>
                    {lastPublish && (
                      <div className="grid gap-1.5 rounded-md border border-border bg-card px-2.5 py-2 text-xs">
                        <div className="flex items-center gap-1.5 font-medium text-success">
                          <CheckCircle2 className="size-3.5" />
                          {t("onlineRL.publishSuccess", {
                            version: lastPublish.policy_version,
                            step: lastPublish.step,
                          })}
                        </div>
                        {lastPublish.directory && (
                          <div className="flex items-center justify-between gap-2 font-mono text-[11px] text-muted-foreground">
                            <span className="truncate">
                              {t("onlineRL.publishSavedDir")}:{" "}
                              {lastPublish.directory}
                            </span>
                            <CopyButton text={lastPublish.directory} />
                          </div>
                        )}
                        {lastPublish.checkpoint && (
                          <div className="flex items-center justify-between gap-2 font-mono text-[11px] text-muted-foreground">
                            <span className="truncate">
                              {t("onlineRL.publishCheckpointDir")}:{" "}
                              {lastPublish.checkpoint}
                            </span>
                            <CopyButton text={lastPublish.checkpoint} />
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* Prefix Cache Telemetry */}
                  {health.cache && (
                    <div className="grid gap-2.5 rounded-lg border border-border bg-background p-3">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold">
                          {t("onlineRL.cacheTitle")}
                        </span>
                        <Badge variant="mono">
                          {t("onlineRL.cacheHitRate")}:{" "}
                          {hitRate === null ? "—" : `${hitRate.toFixed(1)}%`}
                        </Badge>
                      </div>
                      {cacheMemTotal > 0 && (
                        <div className="grid gap-1">
                          <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                            <span>{t("onlineRL.cacheMemory")}</span>
                            <span className="font-mono tabular-nums">
                              {formatBytes(health.cache.used_bytes)} /{" "}
                              {formatBytes(cacheMemTotal)}
                            </span>
                          </div>
                          <Progress
                            value={health.cache.used_bytes}
                            max={cacheMemTotal}
                            tone="primary"
                          />
                        </div>
                      )}
                      <div className="grid grid-cols-2 gap-2 text-[11.5px] sm:grid-cols-3">
                        <div>
                          <div className="text-muted-foreground">
                            {t("onlineRL.cachePrefixes")}
                          </div>
                          <div className="font-mono font-medium tabular-nums">
                            {health.cache.cached_prefixes} /{" "}
                            {health.cache.effective_capacity ||
                              health.cache.capacity}
                          </div>
                        </div>
                        <div>
                          <div className="text-muted-foreground">
                            {t("onlineRL.cacheHitsMisses")}
                          </div>
                          <div className="font-mono font-medium tabular-nums">
                            {formatCount(health.cache.hits)} /{" "}
                            {formatCount(health.cache.misses)}
                          </div>
                        </div>
                        <div>
                          <div className="text-muted-foreground">
                            {t("onlineRL.cacheEvictions")}
                          </div>
                          <div className="font-mono font-medium tabular-nums">
                            {formatCount(health.cache.evictions)} /{" "}
                            {formatCount(health.cache.retired_prefixes)}
                          </div>
                        </div>
                      </div>
                      {health.reference_cache_enabled && (
                        <div className="flex items-center justify-between border-t border-border pt-2 text-[11px] text-muted-foreground">
                          <span>{t("onlineRL.refCache")}</span>
                          <span className="font-mono tabular-nums">
                            {health.reference_cached_prefixes} prefixes ·{" "}
                            {formatBytes(health.reference_cache_bytes)}
                          </span>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Retained Policy Versions */}
                  <div className="grid gap-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold">
                        {t("onlineRL.policiesTitle")}
                      </span>
                      <span className="font-mono text-[11px] text-muted-foreground">
                        ctx {health.ctx} · chunk {health.chunk} · batch{" "}
                        {health.max_batch}
                      </span>
                    </div>
                    {health.policies.length === 0 ? (
                      <p className="text-xs text-muted-foreground">
                        {t("onlineRL.policiesEmpty")}
                      </p>
                    ) : (
                      <div className="overflow-hidden rounded-lg border border-border">
                        <table className="w-full text-left text-xs">
                          <thead className="border-b border-border bg-muted/50 text-[11px] text-muted-foreground">
                            <tr>
                              <th className="px-2.5 py-1.5 font-medium">
                                {t("onlineRL.policyColVersion")}
                              </th>
                              <th className="px-2.5 py-1.5 font-medium">
                                {t("onlineRL.policyColStep")}
                              </th>
                              <th className="px-2.5 py-1.5 font-medium">
                                {t("onlineRL.policyColCache")}
                              </th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-border font-mono text-[11.5px]">
                            {health.policies.map((p) => (
                              <tr key={p.version}>
                                <td
                                  className="px-2.5 py-1.5 font-semibold"
                                  title={p.version}
                                >
                                  {compactPolicyVersion(p.version)}
                                </td>
                                <td className="px-2.5 py-1.5 tabular-nums">
                                  {p.step}
                                </td>
                                <td className="px-2.5 py-1.5 text-muted-foreground tabular-nums">
                                  {p.cache_enabled
                                    ? `${p.cached_prefixes} · ${formatBytes(p.cache_bytes)}`
                                    : "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>

                  {/* Python Snippet */}
                  <div className="grid gap-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-muted-foreground">
                        {t("onlineRL.pythonSnippet")}
                      </span>
                      <CopyButton text={cliSnippet} />
                    </div>
                    <CodeBlock>{cliSnippet}</CodeBlock>
                  </div>
                </>
              )}
            </CardContent>
          </Card>

          {/* Card 2: Interactive Rollout Debugger */}
          <Card>
            <CardHeader className="justify-between">
              <div className="flex items-center gap-2">
                <FlaskConical className="size-4 text-muted-foreground" />
                <CardTitle>{t("onlineRL.rolloutTitle")}</CardTitle>
              </div>
              {rolloutResult && (
                <Badge variant="mono" title={rolloutResult.policy_version}>
                  {compactPolicyVersion(rolloutResult.policy_version)} · #
                  {rolloutResult.step} · {rolloutResult.seconds.toFixed(2)}s
                </Badge>
              )}
            </CardHeader>
            <CardContent className="grid gap-3 py-4">
              <p className="text-xs text-muted-foreground">
                {t("onlineRL.rolloutHint")}
              </p>

              {!isReady ? (
                <Notice tone="info" icon={<Info className="size-3.5" />}>
                  {t("onlineRL.rolloutOffline")}
                </Notice>
              ) : isLearnerOnly ? (
                <Notice tone="warning" icon={<TriangleAlert className="size-3.5" />}>
                  {t("onlineRL.rolloutLearnerOnly")}
                </Notice>
              ) : null}

              <Field label={t("onlineRL.rolloutPrompt")}>
                <Textarea
                  rows={3}
                  value={prompt}
                  placeholder={t("onlineRL.rolloutPromptPlaceholder")}
                  onChange={(e) => setPrompt(e.target.value)}
                />
              </Field>

              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <Field label={t("onlineRL.rolloutTemperature")}>
                  <Input
                    type="number"
                    min={0.01}
                    max={100}
                    step={0.1}
                    value={temperature}
                    onChange={(e) =>
                      setTemperature(parseFloatInput(e.target.value, 1.0))
                    }
                  />
                </Field>
                <Field label={t("onlineRL.rolloutMaxTokens")}>
                  <Input
                    type="number"
                    min={1}
                    max={4096}
                    step={16}
                    value={rolloutMaxTokens}
                    onChange={(e) =>
                      setRolloutMaxTokens(parseIntInput(e.target.value, 128))
                    }
                  />
                </Field>
                <Field label={t("onlineRL.rolloutSeed")}>
                  <MonoInput
                    value={seedInput}
                    placeholder="42"
                    onChange={(e) => setSeedInput(e.target.value)}
                  />
                </Field>
                <Field label={t("onlineRL.rolloutPolicyVersion")}>
                  <MonoInput
                    value={policyVersionInput}
                    placeholder={
                      health ? String(health.policy_version) : "latest"
                    }
                    onChange={(e) => setPolicyVersionInput(e.target.value)}
                  />
                </Field>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <CheckboxField
                  label={t("onlineRL.rolloutUseCache")}
                  checked={useCache}
                  onChange={(e) => setUseCache(e.target.checked)}
                />
                <div className="flex items-center gap-1.5">
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={!isReady || !prompt || tokenizing || rollingOut}
                    onClick={() => void handleTokenize()}
                  >
                    {tokenizing && <Loader2 className="size-3.5 animate-spin" />}
                    {t("onlineRL.rolloutTokenize")}
                  </Button>
                  <Button
                    size="sm"
                    variant="default"
                    disabled={
                      !isReady ||
                      isLearnerOnly ||
                      !prompt ||
                      rollingOut ||
                      tokenizing
                    }
                    onClick={() => void handleRollout()}
                  >
                    {rollingOut ? (
                      <Loader2 className="size-3.5 animate-spin" />
                    ) : (
                      <Send className="size-3.5" />
                    )}
                    {rollingOut
                      ? t("onlineRL.rolloutRunning")
                      : t("onlineRL.rolloutRun")}
                  </Button>
                </div>
              </div>

              {tokenPreview && (
                <div className="grid gap-1">
                  <span className="text-[11px] font-medium text-muted-foreground">
                    {t("onlineRL.rolloutTokensPreview", {
                      count: tokenPreview.length,
                    })}
                  </span>
                  <CodeBlock className="max-h-20">
                    [{tokenPreview.slice(0, 64).join(", ")}
                    {tokenPreview.length > 64 ? ", …" : ""}]
                  </CodeBlock>
                </div>
              )}

              {firstCompletion && rolloutResult && (
                <div className="grid gap-2 rounded-lg border border-border bg-background p-3">
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="text-xs font-semibold">
                      {t("onlineRL.rolloutResult")}
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge variant="outline">
                        {firstCompletion.finish_reason}
                      </Badge>
                      <Badge variant="mono">
                        gen {firstCompletion.tokens.length} tok
                      </Badge>
                      {(firstCompletion.cached_prompt_tokens ?? 0) > 0 && (
                        <Badge variant="success">
                          cache {firstCompletion.cached_prompt_tokens}
                        </Badge>
                      )}
                      {rolloutResult.seconds > 0 && (
                        <Badge variant="mono">
                          {(
                            (rolloutResult.generated_tokens ??
                              firstCompletion.tokens.length) /
                            rolloutResult.seconds
                          ).toFixed(1)}{" "}
                          tok/s
                        </Badge>
                      )}
                    </div>
                  </div>
                  <CodeBlock className="max-h-56 text-foreground">
                    {firstCompletion.text || "—"}
                  </CodeBlock>
                  {lpSummary && (
                    <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted-foreground">
                      <span className="font-medium">
                        {t("onlineRL.rolloutLogprobs")}:
                      </span>
                      <span className="font-mono">
                        mean {formatNumber(lpSummary.mean, 4)}
                      </span>
                      <span className="font-mono">
                        min {formatNumber(lpSummary.min, 4)}
                      </span>
                      <span className="font-mono">
                        sum {formatNumber(lpSummary.sum, 2)}
                      </span>
                    </div>
                  )}
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
