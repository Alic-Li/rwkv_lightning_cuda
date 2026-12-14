import { nodeRequest } from "./http";
import type {
  OnlineRLCompletionsRequest,
  OnlineRLCompletionsResponse,
  OnlineRLConfig,
  OnlineRLPublishRequest,
  OnlineRLPublishResponse,
  OnlineRLStatus,
  OnlineRLTokenizeResponse,
} from "./types";

function withPort(path: string, port?: string) {
  const clean = port?.trim();
  return clean ? `${path}?port=${encodeURIComponent(clean)}` : path;
}

export const onlineRLApi = {
  status: (backendId: string, signal?: AbortSignal, port?: string) =>
    nodeRequest<OnlineRLStatus>(backendId, withPort("/api/v1/online-rl", port), {
      signal,
    }),

  start: (backendId: string, config: OnlineRLConfig) =>
    nodeRequest<{ ok: boolean }>(backendId, "/api/v1/online-rl/start", {
      body: config,
    }),

  stop: (backendId: string) =>
    nodeRequest<{ ok: boolean } | undefined>(
      backendId,
      "/api/v1/online-rl/stop",
      { body: {} },
    ),

  publish: (
    backendId: string,
    body: OnlineRLPublishRequest = {},
    port?: string,
  ) =>
    nodeRequest<OnlineRLPublishResponse>(
      backendId,
      withPort("/api/v1/online-rl/publish", port),
      { body },
    ),

  tokenize: (backendId: string, text: string, port?: string) =>
    nodeRequest<OnlineRLTokenizeResponse>(
      backendId,
      withPort("/api/v1/online-rl/tokenize", port),
      { body: { text } },
    ),

  completions: (
    backendId: string,
    body: OnlineRLCompletionsRequest,
    port?: string,
  ) =>
    nodeRequest<OnlineRLCompletionsResponse>(
      backendId,
      withPort("/api/v1/online-rl/completions", port),
      { body },
    ),

  logsPath: "/api/v1/online-rl/logs",
};
