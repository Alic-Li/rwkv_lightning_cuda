package router

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"strings"
	"time"
)

type proxy struct {
	scheduler           *scheduler
	client              *http.Client
	maxBody             int64
	timeout             time.Duration
	uploadPolicy        uploadRetryPolicy
	adapterUploadPolicy uploadRetryPolicy
	auth                *adminAuth
	stateStore          *stateStore
	healthTimeout       time.Duration
	preFirstByteRetries int
	dashboardEnabled    bool
	streamHub           *statusStreamHub
	shutdownCtx         context.Context
}

func (p *proxy) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// Canonicalize path at the single entry point so double slashes, trailing slashes,
	// dot segments, or mixed case can NEVER bypass route matching or auth gates.
	cleanPath := canonicalPath(r.URL.Path)
	lowerPath := strings.ToLower(cleanPath)

	// Gateway observability routes (always public, read-only, never fall through to upstream).
	if lowerPath == "/gateway" || strings.HasPrefix(lowerPath, "/gateway/") {
		switch lowerPath {
		case "/gateway/healthz":
			p.serveGatewayHealthz(w, r)
		case "/gateway/status":
			p.serveGatewayStatus(w, r)
		case "/gateway/metrics":
			p.serveGatewayMetrics(w, r)
		case "/gateway/dashboard":
			if !p.dashboardEnabled {
				writeJSON(w, http.StatusNotFound, map[string]any{"error": "dashboard is disabled on this gateway"})
				return
			}
			p.serveGatewayDashboard(w, r)
		case "/gateway/stream":
			if !p.dashboardEnabled {
				writeJSON(w, http.StatusNotFound, map[string]any{"error": "dashboard is disabled on this gateway"})
				return
			}
			p.serveGatewayStream(w, r)
		case "/gateway/auth-info":
			if !p.dashboardEnabled {
				writeJSON(w, http.StatusNotFound, map[string]any{"error": "dashboard is disabled on this gateway"})
				return
			}
			p.serveGatewayAuthInfo(w, r)
		case "/gateway/auth/verify":
			if !p.dashboardEnabled {
				writeJSON(w, http.StatusNotFound, map[string]any{"error": "dashboard is disabled on this gateway"})
				return
			}
			p.serveGatewayAuthVerify(w, r)
		default:
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "unknown gateway route"})
		}
		return
	}

	// Admin control-plane routes (never fall through to upstream; auth checked BEFORE reading body).
	if lowerPath == "/admin" || strings.HasPrefix(lowerPath, "/admin/") {
		switch {
		case lowerPath == "/admin/models":
			p.serveAdminModels(w, r)
		case lowerPath == "/admin/models/switch":
			if r.Method != http.MethodPost {
				w.Header().Set("Allow", "POST")
				writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
				return
			}
			if !p.auth.requireAdmin(w, r) {
				return
			}
			body, _, err := readBodyLimit(r, maxAdminBodyBytes)
			if err != nil {
				writeJSON(w, bodyErrorStatus(err), map[string]any{"error": err.Error()})
				return
			}
			p.serveAdminModelSwitch(w, r, body)
		case lowerPath == "/admin/backends" || strings.HasPrefix(lowerPath, "/admin/backends/"):
			// Preserve original backend name casing while keeping normalized prefix.
			suffix := cleanPath[len("/admin/backends"):]
			p.serveAdminBackends(w, r, "/admin/backends"+suffix)
		default:
			writeJSON(w, http.StatusNotFound, map[string]any{"error": "unknown admin route"})
		}
		return
	}

	// Block direct /v1/model/load so callers cannot bypass pool draining or split-brain a pool.
	if isBlockedDirectModelLoadRoute(lowerPath) && r.Method != http.MethodOptions {
		writeJSON(w, http.StatusForbidden, map[string]any{
			"error": "direct /v1/model/load is disabled on gateway; use POST /admin/models/switch",
		})
		return
	}

	// Protect dangerous backend lifecycle endpoints BEFORE reading body; strip admin Authorization before forwarding.
	stripAuth := false
	if isProtectedServerControlRoute(lowerPath) && r.Method != http.MethodOptions {
		if !p.auth.requireAdmin(w, r) {
			return
		}
		stripAuth = true
	}

	// Check protect_adapters BEFORE reading large multipart/JSON adapter bodies.
	if lowerPath == "/v1/adapters" && (r.Method == http.MethodPost || r.Method == http.MethodDelete) && p.auth != nil && p.auth.protectAdapters {
		if !p.auth.requireAdmin(w, r) {
			return
		}
		stripAuth = true
	}

	// Aggregated /v1/models across healthy pools (falls through to passthrough if probes haven't run).
	if lowerPath == "/v1/models" && r.Method == http.MethodGet {
		if p.serveAggregatedModels(w, r) {
			return
		}
	}

	body, decompressed, err := p.readBody(r)
	if err != nil {
		http.Error(w, err.Error(), bodyErrorStatus(err))
		return
	}

	// Normalize request path and strip decompressed Content-Encoding on a shallow copy
	// so every downstream helper and broadcast sees cleanPath and plain JSON bytes.
	if r.URL.Path != cleanPath || decompressed {
		cloned := r.Clone(r.Context())
		cloned.URL.Path = cleanPath
		if decompressed {
			cloned.Header.Del("Content-Encoding")
			cloned.Header.Del("Content-Length")
		}
		r = cloned
	}

	if isSynchronizedStateRoute(lowerPath) {
		p.serveSynchronizedState(w, r, body)
		return
	}
	if lowerPath == "/v1/adapters" {
		p.serveSynchronizedAdapters(w, r, body)
		return
	}

	poolName, modelName, body := p.extractRoutingHints(r, body)
	bsz, session := batchSize(r, body)
	stateID, err := resolvedRequestStateID(r, body)
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	if stateID != "" && p.scheduler.needsStateRefresh(stateID) {
		p.refreshState(r, body)
	}
	adapterID, adapterVersion, err := requestAdapter(body)
	if err != nil {
		http.Error(w, err.Error(), 400)
		return
	}
	if adapterID != "" {
		var refresh bool
		adapterVersion, refresh = p.scheduler.resolveAdapterVersion(adapterID, adapterVersion)
		if refresh {
			p.refreshAdapters(r, body)
			adapterVersion, _ = p.scheduler.resolveAdapterVersion(adapterID, adapterVersion)
		}
		if adapterVersion != "" {
			var payload map[string]json.RawMessage
			if json.Unmarshal(body, &payload) == nil {
				payload["adapter_version"], _ = json.Marshal(adapterVersion)
				body, _ = json.Marshal(payload)
			}
		}
	}

	maxAttempts := 1 + p.preFirstByteRetries
	if maxAttempts < 1 {
		maxAttempts = 1
	}
	excluded := make(map[*backend]bool)
	var lastStatus int
	var lastErrMsg string

	for attempt := 0; attempt < maxAttempts; attempt++ {
		if r.Context().Err() != nil {
			return
		}
		b, rawRelease, routeErr := p.scheduler.acquireRoute(routeRequest{
			bsz:            bsz,
			session:        session,
			stateID:        stateID,
			adapterID:      adapterID,
			adapterVersion: adapterVersion,
			pool:           poolName,
			model:          modelName,
			exclude:        excluded,
		})
		if routeErr != nil {
			if attempt > 0 && lastStatus != 0 {
				http.Error(w, lastErrMsg, lastStatus)
				return
			}
			status := http.StatusServiceUnavailable
			var re *routeError
			if errors.As(routeErr, &re) && re.status != 0 {
				status = re.status
			}
			log.Printf("router route_unavailable path=%q pool=%q model=%q session_id=%q adapter_id=%q version=%q state_id=%q backends=%s",
				cleanPath, poolName, modelName, session, adapterID, adapterVersion, stateID, p.scheduler.routeDiagnostic(adapterID, adapterVersion, stateID))
			http.Error(w, routeErr.Error(), status)
			return
		}
		p.notifyStream()
		release := func() {
			rawRelease()
			p.notifyStream()
		}

		if adapterID != "" || stateID != "" || session != "" || poolName != "" {
			log.Printf("router route_selected backend=%q pool=%q path=%q model=%q session_id=%q adapter_id=%q version=%q state_id=%q attempt=%d",
				b.name, b.pool, cleanPath, modelName, session, adapterID, adapterVersion, stateID, attempt+1)
		}

		reqStart := time.Now()
		ctx := r.Context()
		var cancel context.CancelFunc
		if p.timeout > 0 {
			ctx, cancel = context.WithTimeout(ctx, p.timeout)
		}
		target := *b.baseURL
		target.Path = joinPath(b.baseURL.Path, cleanPath)
		target.RawQuery = r.URL.RawQuery
		upstream, err := http.NewRequestWithContext(ctx, r.Method, target.String(), bytes.NewReader(body))
		if err != nil {
			if cancel != nil {
				cancel()
			}
			release()
			http.Error(w, "invalid upstream request", http.StatusBadGateway)
			return
		}
		copyHeaders(upstream.Header, r.Header)
		upstream.Header.Del("Content-Length")
		if stripAuth {
			upstream.Header.Del("Authorization")
		}
		applyBackendPassword(upstream.Header, b.backendPassword)
		upstream.Host = b.baseURL.Host

		resp, err := p.client.Do(upstream)
		if err != nil {
			if cancel != nil {
				cancel()
			}
			// Never penalize a healthy backend when the client cancelled the request.
			if r.Context().Err() != nil {
				release()
				return
			}
			// Record failure BEFORE release() so half-open transitions back to OPEN atomically
			// without exposing a double-probe race window.
			p.scheduler.failed(b)
			release()
			p.recordGatewayRequest(b, 0, time.Since(reqStart), true, 0, 0)
			excluded[b] = true
			lastStatus = http.StatusBadGateway
			lastErrMsg = "upstream request failed"
			if attempt+1 < maxAttempts && canRetryPreFirstByte(r.Method, lowerPath) {
				log.Printf("router pre_first_byte_retry backend=%q path=%q attempt=%d error=%q", b.name, cleanPath, attempt+1, err.Error())
				continue
			}
			http.Error(w, lastErrMsg, lastStatus)
			return
		}

		// Pre-first-byte retry on transient 502/503/504 before writing anything to the client.
		if (resp.StatusCode == http.StatusBadGateway || resp.StatusCode == http.StatusServiceUnavailable || resp.StatusCode == http.StatusGatewayTimeout) &&
			attempt+1 < maxAttempts && canRetryPreFirstByte(r.Method, lowerPath) {
			_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10))
			_ = resp.Body.Close()
			if cancel != nil {
				cancel()
			}
			p.scheduler.failed(b)
			release()
			p.recordGatewayRequest(b, 0, time.Since(reqStart), true, 0, 0)
			excluded[b] = true
			lastStatus = resp.StatusCode
			lastErrMsg = http.StatusText(resp.StatusCode)
			log.Printf("router pre_first_byte_retry backend=%q path=%q attempt=%d status=%d", b.name, cleanPath, attempt+1, resp.StatusCode)
			continue
		}

		p.finishUpstreamResponse(w, r, b, resp, stateID, adapterID, adapterVersion, reqStart)
		_ = resp.Body.Close()
		if cancel != nil {
			cancel()
		}
		release()
		return
	}
}

func canRetryPreFirstByte(method, lowerPath string) bool {
	if method == http.MethodGet || method == http.MethodHead {
		return true
	}
	if method == http.MethodPost {
		return strings.Contains(lowerPath, "completion") || strings.Contains(lowerPath, "translate") || strings.Contains(lowerPath, "tokens/count")
	}
	return false
}

func (p *proxy) finishUpstreamResponse(w http.ResponseWriter, r *http.Request, b *backend, resp *http.Response, stateID, adapterID, adapterVersion string, reqStart time.Time) {
	if (stateID != "" || adapterID != "") && (resp.StatusCode == 400 || resp.StatusCode == 404) {
		// A restarted runtime can lose its temporary State/adapter store.
		errorBody, readErr := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
		if readErr == nil && bytes.Contains(errorBody, []byte("uploaded state not found")) {
			p.scheduler.stateUnavailable(stateID, b)
		}
		if readErr == nil && (bytes.Contains(errorBody, []byte("unknown adapter id")) || bytes.Contains(errorBody, []byte("unknown adapter version"))) {
			p.scheduler.adapterUnavailable(adapterID, adapterVersion, b)
		}
		copyHeaders(w.Header(), resp.Header)
		w.Header().Set("X-RWKV-Backend", b.name)
		if b.pool != "" {
			w.Header().Set("X-RWKV-Pool", b.pool)
		}
		w.WriteHeader(resp.StatusCode)
		_, _ = w.Write(errorBody)
		p.recordGatewayRequest(b, time.Since(reqStart), time.Since(reqStart), true, 0, 0)
		return
	}

	copyHeaders(w.Header(), resp.Header)
	w.Header().Set("X-RWKV-Backend", b.name)
	if b.pool != "" {
		w.Header().Set("X-RWKV-Pool", b.pool)
	}
	w.WriteHeader(resp.StatusCode)

	ttft := time.Since(reqStart)
	var destination io.Writer = w
	if strings.HasPrefix(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
		destination = flushingWriter{ResponseWriter: w}
	}
	written, copyErr := io.Copy(destination, resp.Body)
	total := time.Since(reqStart)

	if copyErr != nil && !errors.Is(copyErr, context.Canceled) {
		if r.Context().Err() == nil {
			p.scheduler.failed(b)
			p.recordGatewayRequest(b, ttft, total, true, 0, 0)
		}
		log.Printf("proxy %s: response copy: %v", b.name, copyErr)
		return
	}

	if resp.StatusCode >= 500 {
		p.scheduler.failed(b)
		p.recordGatewayRequest(b, ttft, total, true, 0, 0)
		return
	}
	p.scheduler.recordSuccess(b)
	// Lightweight byte-based fallback token estimate when backend does not report cumulative TPS counters.
	estDecode := uint64(0)
	if written > 0 && strings.Contains(strings.ToLower(r.URL.Path), "completion") {
		estDecode = uint64(written / 12)
	}
	p.recordGatewayRequest(b, ttft, total, false, 0, estDecode)
}
