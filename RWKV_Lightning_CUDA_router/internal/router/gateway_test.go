package router

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type mockNode struct {
	mu              sync.Mutex
	server          *httptest.Server
	loadedModel     string
	availableModels []string
	dynamicLoading  bool
	expectedPass    string
	failLoad        bool
	failInferCode   int
	inferDelay      time.Duration
	lastHeaders     http.Header
	lastBody        []byte
	inferCalls      atomic.Int32
	loadCalls       atomic.Int32
	adapterCalls    atomic.Int32
	promptTokens    uint64
	cachedTokens    uint64
	genTokens       uint64
	cacheHits       uint64
	cacheMisses     uint64
	cacheUsed       uint64
	cacheCap        uint64
	queuedReqs      uint64
	freeVRAM        uint64
	totalVRAM       uint64
}

func newMockNode(loaded string, available []string, dynamic bool) *mockNode {
	n := &mockNode{
		loadedModel:     loaded,
		availableModels: append([]string(nil), available...),
		dynamicLoading:  dynamic,
		cacheCap:        1956,
		freeVRAM:        25 << 30,
		totalVRAM:       64 << 30,
	}
	n.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		n.mu.Lock()
		n.lastHeaders = r.Header.Clone()
		n.lastBody = append([]byte(nil), body...)
		pass := n.expectedPass
		n.mu.Unlock()

		if pass != "" && r.Header.Get("Authorization") != "Bearer "+pass {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = io.WriteString(w, `{"error":"unauthorized"}`)
			return
		}

		switch r.URL.Path {
		case "/v1/server/status":
			n.mu.Lock()
			resp := map[string]any{
				"status":          "running",
				"dynamic_loading": n.dynamicLoading,
				"model": map[string]any{
					"id":     n.loadedModel,
					"loaded": n.loadedModel != "",
				},
				"active_requests": []any{},
				"prefill_queue": map[string]any{
					"hard_max_bsz":     139,
					"dynamic_max_bsz":  136,
					"reserved_bsz":     2,
					"available_bsz":    134,
					"queued_requests":  n.queuedReqs,
					"free_vram_bytes":  n.freeVRAM,
					"total_vram_bytes": n.totalVRAM,
				},
				"prefix_cache": map[string]any{
					"hits":           n.cacheHits,
					"misses":         n.cacheMisses,
					"evictions":      0,
					"used_slots":     n.cacheUsed,
					"capacity_slots": n.cacheCap,
				},
				"throughput": map[string]any{
					"prompt_tokens":        n.promptTokens,
					"cached_prompt_tokens": n.cachedTokens,
					"generated_tokens":     n.genTokens,
					"prefill_ms":           100.0,
					"decode_ms":            200.0,
				},
			}
			n.mu.Unlock()
			writeJSON(w, http.StatusOK, resp)
			return
		case "/v1/models":
			n.mu.Lock()
			data := []map[string]any{}
			if len(n.availableModels) > 0 {
				for _, id := range n.availableModels {
					st := "available"
					if id == n.loadedModel {
						st = "loaded"
					}
					data = append(data, map[string]any{"id": id, "object": "model", "status": st})
				}
			} else if n.loadedModel != "" {
				data = append(data, map[string]any{"id": n.loadedModel, "object": "model", "status": "loaded"})
			}
			resp := map[string]any{
				"object": "list",
				"data":   data,
			}
			if n.dynamicLoading {
				resp["loaded"] = n.loadedModel
				resp["available"] = n.availableModels
			}
			n.mu.Unlock()
			writeJSON(w, http.StatusOK, resp)
			return
		case "/v1/model/load":
			n.loadCalls.Add(1)
			var req struct {
				Model string `json:"model"`
			}
			_ = json.Unmarshal(body, &req)
			n.mu.Lock()
			shouldFail := n.failLoad
			if !shouldFail {
				n.loadedModel = req.Model
			}
			n.mu.Unlock()
			if shouldFail {
				writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "load failed"})
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{"object": "model", "id": req.Model, "loaded": true})
			return
		case "/v1/adapters":
			n.adapterCalls.Add(1)
			if r.Method == http.MethodGet {
				writeJSON(w, http.StatusOK, map[string]any{"data": []any{}, "gpu_hits": 12, "gpu_misses": 3, "gpu_bytes": 1024})
				return
			}
			if r.Method == http.MethodPost {
				writeJSON(w, http.StatusOK, map[string]any{"adapter_id": "test-adp", "version": "v1"})
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{"deleted": true})
			return
		case "/v1/server/stop":
			writeJSON(w, http.StatusOK, map[string]any{"stopped": true})
			return
		default:
			n.inferCalls.Add(1)
			n.mu.Lock()
			delay := n.inferDelay
			failCode := n.failInferCode
			model := n.loadedModel
			n.mu.Unlock()
			if delay > 0 {
				select {
				case <-r.Context().Done():
					return
				case <-time.After(delay):
				}
			}
			if failCode > 0 {
				w.WriteHeader(failCode)
				_, _ = io.WriteString(w, `{"error":"injected failure"}`)
				return
			}
			writeJSON(w, http.StatusOK, map[string]any{"model": model, "choices": []any{}})
		}
	}))
	return n
}

func (n *mockNode) close() { n.server.Close() }

func intPtr(v int) *int { return &v }

func TestGatewayAdminAuthAndPublicAccess(t *testing.T) {
	node := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	defer node.close()
	node.expectedPass = "backend-secret"

	adminSecret := "super-admin-token"
	hash := sha256.Sum256([]byte(adminSecret))
	cfg := config{
		Listen:           "127.0.0.1:0",
		AdminKeySHA256:   hex.EncodeToString(hash[:]),
		ProtectAdapters:  false,
		HealthIntervalMS: intPtr(0),
		Pools: []poolConfig{{
			Name:            "mi250",
			Host:            "10.0.0.10",
			Switchable:      "auto",
			BackendPassword: "backend-secret",
		}},
		Backends: []backendConfig{{Name: "mi250-0", Pool: "mi250", URL: node.server.URL}},
	}
	p, err := newGatewayProxy(cfg, node.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// 1. Inference and read-only endpoints require NO key, and backend_password is injected automatically.
	for _, path := range []string{"/gateway/healthz", "/gateway/status", "/gateway/metrics", "/gateway/dashboard", "/admin/models", "/admin/backends", "/v1/models"} {
		rec := httptest.NewRecorder()
		p.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("GET %s without key got %d: %s", path, rec.Code, rec.Body.String())
		}
	}
	inferRec := httptest.NewRecorder()
	p.ServeHTTP(inferRec, httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-a","contents":["hi"]}`)))
	if inferRec.Code != http.StatusOK {
		t.Fatalf("inference without key got %d: %s", inferRec.Code, inferRec.Body.String())
	}

	// 2. protect_adapters=false allows POST /v1/adapters without key.
	adpRec := httptest.NewRecorder()
	p.ServeHTTP(adpRec, httptest.NewRequest(http.MethodPost, "/v1/adapters", strings.NewReader(`{"adapter_id":"test-adp","path":"/tmp/a.pth"}`)))
	if adpRec.Code != http.StatusOK {
		t.Fatalf("POST /v1/adapters with protect_adapters=false got %d: %s", adpRec.Code, adpRec.Body.String())
	}

	// 3. Control-plane mutations reject missing or invalid admin key.
	for _, tc := range []struct {
		method, path, body string
	}{
		{http.MethodPost, "/admin/models/switch", `{"pool":"mi250","model":"model-b"}`},
		{http.MethodPost, "/admin/backends/mi250-0/drain", ``},
		{http.MethodPost, "/v1/server/stop", `{}`},
	} {
		rec := httptest.NewRecorder()
		p.ServeHTTP(rec, httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body)))
		if rec.Code != http.StatusUnauthorized {
			t.Fatalf("%s %s without key got %d, want 401", tc.method, tc.path, rec.Code)
		}
		badRec := httptest.NewRecorder()
		badReq := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
		badReq.Header.Set("X-Admin-Key", "wrong-key")
		p.ServeHTTP(badRec, badReq)
		if badRec.Code != http.StatusUnauthorized {
			t.Fatalf("%s %s wrong key got %d, want 401", tc.method, tc.path, badRec.Code)
		}
	}

	// 4. Valid X-Admin-Key succeeds and is NOT leaked to backend (backend receives backend_password).
	okRec := httptest.NewRecorder()
	okReq := httptest.NewRequest(http.MethodPost, "/v1/server/stop", strings.NewReader(`{}`))
	okReq.Header.Set("X-Admin-Key", adminSecret)
	p.ServeHTTP(okRec, okReq)
	if okRec.Code != http.StatusOK {
		t.Fatalf("POST /v1/server/stop with X-Admin-Key got %d: %s", okRec.Code, okRec.Body.String())
	}
	node.mu.Lock()
	leakedAdmin := node.lastHeaders.Get("X-Admin-Key")
	gotAuth := node.lastHeaders.Get("Authorization")
	node.mu.Unlock()
	if leakedAdmin != "" {
		t.Fatalf("X-Admin-Key leaked to backend: %q", leakedAdmin)
	}
	if gotAuth != "Bearer backend-secret" {
		t.Fatalf("backend did not receive pool backend_password, got %q", gotAuth)
	}

	// 5. protect_adapters=true requires admin key on POST /v1/adapters.
	p.auth.protectAdapters = true
	denyAdp := httptest.NewRecorder()
	p.ServeHTTP(denyAdp, httptest.NewRequest(http.MethodPost, "/v1/adapters", strings.NewReader(`{"adapter_id":"test-adp","path":"/tmp/a.pth"}`)))
	if denyAdp.Code != http.StatusUnauthorized {
		t.Fatalf("POST /v1/adapters with protect_adapters=true got %d, want 401", denyAdp.Code)
	}
	allowAdp := httptest.NewRecorder()
	allowReq := httptest.NewRequest(http.MethodPost, "/v1/adapters", strings.NewReader(`{"adapter_id":"test-adp","path":"/tmp/a.pth"}`))
	allowReq.Header.Set("Authorization", "Bearer "+adminSecret)
	p.ServeHTTP(allowAdp, allowReq)
	if allowAdp.Code != http.StatusOK {
		t.Fatalf("POST /v1/adapters with Bearer admin key got %d: %s", allowAdp.Code, allowAdp.Body.String())
	}
}

func TestHeterogeneousPoolRoutingAndAntiMisroute(t *testing.T) {
	mi0 := newMockNode("model-mi250", []string{"model-mi250", "model-alt"}, true)
	mi1 := newMockNode("model-mi250", []string{"model-mi250", "model-alt"}, true)
	rtx := newMockNode("model-4090", nil, false)
	defer mi0.close()
	defer mi1.close()
	defer rtx.close()

	cfg := config{
		Listen:           "127.0.0.1:0",
		AdminKey:         "adm",
		DefaultPool:      "mi250",
		ModelRoutingMode: "prefer_exact",
		HealthIntervalMS: intPtr(0),
		Pools: []poolConfig{
			{Name: "mi250", Host: "10.0.0.10", Switchable: "auto", Optional: false, DefaultWeight: 2},
			{Name: "4090", Host: "10.0.0.20", Switchable: "false", Optional: true, DefaultWeight: 1},
		},
		Backends: []backendConfig{
			{Name: "mi250-0", Pool: "mi250", URL: mi0.server.URL},
			{Name: "mi250-1", Pool: "mi250", URL: mi1.server.URL},
			{Name: "4090-0", Pool: "4090", URL: rtx.server.URL},
		},
	}
	p, err := newGatewayProxy(cfg, mi0.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// 1. Model-aware routing: model-4090 -> 4090 pool, model-mi250 -> mi250 pool.
	rec4090 := httptest.NewRecorder()
	p.ServeHTTP(rec4090, httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-4090","contents":["hi"]}`)))
	if rec4090.Code != http.StatusOK || rec4090.Header().Get("X-RWKV-Pool") != "4090" {
		t.Fatalf("model-4090 routed to pool=%q status=%d", rec4090.Header().Get("X-RWKV-Pool"), rec4090.Code)
	}

	recMI := httptest.NewRecorder()
	p.ServeHTTP(recMI, httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-mi250","contents":["hi"]}`)))
	if recMI.Code != http.StatusOK || recMI.Header().Get("X-RWKV-Pool") != "mi250" {
		t.Fatalf("model-mi250 routed to pool=%q status=%d", recMI.Header().Get("X-RWKV-Pool"), recMI.Code)
	}

	// 2. Explicit pool pinning via "<pool>/<model>" rewrites model cleanly before forwarding.
	recPrefix := httptest.NewRecorder()
	p.ServeHTTP(recPrefix, httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"4090/model-4090","pool":"4090","contents":["hi"]}`)))
	if recPrefix.Code != http.StatusOK || recPrefix.Header().Get("X-RWKV-Pool") != "4090" {
		t.Fatalf("explicit pool/model got %d pool=%q", recPrefix.Code, recPrefix.Header().Get("X-RWKV-Pool"))
	}
	rtx.mu.Lock()
	var forwarded map[string]any
	_ = json.Unmarshal(rtx.lastBody, &forwarded)
	rtx.mu.Unlock()
	if forwarded["model"] != "model-4090" || forwarded["pool"] != nil {
		t.Fatalf("upstream payload not cleaned: %v", forwarded)
	}

	// 3. GET /v1/models aggregates both pools.
	modelsRec := httptest.NewRecorder()
	p.ServeHTTP(modelsRec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if modelsRec.Code != http.StatusOK || !strings.Contains(modelsRec.Body.String(), "model-mi250") || !strings.Contains(modelsRec.Body.String(), "model-4090") {
		t.Fatalf("aggregated /v1/models missing models: %d %s", modelsRec.Code, modelsRec.Body.String())
	}

	// 4. Anti-cross-model misrouting: drain 4090 -> request for model-4090 MUST return 503, NEVER hit mi250!
	miBefore := mi0.inferCalls.Load() + mi1.inferCalls.Load()
	_, _ = p.scheduler.setBackendDrained("4090-0", true)
	recNoMisroute := httptest.NewRecorder()
	p.ServeHTTP(recNoMisroute, httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-4090","contents":["hi"]}`)))
	if recNoMisroute.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 when model-4090 pool is drained, got %d (pool=%q)", recNoMisroute.Code, recNoMisroute.Header().Get("X-RWKV-Pool"))
	}
	if mi0.inferCalls.Load()+mi1.inferCalls.Load() != miBefore {
		t.Fatalf("request for model-4090 leaked onto mi250 pool!")
	}

	// 5. Offline optional 4090 pool is automatically skipped during /v1/adapters broadcast.
	_, _ = p.scheduler.setBackendDrained("4090-0", false)
	rtx.close()
	p.probeAll(context.Background(), time.Second)
	adpRec := httptest.NewRecorder()
	p.ServeHTTP(adpRec, httptest.NewRequest(http.MethodPost, "/v1/adapters", strings.NewReader(`{"adapter_id":"test-adp","path":"/tmp/a.pth"}`)))
	if adpRec.Code != http.StatusOK {
		t.Fatalf("POST /v1/adapters should skip offline optional 4090 pool, got %d: %s", adpRec.Code, adpRec.Body.String())
	}
}

func TestStatePersistenceAcrossRestarts(t *testing.T) {
	mi0 := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	miExtra := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	rtx := newMockNode("model-4090", nil, false)
	defer mi0.close()
	defer miExtra.close()
	defer rtx.close()

	dir := t.TempDir()
	stateFile := filepath.Join(dir, "state.json")

	baseCfg := config{
		Listen:           "127.0.0.1:0",
		AdminKey:         "adm",
		StateFile:        stateFile,
		HealthIntervalMS: intPtr(0),
		Pools: []poolConfig{
			{Name: "mi250", Host: "10.0.0.10", Switchable: "auto"},
			{Name: "4090", Host: "10.0.0.20", Switchable: "false", Optional: true},
		},
		Backends: []backendConfig{
			{Name: "mi250-0", Pool: "mi250", URL: mi0.server.URL},
			{Name: "4090-0", Pool: "4090", URL: rtx.server.URL},
		},
	}

	p1, err := newGatewayProxy(baseCfg, mi0.server.Client())
	if err != nil {
		t.Fatalf("p1 init: %v", err)
	}
	p1.probeAll(context.Background(), time.Second)

	// Add mi250-extra, remove 4090-0, drain mi250-0.
	addReq := httptest.NewRequest(http.MethodPost, "/admin/backends", strings.NewReader(`{"name":"mi250-extra","pool":"mi250","url":"`+miExtra.server.URL+`"}`))
	addReq.Header.Set("X-Admin-Key", "adm")
	addRec := httptest.NewRecorder()
	p1.ServeHTTP(addRec, addReq)
	if addRec.Code != http.StatusCreated {
		t.Fatalf("add backend got %d: %s", addRec.Code, addRec.Body.String())
	}

	delReq := httptest.NewRequest(http.MethodDelete, "/admin/backends/4090-0", nil)
	delReq.Header.Set("X-Admin-Key", "adm")
	delRec := httptest.NewRecorder()
	p1.ServeHTTP(delRec, delReq)
	if delRec.Code != http.StatusOK {
		t.Fatalf("delete backend got %d: %s", delRec.Code, delRec.Body.String())
	}

	drainReq := httptest.NewRequest(http.MethodPost, "/admin/backends/mi250-0/drain", nil)
	drainReq.Header.Set("X-Admin-Key", "adm")
	drainRec := httptest.NewRecorder()
	p1.ServeHTTP(drainRec, drainReq)
	if drainRec.Code != http.StatusOK {
		t.Fatalf("drain backend got %d: %s", drainRec.Code, drainRec.Body.String())
	}

	// Ensure no leftover temp files exist in dir (atomic rename verified).
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 || entries[0].Name() != "state.json" {
		t.Fatalf("unexpected files in state dir: %v", entries)
	}

	// Simulate restart: recreate proxy from untouched baseCfg + state.json.
	p2, err := newGatewayProxy(baseCfg, mi0.server.Client())
	if err != nil {
		t.Fatalf("p2 restart init: %v", err)
	}
	if p2.scheduler.backendByName("4090-0") != nil {
		t.Fatal("removed backend 4090-0 reappeared after restart")
	}
	if p2.scheduler.backendByName("mi250-extra") == nil {
		t.Fatal("dynamically added backend mi250-extra missing after restart")
	}
	if !p2.scheduler.backendByName("mi250-0").drained {
		t.Fatal("drained state of mi250-0 lost after restart")
	}
}

func TestScopedPoolModelSwitchPreflightAndRollback(t *testing.T) {
	mi0 := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	mi1 := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	rtx := newMockNode("model-4090", nil, false)
	defer mi0.close()
	defer mi1.close()
	defer rtx.close()

	cfg := config{
		Listen:           "127.0.0.1:0",
		AdminKey:         "adm",
		HealthIntervalMS: intPtr(0),
		Pools: []poolConfig{
			{Name: "mi250", Host: "10.0.0.10", Switchable: "auto"},
			{Name: "4090", Host: "10.0.0.20", Switchable: "false", Optional: true},
		},
		Backends: []backendConfig{
			{Name: "mi250-0", Pool: "mi250", URL: mi0.server.URL},
			{Name: "mi250-1", Pool: "mi250", URL: mi1.server.URL},
			{Name: "4090-0", Pool: "4090", URL: rtx.server.URL},
		},
	}
	p, err := newGatewayProxy(cfg, mi0.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// 1. Preflight rejects non-switchable 4090 pool with 409.
	req4090 := httptest.NewRequest(http.MethodPost, "/admin/models/switch", strings.NewReader(`{"pool":"4090","model":"model-b"}`))
	req4090.Header.Set("X-Admin-Key", "adm")
	rec4090 := httptest.NewRecorder()
	p.ServeHTTP(rec4090, req4090)
	if rec4090.Code != http.StatusConflict || !strings.Contains(rec4090.Body.String(), "not_switchable") {
		t.Fatalf("expected 409 not_switchable for 4090, got %d: %s", rec4090.Code, rec4090.Body.String())
	}

	// 2. Preflight rejects missing model on mi250 with 409.
	reqMissing := httptest.NewRequest(http.MethodPost, "/admin/models/switch", strings.NewReader(`{"pool":"mi250","model":"does-not-exist"}`))
	reqMissing.Header.Set("X-Admin-Key", "adm")
	recMissing := httptest.NewRecorder()
	p.ServeHTTP(recMissing, reqMissing)
	if recMissing.Code != http.StatusConflict || !strings.Contains(recMissing.Body.String(), "model_not_found") {
		t.Fatalf("expected 409 model_not_found, got %d: %s", recMissing.Code, recMissing.Body.String())
	}

	// 3. Seed sticky sessions on both mi250 and 4090, start an inflight request on mi250,
	// and verify 4090 keeps serving while mi250 drains & switches to model-b!
	mi0.mu.Lock()
	mi0.inferDelay = 120 * time.Millisecond
	mi0.mu.Unlock()
	mi1.mu.Lock()
	mi1.inferDelay = 120 * time.Millisecond
	mi1.mu.Unlock()

	p.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-4090","session_id":"sess-4090","contents":["hi"]}`)))

	var inflightWG sync.WaitGroup
	inflightWG.Add(1)
	go func() {
		defer inflightWG.Done()
		p.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-a","session_id":"sess-mi250","contents":["hi"]}`)))
	}()
	time.Sleep(25 * time.Millisecond)

	var switchWG sync.WaitGroup
	switchRec := httptest.NewRecorder()
	switchWG.Add(1)
	go func() {
		defer switchWG.Done()
		swReq := httptest.NewRequest(http.MethodPost, "/admin/models/switch", strings.NewReader(`{"pool":"mi250","model":"model-b","drain_timeout_seconds":5}`))
		swReq.Header.Set("X-Admin-Key", "adm")
		p.ServeHTTP(switchRec, swReq)
	}()

	// While mi250 is draining/switching, 4090 must continue serving with 200 OK!
	time.Sleep(25 * time.Millisecond)
	rtxDuring := httptest.NewRecorder()
	p.ServeHTTP(rtxDuring, httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-4090","session_id":"sess-4090","contents":["hi"]}`)))
	if rtxDuring.Code != http.StatusOK {
		t.Fatalf("4090 interrupted while mi250 was switching: status=%d body=%s", rtxDuring.Code, rtxDuring.Body.String())
	}

	inflightWG.Wait()
	switchWG.Wait()
	if switchRec.Code != http.StatusOK {
		t.Fatalf("mi250 switch to model-b failed: %d %s", switchRec.Code, switchRec.Body.String())
	}
	if mi0.loadCalls.Load() != 1 || mi1.loadCalls.Load() != 1 || rtx.loadCalls.Load() != 0 {
		t.Fatalf("unexpected load calls: mi0=%d mi1=%d rtx=%d", mi0.loadCalls.Load(), mi1.loadCalls.Load(), rtx.loadCalls.Load())
	}
	// Only mi250 session should have been cleared; 4090 session must remain intact.
	p.scheduler.mu.Lock()
	_, hasMISess := p.scheduler.sessions["sess-mi250"]
	_, has4090Sess := p.scheduler.sessions["sess-4090"]
	p.scheduler.mu.Unlock()
	if hasMISess || !has4090Sess {
		t.Fatalf("session cleanup wrong after pool switch: hasMI=%v has4090=%v", hasMISess, has4090Sess)
	}

	// 4. Partial switch failure triggers automatic rollback to model-b.
	mi1.mu.Lock()
	mi1.failLoad = true
	mi1.mu.Unlock()
	rbReq := httptest.NewRequest(http.MethodPost, "/admin/models/switch", strings.NewReader(`{"pool":"mi250","model":"model-a"}`))
	rbReq.Header.Set("X-Admin-Key", "adm")
	rbRec := httptest.NewRecorder()
	p.ServeHTTP(rbRec, rbReq)
	if rbRec.Code != http.StatusBadGateway || !strings.Contains(rbRec.Body.String(), `"rolled_back":true`) {
		t.Fatalf("expected 502 with rollback, got %d: %s", rbRec.Code, rbRec.Body.String())
	}
	mi0.mu.Lock()
	mi0Model := mi0.loadedModel
	mi0.mu.Unlock()
	if mi0Model != "model-b" {
		t.Fatalf("mi0 did not roll back to model-b, got %q", mi0Model)
	}
}

func TestCircuitBreakerRetryAndCancelImmunity(t *testing.T) {
	bad := newMockNode("model-a", nil, false)
	good := newMockNode("model-a", nil, false)
	defer bad.close()
	defer good.close()

	bad.failInferCode = http.StatusServiceUnavailable

	cfg := config{
		Listen:                    "127.0.0.1:0",
		FailureCooldownSeconds:    1,
		CircuitFailureThreshold:   2,
		CircuitMaxCooldownSeconds: 4,
		PreFirstByteRetries:       intPtr(2),
		HealthIntervalMS:          intPtr(0),
		SessionTTLSeconds:         60,
		SessionMaxEntries:         2,
		Backends: []backendConfig{
			{Name: "node-bad", URL: bad.server.URL, Weight: 1},
			{Name: "node-good", URL: good.server.URL, Weight: 1},
		},
	}
	p, err := newGatewayProxy(cfg, good.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// 1. Pre-first-byte retry transparently fails over from bad (503) to good (200).
	rec := httptest.NewRecorder()
	p.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-a","contents":["hi"]}`)))
	if rec.Code != http.StatusOK || rec.Header().Get("X-RWKV-Backend") != "node-good" {
		t.Fatalf("pre-first-byte retry failed: code=%d backend=%q", rec.Code, rec.Header().Get("X-RWKV-Backend"))
	}

	// 2. Second failure trips circuit breaker to OPEN on node-bad.
	badNode := p.scheduler.backendByName("node-bad")
	p.scheduler.failed(badNode)
	p.scheduler.mu.Lock()
	st := badNode.circuitState
	p.scheduler.mu.Unlock()
	if st != circuitOpen {
		t.Fatalf("expected node-bad circuit OPEN, got %q", st)
	}

	// 3. Client context cancel must NOT count as backend failure.
	goodNode := p.scheduler.backendByName("node-good")
	good.mu.Lock()
	good.inferDelay = 150 * time.Millisecond
	good.mu.Unlock()
	cancelCtx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(25 * time.Millisecond)
		cancel()
	}()
	p.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/batch/completions", bytes.NewReader([]byte(`{"model":"model-a","contents":["hi"]}`))).WithContext(cancelCtx))
	p.scheduler.mu.Lock()
	goodFails := goodNode.consecutiveFailures
	goodState := goodNode.circuitState
	p.scheduler.mu.Unlock()
	if goodFails != 0 || goodState != circuitClosed {
		t.Fatalf("client cancel penalized healthy backend: fails=%d state=%q", goodFails, goodState)
	}

	// 4. Session LRU cap (SessionMaxEntries=2) bounds memory.
	good.mu.Lock()
	good.inferDelay = 0
	good.mu.Unlock()
	for _, sid := range []string{"s1", "s2", "s3"} {
		p.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/batch/completions", strings.NewReader(`{"model":"model-a","session_id":"`+sid+`","contents":["hi"]}`)))
		time.Sleep(2 * time.Millisecond)
	}
	p.scheduler.mu.Lock()
	sessCount := len(p.scheduler.sessions)
	_, hasS1 := p.scheduler.sessions["s1"]
	p.scheduler.mu.Unlock()
	if sessCount != 2 || hasS1 {
		t.Fatalf("session LRU cap failed: count=%d hasS1=%v", sessCount, hasS1)
	}
}

func TestObservabilityHealthzStatusMetricsDashboard(t *testing.T) {
	mi := newMockNode("model-mi250", []string{"model-mi250"}, true)
	rtx := newMockNode("model-4090", nil, false)
	defer mi.close()

	cfg := config{
		Listen:           "127.0.0.1:0",
		HealthIntervalMS: intPtr(0),
		Pools: []poolConfig{
			{Name: "mi250", Host: "10.0.0.10", Switchable: "auto", Optional: false},
			{Name: "4090", Host: "10.0.0.20", Switchable: "false", Optional: true},
		},
		Backends: []backendConfig{
			{Name: "mi250-0", Pool: "mi250", URL: mi.server.URL},
			{Name: "4090-0", Pool: "4090", URL: rtx.server.URL},
		},
	}
	p, err := newGatewayProxy(cfg, mi.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}

	// First probe baseline, then advance counters and probe again after 100ms to compute exact delta TPS & cache ratios.
	mi.mu.Lock()
	mi.promptTokens = 1000
	mi.cachedTokens = 600
	mi.genTokens = 200
	mi.cacheHits = 6
	mi.cacheMisses = 4
	mi.cacheUsed = 120
	mi.mu.Unlock()
	p.probeAll(context.Background(), time.Second)

	time.Sleep(100 * time.Millisecond)
	mi.mu.Lock()
	mi.promptTokens = 3000 // +2000 prompt, +1500 cached => +500 compute prefill tokens
	mi.cachedTokens = 2100
	mi.genTokens = 700 // +500 decode tokens
	mi.cacheHits = 14  // +8 hits
	mi.cacheMisses = 6 // +2 misses => 80% req hit ratio
	mi.mu.Unlock()

	// Shut down optional 4090 pool completely: healthz must STAY 200!
	rtx.close()
	p.probeAll(context.Background(), time.Second)

	hzRec := httptest.NewRecorder()
	p.ServeHTTP(hzRec, httptest.NewRequest(http.MethodGet, "/gateway/healthz", nil))
	if hzRec.Code != http.StatusOK || !strings.Contains(hzRec.Body.String(), "offline_optional") {
		t.Fatalf("optional pool down should keep healthz 200 with offline_optional, got %d: %s", hzRec.Code, hzRec.Body.String())
	}

	// Verify /gateway/status JSON contains accurate TPS & Prefix Cache ratios.
	stRec := httptest.NewRecorder()
	p.ServeHTTP(stRec, httptest.NewRequest(http.MethodGet, "/gateway/status", nil))
	if stRec.Code != http.StatusOK {
		t.Fatalf("/gateway/status got %d", stRec.Code)
	}
	var stBody struct {
		Cluster struct {
			GlobalPrefillTPS  float64            `json:"global_prefill_tps"`
			GlobalDecodeTPS   float64            `json:"global_decode_tps"`
			GlobalPrefixCache prefixCacheMetrics `json:"global_prefix_cache"`
		} `json:"cluster"`
		Pools []poolStatusSnapshot `json:"pools"`
	}
	if err := json.Unmarshal(stRec.Body.Bytes(), &stBody); err != nil {
		t.Fatalf("parse status: %v", err)
	}
	if stBody.Cluster.GlobalPrefillTPS <= 0 || stBody.Cluster.GlobalDecodeTPS <= 0 {
		t.Fatalf("expected positive global TPS, got prefill=%v decode=%v", stBody.Cluster.GlobalPrefillTPS, stBody.Cluster.GlobalDecodeTPS)
	}
	if stBody.Cluster.GlobalPrefixCache.TokenHitRatio < 0.65 || stBody.Cluster.GlobalPrefixCache.ReqHitRatio < 0.65 {
		t.Fatalf("unexpected prefix cache hit ratios: %+v", stBody.Cluster.GlobalPrefixCache)
	}
	if len(stBody.Pools) != 2 {
		t.Fatalf("expected 2 pools, got %d", len(stBody.Pools))
	}

	// Verify /gateway/metrics Prometheus output.
	mRec := httptest.NewRecorder()
	p.ServeHTTP(mRec, httptest.NewRequest(http.MethodGet, "/gateway/metrics", nil))
	mText := mRec.Body.String()
	for _, needle := range []string{
		`rwkv_gw_global_tps{phase="prefill"}`,
		`rwkv_gw_global_tps{phase="decode"}`,
		`rwkv_gw_pool_up{pool="mi250"`,
		`rwkv_gw_pool_up{pool="4090"`,
		`rwkv_gw_backend_prefix_cache_hit_ratio{pool="mi250"`,
		`rwkv_gw_backend_vram_bytes{pool="mi250"`,
	} {
		if !strings.Contains(mText, needle) {
			t.Fatalf("/gateway/metrics missing %q", needle)
		}
	}

	// Verify /gateway/dashboard returns self-contained HTML without external CDN links.
	dRec := httptest.NewRecorder()
	p.ServeHTTP(dRec, httptest.NewRequest(http.MethodGet, "/gateway/dashboard", nil))
	if dRec.Code != http.StatusOK || !strings.Contains(dRec.Header().Get("Content-Type"), "text/html") {
		t.Fatalf("/gateway/dashboard got %d ct=%q", dRec.Code, dRec.Header().Get("Content-Type"))
	}
	if strings.Contains(dRec.Body.String(), "https://") || strings.Contains(dRec.Body.String(), "http://") {
		t.Fatal("dashboard HTML must not depend on external CDN URLs")
	}

	// If primary required pool mi250 also goes down, healthz MUST return 503.
	mi.close()
	p.probeAll(context.Background(), time.Second)
	p.probeAll(context.Background(), time.Second)
	p.probeAll(context.Background(), time.Second)
	hzDown := httptest.NewRecorder()
	p.ServeHTTP(hzDown, httptest.NewRequest(http.MethodGet, "/gateway/healthz", nil))
	if hzDown.Code != http.StatusServiceUnavailable {
		t.Fatalf("required pool down must return 503, got %d: %s", hzDown.Code, hzDown.Body.String())
	}
}

func gzipBytes(t *testing.T, raw []byte) []byte {
	t.Helper()
	var buf bytes.Buffer
	gz := gzip.NewWriter(&buf)
	if _, err := gz.Write(raw); err != nil {
		t.Fatalf("gzip write: %v", err)
	}
	if err := gz.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	return buf.Bytes()
}

// Regression tests for verifier findings (#52) and gzip decompression (#54).
func TestSecurityPathBypassDirectModelLoadAndAdminKeyIsolation(t *testing.T) {
	node := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	defer node.close()
	// Backend intentionally has NO backend_password so we verify admin_key is NEVER leaked upstream.

	cfg := config{
		Listen:           "127.0.0.1:0",
		AdminKey:         "secret-admin-key",
		ProtectAdapters:  true,
		HealthIntervalMS: intPtr(0),
		Backends:         []backendConfig{{Name: "n0", URL: node.server.URL}},
	}
	p, err := newGatewayProxy(cfg, node.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// 1. Path normalization bypasses must NEVER bypass auth on /v1/server/stop or /v1/adapters.
	for _, tricky := range []string{
		"//v1/server/stop",
		"/v1//server/stop",
		"/v1/server/stop/",
		"/v1/./server/stop",
		"/v1/a/../server/stop",
		"/V1/SERVER/STOP",
		"//v1/adapters",
		"/v1/./adapters/",
	} {
		rec := httptest.NewRecorder()
		p.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, tricky, strings.NewReader(`{}`)))
		if rec.Code != http.StatusUnauthorized {
			t.Fatalf("POST %q without admin key got %d, want 401", tricky, rec.Code)
		}
	}

	// 2. Direct /v1/model/load (including tricky variants) is always blocked with 403.
	for _, mlPath := range []string{"/v1/model/load", "//v1/model/load", "/V1/MODEL/LOAD/"} {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, mlPath, strings.NewReader(`{"model":"model-b"}`))
		req.Header.Set("Authorization", "Bearer secret-admin-key")
		p.ServeHTTP(rec, req)
		if rec.Code != http.StatusForbidden {
			t.Fatalf("POST %q got %d, want 403", mlPath, rec.Code)
		}
	}
	if node.loadCalls.Load() != 0 {
		t.Fatalf("direct /v1/model/load reached backend %d times", node.loadCalls.Load())
	}

	// 3. Unknown /admin/* and /gateway/* routes return 404 and NEVER fall through to backend.
	callsBefore := node.inferCalls.Load()
	for _, unknown := range []string{"/admin/unknown", "//admin/foo", "/admin/models/switch/extra", "/gateway/nope"} {
		rec := httptest.NewRecorder()
		p.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, unknown, nil))
		if rec.Code != http.StatusNotFound {
			t.Fatalf("GET %q got %d, want 404", unknown, rec.Code)
		}
	}
	if node.inferCalls.Load() != callsBefore {
		t.Fatal("unknown /admin or /gateway route leaked to backend")
	}

	// 4. Admin Bearer key must be stripped before forwarding /v1/server/stop and protected /v1/adapters when backend_password is empty.
	stopReq := httptest.NewRequest(http.MethodPost, "/v1/server/stop", strings.NewReader(`{}`))
	stopReq.Header.Set("Authorization", "Bearer secret-admin-key")
	stopRec := httptest.NewRecorder()
	p.ServeHTTP(stopRec, stopReq)
	if stopRec.Code != http.StatusOK {
		t.Fatalf("authorized /v1/server/stop got %d: %s", stopRec.Code, stopRec.Body.String())
	}
	node.mu.Lock()
	leakedStopAuth := node.lastHeaders.Get("Authorization")
	node.mu.Unlock()
	if leakedStopAuth != "" {
		t.Fatalf("admin Authorization leaked to backend on /v1/server/stop: %q", leakedStopAuth)
	}

	adpReq := httptest.NewRequest(http.MethodPost, "/v1/adapters", strings.NewReader(`{"adapter_id":"test-adp","path":"/tmp/a.pth"}`))
	adpReq.Header.Set("Authorization", "Bearer secret-admin-key")
	adpRec := httptest.NewRecorder()
	p.ServeHTTP(adpRec, adpReq)
	if adpRec.Code != http.StatusOK {
		t.Fatalf("authorized /v1/adapters got %d: %s", adpRec.Code, adpRec.Body.String())
	}
	node.mu.Lock()
	leakedAdpAuth := node.lastHeaders.Get("Authorization")
	node.mu.Unlock()
	if leakedAdpAuth != "" {
		t.Fatalf("admin Authorization leaked to backend on /v1/adapters: %q", leakedAdpAuth)
	}
}

func TestProbeCancelImmunityPartialSwitchAndFailedAddNoPoolLeak(t *testing.T) {
	mi0 := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	mi1 := newMockNode("model-a", []string{"model-a", "model-b"}, true)
	defer mi0.close()
	defer mi1.close()

	dir := t.TempDir()
	cfg := config{
		Listen:                  "127.0.0.1:0",
		AdminKey:                "adm",
		StateFile:               filepath.Join(dir, "state.json"),
		CircuitFailureThreshold: 2,
		HealthIntervalMS:        intPtr(0),
		Pools:                   []poolConfig{{Name: "mi250", Switchable: "auto", Optional: false}},
		Backends: []backendConfig{
			{Name: "mi250-0", Pool: "mi250", URL: mi0.server.URL},
			{Name: "mi250-1", Pool: "mi250", URL: mi1.server.URL},
		},
	}
	p, err := newGatewayProxy(cfg, mi0.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// 1. Cancelled GET /admin/models?refresh=1 must NOT trip circuit breakers or mark backends dead.
	for i := 0; i < 5; i++ {
		cancelledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		req := httptest.NewRequest(http.MethodGet, "/admin/models?refresh=1", nil).WithContext(cancelledCtx)
		p.ServeHTTP(httptest.NewRecorder(), req)
	}
	hz := httptest.NewRecorder()
	p.ServeHTTP(hz, httptest.NewRequest(http.MethodGet, "/gateway/healthz", nil))
	if hz.Code != http.StatusOK {
		t.Fatalf("cancelled refresh tripped healthz to %d: %s", hz.Code, hz.Body.String())
	}

	// 2. Failed POST /admin/backends with a brand-new pool name must NOT leak an empty required pool into /gateway/healthz!
	badAdd := httptest.NewRequest(http.MethodPost, "/admin/backends", strings.NewReader(`{"name":"ghost","pool":"ghost-pool","url":"http://127.0.0.1:9999","weight":-5}`))
	badAdd.Header.Set("X-Admin-Key", "adm")
	badRec := httptest.NewRecorder()
	p.ServeHTTP(badRec, badAdd)
	if badRec.Code != http.StatusBadRequest {
		t.Fatalf("invalid backend add got %d, want 400", badRec.Code)
	}
	if p.scheduler.poolByName("ghost-pool") != nil {
		t.Fatal("failed POST /admin/backends leaked empty ghost-pool!")
	}
	hzAfterBadAdd := httptest.NewRecorder()
	p.ServeHTTP(hzAfterBadAdd, httptest.NewRequest(http.MethodGet, "/gateway/healthz", nil))
	if hzAfterBadAdd.Code != http.StatusOK {
		t.Fatalf("leaked empty pool broke healthz: %d %s", hzAfterBadAdd.Code, hzAfterBadAdd.Body.String())
	}

	// 3. Partial switch with duplicate backend name deduplicates /v1/model/load and does NOT mark sibling mismatch.
	swReq := httptest.NewRequest(http.MethodPost, "/admin/models/switch", strings.NewReader(`{"backends":["mi250-0","mi250-0"],"model":"model-b"}`))
	swReq.Header.Set("X-Admin-Key", "adm")
	swRec := httptest.NewRecorder()
	p.ServeHTTP(swRec, swReq)
	if swRec.Code != http.StatusOK {
		t.Fatalf("partial switch got %d: %s", swRec.Code, swRec.Body.String())
	}
	if mi0.loadCalls.Load() != 1 {
		t.Fatalf("duplicate backend name triggered %d load calls, want 1", mi0.loadCalls.Load())
	}
	// Re-probe: mi250-1 (still on model-a) must NOT be marked mismatch!
	p.probeAll(context.Background(), time.Second)
	b1 := p.scheduler.backendByName("mi250-1")
	p.scheduler.mu.Lock()
	b1Mismatch := b1.mismatch
	p.scheduler.mu.Unlock()
	if b1Mismatch {
		t.Fatal("partial backends[] switch falsely marked untouched sibling mi250-1 as mismatch")
	}

	// 4. Concurrent drain/enable persistence under race detector (verifies stateStore.mu -> scheduler.mu serialization).
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			action := "drain"
			if i%2 == 0 {
				action = "enable"
			}
			req := httptest.NewRequest(http.MethodPost, "/admin/backends/mi250-0/"+action, nil)
			req.Header.Set("X-Admin-Key", "adm")
			p.ServeHTTP(httptest.NewRecorder(), req)
		}(i)
	}
	wg.Wait()
}

func TestSwitchingPoolSkipsResourceBroadcastAndGzipRequestDecompression(t *testing.T) {
	mi := newMockNode("model-mi250", []string{"model-mi250", "model-b"}, true)
	rtx := newMockNode("model-4090", nil, false)
	defer mi.close()
	defer rtx.close()

	cfg := config{
		Listen:              "127.0.0.1:0",
		MaxRequestBodyBytes: 1024, // 1 KiB cap to easily test zip-bomb 413
		HealthIntervalMS:    intPtr(0),
		Pools: []poolConfig{
			{Name: "mi250", Switchable: "auto", Optional: false},
			{Name: "4090", Switchable: "false", Optional: true},
		},
		Backends: []backendConfig{
			{Name: "mi250-0", Pool: "mi250", URL: mi.server.URL},
			{Name: "4090-0", Pool: "4090", URL: rtx.server.URL},
		},
	}
	p, err := newGatewayProxy(cfg, mi.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// 1. While mi250 is switching, explicit pool=mi250 adapter upload returns 409; global adapter skips mi250 and hits 4090 only.
	miB := p.scheduler.backendByName("mi250-0")
	p.scheduler.mu.Lock()
	miB.switching = true
	p.scheduler.mu.Unlock()

	miAdpBefore := mi.adapterCalls.Load()
	explicitReq := httptest.NewRequest(http.MethodPost, "/v1/adapters", strings.NewReader(`{"adapter_id":"test-adp","path":"/tmp/a.pth"}`))
	explicitReq.Header.Set("X-RWKV-Pool", "mi250")
	explicitRec := httptest.NewRecorder()
	p.ServeHTTP(explicitRec, explicitReq)
	if explicitRec.Code != http.StatusConflict {
		t.Fatalf("adapter upload to switching pool got %d, want 409", explicitRec.Code)
	}
	if mi.adapterCalls.Load() != miAdpBefore {
		t.Fatal("adapter broadcast touched switching backend")
	}

	p.scheduler.mu.Lock()
	miB.switching = false
	p.scheduler.mu.Unlock()

	// 2. Valid Content-Encoding: gzip on /v1/chat/completions decompresses, routes by model/pool/session, strips Content-Encoding, forwards plain JSON.
	rawJSON := []byte(`{"model":"model-4090","session_id":"gz-sess-1","messages":[{"role":"user","content":"hello compressed world"}]}`)
	gzPayload := gzipBytes(t, rawJSON)
	gzReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(gzPayload))
	gzReq.Header.Set("Content-Type", "application/json")
	gzReq.Header.Set("Content-Encoding", "GZIP")
	gzRec := httptest.NewRecorder()
	p.ServeHTTP(gzRec, gzReq)
	if gzRec.Code != http.StatusOK || gzRec.Header().Get("X-RWKV-Pool") != "4090" {
		t.Fatalf("gzip /v1/chat/completions got %d pool=%q body=%s", gzRec.Code, gzRec.Header().Get("X-RWKV-Pool"), gzRec.Body.String())
	}
	rtx.mu.Lock()
	upstreamCE := rtx.lastHeaders.Get("Content-Encoding")
	upstreamBody := string(rtx.lastBody)
	rtx.mu.Unlock()
	if upstreamCE != "" {
		t.Fatalf("Content-Encoding not stripped before forwarding to backend: %q", upstreamCE)
	}
	if !strings.Contains(upstreamBody, `"hello compressed world"`) {
		t.Fatalf("backend did not receive decompressed JSON: %q", upstreamBody)
	}

	// 3. Zip-bomb: tiny compressed payload (< 100 B) expanding to > 1024 B must be rejected with 413!
	bombRaw := bytes.Repeat([]byte("A"), 4096)
	bombGzip := gzipBytes(t, bombRaw)
	if len(bombGzip) >= 1024 {
		t.Fatalf("expected highly compressible bomb < 1024 B, got %d", len(bombGzip))
	}
	bombReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(bombGzip))
	bombReq.Header.Set("Content-Encoding", "gzip")
	bombRec := httptest.NewRecorder()
	p.ServeHTTP(bombRec, bombReq)
	if bombRec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("zip-bomb got %d, want 413: %s", bombRec.Code, bombRec.Body.String())
	}

	// 4. Corrupted gzip returns 400 Bad Request.
	badGzReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("not-valid-gzip-bytes"))
	badGzReq.Header.Set("Content-Encoding", "gzip")
	badGzRec := httptest.NewRecorder()
	p.ServeHTTP(badGzRec, badGzReq)
	if badGzRec.Code != http.StatusBadRequest {
		t.Fatalf("corrupted gzip got %d, want 400", badGzRec.Code)
	}

	// 5. Unsupported Content-Encoding (zstd/br) returns 415 Unsupported Media Type.
	for _, enc := range []string{"zstd", "br"} {
		uReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{}`))
		uReq.Header.Set("Content-Encoding", enc)
		uRec := httptest.NewRecorder()
		p.ServeHTTP(uRec, uReq)
		if uRec.Code != http.StatusUnsupportedMediaType {
			t.Fatalf("Content-Encoding: %s got %d, want 415", enc, uRec.Code)
		}
	}
}

func TestGatewayDashboardAuthAndOptionalClusterReady(t *testing.T) {
	mi := newMockNode("model-mi", []string{"model-mi", "model-bf16"}, true)
	defer mi.close()
	rtx := newMockNode("model-4090", nil, false)
	defer rtx.close()

	// 1. Gateway with admin_key configured: /gateway/auth-info -> key_required=true, /gateway/auth/verify validates key.
	pAuth, err := newGatewayProxy(config{
		Listen:                 "127.0.0.1:0",
		AdminKey:               "dash-secret-key",
		HealthIntervalMS:       intPtr(0),
		HealthTimeoutMS:        1000,
		FailureCooldownSeconds: 5,
		Pools: []poolConfig{
			{Name: "mi250", Host: "10.0.0.10", Switchable: "auto", Optional: false},
			{Name: "4090", Host: "10.0.0.20", Switchable: "false", Optional: true},
		},
		Backends: []backendConfig{
			{Name: "mi-0", URL: mi.server.URL, Pool: "mi250"},
			{Name: "rtx-0", URL: rtx.server.URL, Pool: "4090"},
		},
	}, mi.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy pAuth: %v", err)
	}
	pAuth.probeAll(context.Background(), time.Second)

	// GET /gateway/auth-info (keyless)
	aiRec := httptest.NewRecorder()
	pAuth.ServeHTTP(aiRec, httptest.NewRequest(http.MethodGet, "/gateway/auth-info", nil))
	if aiRec.Code != http.StatusOK || !strings.Contains(aiRec.Body.String(), `"key_required":true`) {
		t.Fatalf("GET /gateway/auth-info got %d: %s", aiRec.Code, aiRec.Body.String())
	}
	// Wrong method -> 405
	aiPost := httptest.NewRecorder()
	pAuth.ServeHTTP(aiPost, httptest.NewRequest(http.MethodPost, "/gateway/auth-info", nil))
	if aiPost.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /gateway/auth-info got %d, want 405", aiPost.Code)
	}

	// POST /gateway/auth/verify: missing -> 401, wrong -> 401, valid X-Admin-Key -> 200, valid Bearer -> 200.
	vMiss := httptest.NewRecorder()
	pAuth.ServeHTTP(vMiss, httptest.NewRequest(http.MethodPost, "/gateway/auth/verify", nil))
	if vMiss.Code != http.StatusUnauthorized {
		t.Fatalf("verify missing key got %d, want 401", vMiss.Code)
	}
	vBadReq := httptest.NewRequest(http.MethodPost, "/gateway/auth/verify", nil)
	vBadReq.Header.Set("X-Admin-Key", "wrong-key")
	vBad := httptest.NewRecorder()
	pAuth.ServeHTTP(vBad, vBadReq)
	if vBad.Code != http.StatusUnauthorized {
		t.Fatalf("verify wrong key got %d, want 401", vBad.Code)
	}
	vOKReq := httptest.NewRequest(http.MethodPost, "/gateway/auth/verify", nil)
	vOKReq.Header.Set("X-Admin-Key", "dash-secret-key")
	vOK := httptest.NewRecorder()
	pAuth.ServeHTTP(vOK, vOKReq)
	if vOK.Code != http.StatusOK || !strings.Contains(vOK.Body.String(), `"ok":true`) {
		t.Fatalf("verify X-Admin-Key got %d: %s", vOK.Code, vOK.Body.String())
	}
	vBearerReq := httptest.NewRequest(http.MethodPost, "/gateway/auth/verify", nil)
	vBearerReq.Header.Set("Authorization", "Bearer dash-secret-key")
	vBearer := httptest.NewRecorder()
	pAuth.ServeHTTP(vBearer, vBearerReq)
	if vBearer.Code != http.StatusOK {
		t.Fatalf("verify Bearer got %d: %s", vBearer.Code, vBearer.Body.String())
	}
	vGet := httptest.NewRecorder()
	pAuth.ServeHTTP(vGet, httptest.NewRequest(http.MethodGet, "/gateway/auth/verify", nil))
	if vGet.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET /gateway/auth/verify got %d, want 405", vGet.Code)
	}

	// Optional 4090 pool offline while primary mi250 is healthy -> cluster.state must be "ready" (NOT "degraded")!
	rtx.close()
	pAuth.probeAll(context.Background(), time.Second)
	stRec := httptest.NewRecorder()
	pAuth.ServeHTTP(stRec, httptest.NewRequest(http.MethodGet, "/gateway/status", nil))
	if stRec.Code != http.StatusOK {
		t.Fatalf("/gateway/status got %d", stRec.Code)
	}
	var stBody struct {
		Cluster struct {
			State                   string `json:"state"`
			RequiredHealthyBackends int    `json:"required_healthy_backends"`
			RequiredTotalBackends   int    `json:"required_total_backends"`
		} `json:"cluster"`
		Pools []struct {
			Name            string   `json:"name"`
			State           string   `json:"state"`
			AvailableModels []string `json:"available_models"`
		} `json:"pools"`
	}
	if err := json.Unmarshal(stRec.Body.Bytes(), &stBody); err != nil {
		t.Fatalf("unmarshal /gateway/status: %v", err)
	}
	if stBody.Cluster.State != "ready" {
		t.Fatalf("expected cluster.state=ready when only optional pool is offline, got %q", stBody.Cluster.State)
	}
	if len(stBody.Pools) < 1 || len(stBody.Pools[0].AvailableModels) != 2 {
		t.Fatalf("expected primary pool available_models with 2 entries, got %+v", stBody.Pools)
	}

	// 2. Gateway WITHOUT admin_key: /gateway/auth-info -> key_required=false, /gateway/auth/verify -> 200.
	pOpen, err := newGatewayProxy(config{
		Listen:           "127.0.0.1:0",
		HealthIntervalMS: intPtr(0),
		Backends:         []backendConfig{{Name: "mi-0", URL: mi.server.URL}},
	}, mi.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy pOpen: %v", err)
	}
	openAI := httptest.NewRecorder()
	pOpen.ServeHTTP(openAI, httptest.NewRequest(http.MethodGet, "/gateway/auth-info", nil))
	if openAI.Code != http.StatusOK || !strings.Contains(openAI.Body.String(), `"key_required":false`) {
		t.Fatalf("open gateway /gateway/auth-info got %d: %s", openAI.Code, openAI.Body.String())
	}
	openVer := httptest.NewRecorder()
	pOpen.ServeHTTP(openVer, httptest.NewRequest(http.MethodPost, "/gateway/auth/verify", nil))
	if openVer.Code != http.StatusOK || !strings.Contains(openVer.Body.String(), `"ok":true`) {
		t.Fatalf("open gateway /gateway/auth/verify got %d: %s", openVer.Code, openVer.Body.String())
	}
}

func TestGPUTelemetryBoardPowerDeduplication(t *testing.T) {
	f64 := func(v float64) *float64 { return &v }
	agg := newGPUAggregator()
	// Physical MI250 board 1: GCD0 (primary, 95W) + GCD1 (secondary, nil power, shared)
	agg.add("10.0.0.10", "mi250-0", &gpuTelemetry{
		PCIBusID: "0000:31:00.0", BoardSerial: "SN-A", UtilizationPct: f64(40),
		TempC: f64(42), MemTempC: f64(48), PowerWatts: f64(95), PowerCapWatts: f64(560), PowerScope: "board",
	})
	agg.add("10.0.0.10", "mi250-1", &gpuTelemetry{
		PCIBusID: "0000:34:00.0", BoardSerial: "SN-A", UtilizationPct: f64(60),
		TempC: f64(46), MemTempC: f64(50), PowerWatts: nil, PowerCapWatts: nil, PowerScope: "shared",
	})
	// Duplicate board_serial reporting non-nil power must still be deduplicated!
	agg.add("10.0.0.10", "mi250-dup", &gpuTelemetry{
		PCIBusID: "0000:35:00.0", BoardSerial: "SN-A", UtilizationPct: f64(20),
		TempC: f64(41), MemTempC: f64(44), PowerWatts: f64(95), PowerCapWatts: f64(560), PowerScope: "board",
	})
	// Physical MI250 board 2: GCD2 (primary, 100W)
	agg.add("10.0.0.10", "mi250-2", &gpuTelemetry{
		PCIBusID: "0000:11:00.0", BoardSerial: "SN-B", UtilizationPct: f64(80),
		TempC: f64(51), MemTempC: f64(55), PowerWatts: f64(100), PowerCapWatts: f64(560), PowerScope: "board",
	})

	sum := agg.summary()
	if !sum.Available || sum.DeviceCount != 4 || sum.BoardCount != 2 {
		t.Fatalf("unexpected GPU summary counts: %+v", sum)
	}
	if sum.TotalPowerWatts == nil || *sum.TotalPowerWatts != 195.0 {
		t.Fatalf("expected deduplicated power 195W, got %+v", sum.TotalPowerWatts)
	}
	if sum.TotalPowerCapW == nil || *sum.TotalPowerCapW != 1120.0 {
		t.Fatalf("expected deduplicated power cap 1120W, got %+v", sum.TotalPowerCapW)
	}
	if sum.AvgUtilPct == nil || *sum.AvgUtilPct != 50.0 {
		t.Fatalf("expected avg util 50%%, got %+v", sum.AvgUtilPct)
	}
	if sum.MaxTempC == nil || *sum.MaxTempC != 51.0 || sum.MaxMemTempC == nil || *sum.MaxMemTempC != 55.0 {
		t.Fatalf("unexpected max temps: %+v", sum)
	}
}

func TestGatewaySSEStreamAuthAndRealtimePush(t *testing.T) {
	mi := newMockNode("model-mi", []string{"model-mi"}, true)
	defer mi.close()

	p, err := newGatewayProxy(config{
		Listen:           "127.0.0.1:0",
		AdminKey:         "sse-secret",
		HealthIntervalMS: intPtr(0),
		Pools:            []poolConfig{{Name: "mi250", Host: "10.0.0.10", Switchable: "auto"}},
		Backends:         []backendConfig{{Name: "mi-0", URL: mi.server.URL, Pool: "mi250"}},
	}, mi.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	shutCtx, shutCancel := context.WithCancel(context.Background())
	defer shutCancel()
	p.setShutdownContext(shutCtx)
	p.probeAll(context.Background(), time.Second)

	// 1. Unauthorized stream request returns 401.
	unauthRec := httptest.NewRecorder()
	p.ServeHTTP(unauthRec, httptest.NewRequest(http.MethodGet, "/gateway/stream", nil))
	if unauthRec.Code != http.StatusUnauthorized {
		t.Fatalf("unauthenticated /gateway/stream got %d, want 401", unauthRec.Code)
	}

	// 2. Authenticated real HTTP server SSE stream receives initial snapshot + coalesced push + exits cleanly on shutdown.
	srv := httptest.NewServer(p)
	defer srv.Close()

	req, _ := http.NewRequest(http.MethodGet, srv.URL+"/gateway/stream", nil)
	req.Header.Set("X-Admin-Key", "sse-secret")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatalf("GET /gateway/stream: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("unexpected stream status=%d ct=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}

	// Trigger a coalesced state update right after connect, then cancel shutdownCtx so stream ends cleanly.
	go func() {
		time.Sleep(50 * time.Millisecond)
		p.notifyStream()
		time.Sleep(300 * time.Millisecond)
		shutCancel()
	}()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read SSE stream: %v", err)
	}
	text := string(raw)
	if strings.Count(text, "event: status") < 2 {
		t.Fatalf("expected >= 2 SSE status events (initial + coalesced push), got:\n%s", text)
	}
	if !strings.Contains(text, `"model-mi"`) {
		t.Fatalf("expected model-mi in SSE snapshot payload, got:\n%s", text)
	}
}

func TestDashboardDisabledReturns404WhileOpsEndpointsStayAvailable(t *testing.T) {
	mi := newMockNode("model-mi", []string{"model-mi"}, true)
	defer mi.close()

	falseVal := false
	p, err := newGatewayProxy(config{
		Listen:           "127.0.0.1:0",
		AdminKey:         "adm-key",
		DashboardEnabled: &falseVal,
		HealthIntervalMS: intPtr(0),
		Pools:            []poolConfig{{Name: "mi250", Host: "10.0.0.10", Switchable: "auto"}},
		Backends:         []backendConfig{{Name: "mi-0", URL: mi.server.URL, Pool: "mi250"}},
	}, mi.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy: %v", err)
	}
	p.probeAll(context.Background(), time.Second)

	// Dashboard UI & SSE endpoints must return 404 when disabled.
	for _, tc := range []struct {
		method string
		path   string
	}{
		{http.MethodGet, "/gateway/dashboard"},
		{http.MethodGet, "/gateway/stream"},
		{http.MethodGet, "/gateway/auth-info"},
		{http.MethodPost, "/gateway/auth/verify"},
	} {
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(tc.method, tc.path, nil)
		req.Header.Set("X-Admin-Key", "adm-key")
		p.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("disabled dashboard %s %s got %d, want 404: %s", tc.method, tc.path, rec.Code, rec.Body.String())
		}
	}

	// Ops endpoints must remain 200.
	for _, path := range []string{"/gateway/healthz", "/gateway/status", "/gateway/metrics"} {
		rec := httptest.NewRecorder()
		p.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("ops endpoint %s got %d, want 200: %s", path, rec.Code, rec.Body.String())
		}
	}

	// Verify RWKV_GATEWAY_DASHBOARD env override takes precedence over config.
	t.Setenv("RWKV_GATEWAY_DASHBOARD", "false")
	pEnv, err := newGatewayProxy(config{
		Listen:           "127.0.0.1:0",
		HealthIntervalMS: intPtr(0),
		Backends:         []backendConfig{{Name: "mi-0", URL: mi.server.URL}},
	}, mi.server.Client())
	if err != nil {
		t.Fatalf("newGatewayProxy env override: %v", err)
	}
	envRec := httptest.NewRecorder()
	pEnv.ServeHTTP(envRec, httptest.NewRequest(http.MethodGet, "/gateway/dashboard", nil))
	if envRec.Code != http.StatusNotFound {
		t.Fatalf("RWKV_GATEWAY_DASHBOARD=false got %d, want 404", envRec.Code)
	}
}




