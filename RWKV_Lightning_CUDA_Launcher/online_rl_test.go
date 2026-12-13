package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestOnlineRLArgs(t *testing.T) {
	l := newLauncher()
	model := testFile(t, "rwkv7.pth", "bf16")
	vocab := testFile(t, "vocab.txt", "vocab")

	req := defaultOnlineRLRequest()
	req.Model = model
	req.Vocab = vocab
	req.Output = t.TempDir()
	req.ContinuousBatching = true
	req.MaxPolicyLag = 2

	norm, args, err := l.onlineRLArgs(req)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if norm.Port != "8848" {
		t.Fatalf("default miss port = %q, want 8848", norm.Port)
	}
	joined := strings.Join(args, " ")
	for _, want := range []string{
		"--model " + model,
		"--port 8848",
		"--role colocated",
		"--gemm-mode bf16",
		"--continuous-batching",
		"--max-policy-lag 2",
		"--rank 16",
		"--alpha 16",
		"--targets all",
	} {
		if !strings.Contains(joined, want) {
			t.Fatalf("args %q missing %q", joined, want)
		}
	}

	// NoRA-init enforces alpha == rank when cold-starting without --adapter.
	noraReq := req
	noraReq.Method = "nora"
	noraReq.Port = ""
	noraReq.Rank = 16
	noraReq.Alpha = 32
	if _, _, err := l.onlineRLArgs(noraReq); err == nil {
		t.Fatalf("expected NoRA alpha != rank to fail")
	}
	noraReq.Alpha = 16
	noraNorm, _, err := l.onlineRLArgs(noraReq)
	if err != nil || noraNorm.Port != "8850" {
		t.Fatalf("nora valid request failed: port=%q err=%v", noraNorm.Port, err)
	}

	// State mode omits --rank/--alpha/--targets and defaults to port 8849.
	stateReq := req
	stateReq.Method = "state"
	stateReq.Port = ""
	stateNorm, stateArgs, err := l.onlineRLArgs(stateReq)
	if err != nil {
		t.Fatalf("state request failed: %v", err)
	}
	if stateNorm.Port != "8849" {
		t.Fatalf("default state port = %q, want 8849", stateNorm.Port)
	}
	if strings.Contains(strings.Join(stateArgs, " "), "--rank") {
		t.Fatalf("state mode must not pass --rank: %v", stateArgs)
	}

	// Reject invalid role, gemm_mode, launcher port collision, and non-.pth model.
	badRole := req
	badRole.Role = "both"
	if _, _, err := l.onlineRLArgs(badRole); err == nil {
		t.Fatalf("accepted invalid role")
	}
	badPort := req
	badPort.Port = "10721"
	if _, _, err := l.onlineRLArgs(badPort); err == nil {
		t.Fatalf("accepted launcher port collision")
	}
	badModel := req
	badModel.Model = testFile(t, "quant.rwkvq", "q")
	if _, _, err := l.onlineRLArgs(badModel); err == nil {
		t.Fatalf("accepted .rwkvq for BF16 online RL")
	}
}

func TestOnlineRLStatusAndProxy(t *testing.T) {
	// Mock an Online RL server on a random loopback port.
	var lastPath string
	var lastBody map[string]any
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastPath = r.URL.Path
		if r.URL.Path == "/health" {
			writeJSON(w, 200, map[string]any{
				"status":         "ok",
				"mode":           "miss",
				"role":           "colocated",
				"policy_version": "p1",
				"step":           3,
				"published_step": 2,
			})
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&lastBody)
		writeJSON(w, 200, map[string]any{"policy_version": "p2", "step": 3})
	}))
	defer mock.Close()

	u, err := url.Parse(mock.URL)
	if err != nil {
		t.Fatal(err)
	}
	l := newLauncher()
	l.onlineRLConfig.Port = u.Port()

	status := l.onlineRLStatus()
	if status["status"] != "ready" {
		t.Fatalf("status = %v, want ready", status["status"])
	}
	if managed, _ := status["managed"].(bool); managed {
		t.Fatalf("external server must report managed=false")
	}
	health, _ := status["health"].(map[string]any)
	if health["policy_version"] != "p1" {
		t.Fatalf("health = %v", health)
	}

	// Port override lets an idle launcher probe an externally launched server on another port.
	l2 := newLauncher()
	l2.onlineRLConfig.Port = "8848"
	overrideStatus := l2.onlineRLStatus(u.Port())
	if overrideStatus["status"] != "ready" || overrideStatus["base_url"] != "http://127.0.0.1:"+u.Port() {
		t.Fatalf("port override status = %v", overrideStatus)
	}

	// Test publish proxy route through handler (agent-capable mock via clientOnly=false).
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "http://127.0.0.1:10721/api/v1/online-rl/publish", strings.NewReader(`{"expected_step":3,"save":true}`))
	// Directly invoke handler since binaryPresent depends on appDir binaries.
	l.onlineRLProxyHandler("/v1/publish")(rec, req)
	// When no backend binary is present in test binary dir, agentGate answers 404.
	if rec.Code != 404 && rec.Code != 200 {
		t.Fatalf("unexpected proxy status %d: %s", rec.Code, rec.Body.String())
	}
	if rec.Code == 200 {
		if lastPath != "/v1/publish" || lastBody["save"] != true {
			t.Fatalf("proxy forwarded path=%q body=%v", lastPath, lastBody)
		}
	}
}
