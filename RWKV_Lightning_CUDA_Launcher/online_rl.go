package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

func onlineRLDefaultPort(method string) string {
	switch method {
	case "state":
		return "8849"
	case "nora":
		return "8850"
	default:
		return "8848"
	}
}

func onlineRLBinaryName(method string) string {
	switch method {
	case "state":
		return "rwkv_state_tune_server"
	case "nora":
		return "rwkv_nora_tune_server"
	default:
		return "rwkv_miss_tune_server"
	}
}

func defaultOnlineRLRequest() onlineRLRequest {
	return onlineRLRequest{
		Method:              "miss",
		Vocab:               defaultVocabPath,
		Output:              "./online-rl-output/miss",
		Port:                "8848",
		Role:                "colocated",
		GemmMode:            "bf16",
		ContinuousBatching:  false,
		MaxPolicyLag:        0,
		Ctx:                 4096,
		Chunk:               64,
		MaxBatch:            8,
		MicroBsz:            1,
		MaxTokens:           1024,
		KeepVersions:        2,
		PrefixCacheCapacity: "vram:0G,ram:2G",
		Rank:                16,
		Alpha:               16,
		Targets:             "all",
	}
}

func (l *launcher) onlineRLArgs(req onlineRLRequest) (onlineRLRequest, []string, error) {
	if req.Method == "" {
		req.Method = "miss"
	}
	if req.Method != "miss" && req.Method != "state" && req.Method != "nora" {
		return req, nil, fmt.Errorf("online RL method must be miss, state, or nora")
	}
	if err := existingPath(req.Model, false); err != nil {
		return req, nil, fmt.Errorf("model: %w", err)
	}
	if !strings.EqualFold(filepath.Ext(req.Model), ".pth") {
		return req, nil, fmt.Errorf("online RL requires a BF16 .pth base model")
	}
	if strings.TrimSpace(req.Output) == "" {
		return req, nil, fmt.Errorf("output directory is required")
	}
	if req.Port == "" {
		req.Port = onlineRLDefaultPort(req.Method)
	}
	port, err := strconv.Atoi(req.Port)
	if err != nil || port < 1 || port > 65535 {
		return req, nil, fmt.Errorf("port must be 1–65535")
	}
	if _, own, err := net.SplitHostPort(l.listen); err == nil {
		if ownPort, err2 := strconv.Atoi(own); err2 == nil && ownPort == port {
			return req, nil, fmt.Errorf("port %d is used by the launcher HTTP server", port)
		}
	}
	if req.Role == "" {
		req.Role = "colocated"
	}
	if req.Role != "colocated" && req.Role != "actor" && req.Role != "learner" {
		return req, nil, fmt.Errorf("role must be colocated, actor, or learner")
	}
	if req.GemmMode == "" {
		req.GemmMode = "bf16"
	}
	if req.GemmMode != "bf16" && req.GemmMode != "auto" && req.GemmMode != "strict" {
		return req, nil, fmt.Errorf("gemm_mode must be bf16, auto, or strict")
	}
	if req.Ctx == 0 {
		req.Ctx = 4096
	}
	if req.Chunk == 0 {
		req.Chunk = 64
	}
	if req.MaxBatch == 0 {
		req.MaxBatch = 8
	}
	if req.MicroBsz == 0 {
		req.MicroBsz = 1
	}
	if req.MaxTokens == 0 {
		req.MaxTokens = 1024
	}
	if req.KeepVersions == 0 {
		req.KeepVersions = 2
	}
	if req.Chunk < 1 || req.Ctx < 1 || req.Chunk > req.Ctx {
		return req, nil, fmt.Errorf("chunk must be between 1 and ctx")
	}
	if req.MaxBatch < 1 || req.MaxBatch > 128 {
		return req, nil, fmt.Errorf("max_batch must be between 1 and 128")
	}
	if req.MicroBsz < 1 || req.MicroBsz > req.MaxBatch {
		return req, nil, fmt.Errorf("micro_bsz must be between 1 and max_batch")
	}
	if req.MaxTokens < 1 || req.KeepVersions < 1 || req.KeepVersions > 32 {
		return req, nil, fmt.Errorf("max_tokens must be positive and keep_versions between 1 and 32")
	}
	if req.MaxPolicyLag < 0 || req.MaxPolicyLag > 30 {
		return req, nil, fmt.Errorf("max_policy_lag must be between 0 and 30")
	}

	args := []string{
		"--model", req.Model,
		"--output", req.Output,
		"--host", "127.0.0.1",
		"--port", req.Port,
		"--role", req.Role,
		"--gemm-mode", req.GemmMode,
		"--ctx", strconv.Itoa(req.Ctx),
		"--chunk", strconv.Itoa(req.Chunk),
		"--max-batch", strconv.Itoa(req.MaxBatch),
		"--micro-bsz", strconv.Itoa(req.MicroBsz),
		"--max-tokens", strconv.Itoa(req.MaxTokens),
		"--keep-versions", strconv.Itoa(req.KeepVersions),
	}
	if req.MaxPolicyLag > 0 {
		args = append(args, "--max-policy-lag", strconv.Itoa(req.MaxPolicyLag))
	}
	if req.ContinuousBatching {
		args = append(args, "--continuous-batching")
	}
	if v := strings.TrimSpace(req.Vocab); v != "" {
		if err := existingPath(v, false); err != nil {
			return req, nil, fmt.Errorf("vocab: %w", err)
		}
		args = append(args, "--vocab", v)
	}
	if a := strings.TrimSpace(req.Adapter); a != "" {
		if err := existingPath(a, false); err != nil {
			return req, nil, fmt.Errorf("adapter: %w", err)
		}
		args = append(args, "--adapter", a)
	}
	if s := strings.TrimSpace(req.State); s != "" {
		if err := existingPath(s, false); err != nil {
			return req, nil, fmt.Errorf("state: %w", err)
		}
		args = append(args, "--state", s)
	}
	if r := strings.TrimSpace(req.Resume); r != "" {
		if err := existingPath(r, true); err != nil {
			return req, nil, fmt.Errorf("resume checkpoint: %w", err)
		}
		args = append(args, "--resume", r)
	}
	if capSpec := strings.TrimSpace(req.PrefixCacheCapacity); capSpec != "" {
		args = append(args, "--prefix-cache-capacity", capSpec)
	}
	if req.Method != "state" && strings.TrimSpace(req.Adapter) == "" && strings.TrimSpace(req.Resume) == "" {
		rank := req.Rank
		if rank == 0 {
			rank = 16
		}
		if rank < 1 || rank > 1024 {
			return req, nil, fmt.Errorf("rank must be between 1 and 1024")
		}
		alpha := req.Alpha
		if alpha == 0 {
			alpha = float64(rank)
		}
		if alpha < 0 {
			return req, nil, fmt.Errorf("alpha must be non-negative")
		}
		if req.Method == "nora" && alpha != float64(rank) {
			return req, nil, fmt.Errorf("NoRA-init requires alpha == rank")
		}
		targets := strings.TrimSpace(req.Targets)
		if targets == "" {
			targets = "all"
		}
		args = append(args,
			"--rank", strconv.Itoa(rank),
			"--alpha", strconv.FormatFloat(alpha, 'g', -1, 64),
			"--targets", targets,
		)
	}
	return req, args, nil
}

var onlineRLProbeClient = &http.Client{
	Timeout: 1200 * time.Millisecond,
	Transport: &http.Transport{
		DialContext: (&net.Dialer{
			Timeout: 350 * time.Millisecond,
		}).DialContext,
	},
}

func (l *launcher) onlineRLPortForRequest(r *http.Request) string {
	l.mu.Lock()
	port := l.onlineRLConfig.Port
	method := l.onlineRLConfig.Method
	active := l.onlineRL.active()
	l.mu.Unlock()
	if !active && r != nil {
		if q := strings.TrimSpace(r.URL.Query().Get("port")); q != "" {
			if n, err := strconv.Atoi(q); err == nil && n >= 1 && n <= 65535 {
				return q
			}
		}
	}
	if port == "" {
		port = onlineRLDefaultPort(method)
	}
	return port
}

func (l *launcher) onlineRLStatus(portOverride ...string) map[string]any {
	l.mu.Lock()
	config := l.onlineRLConfig
	devices := l.onlineRLDevices
	active := l.onlineRL.active()
	l.mu.Unlock()

	if config.Method == "" {
		config = defaultOnlineRLRequest()
	}
	if config.Port == "" {
		config.Port = onlineRLDefaultPort(config.Method)
	}
	probePort := config.Port
	if !active && len(portOverride) > 0 {
		if q := strings.TrimSpace(portOverride[0]); q != "" {
			if n, err := strconv.Atoi(q); err == nil && n >= 1 && n <= 65535 {
				probePort = q
			}
		}
	}
	out := l.onlineRL.snapshot()
	out["config"] = config
	out["base_url"] = "http://127.0.0.1:" + probePort
	out["visible_devices"] = devices.spec
	out["card"] = l.card
	out["miss_available"] = binaryPresent(toolBinary("rwkv_miss_tune_server"))
	out["state_available"] = binaryPresent(toolBinary("rwkv_state_tune_server"))
	out["nora_available"] = binaryPresent(toolBinary("rwkv_nora_tune_server"))
	out["available"] = out["miss_available"].(bool) || out["state_available"].(bool) || out["nora_available"].(bool)

	managed, _ := out["running"].(bool)
	out["managed"] = managed

	if !l.clientOnly && out["status"] != "stopping" {
		resp, err := onlineRLProbeClient.Get("http://127.0.0.1:" + probePort + "/health")
		if err == nil {
			defer resp.Body.Close()
			var data map[string]any
			if resp.StatusCode == 200 && json.NewDecoder(io.LimitReader(resp.Body, 2<<20)).Decode(&data) == nil && data["status"] == "ok" {
				out["status"] = "ready"
				out["health"] = data
			}
		}
	}
	out["running"] = out["status"] == "ready" || out["status"] == "running"
	if out["status"] == "completed" {
		out["status"] = "offline"
	}
	return out
}

func (l *launcher) handleOnlineRLStart(w http.ResponseWriter, r *http.Request) error {
	if !l.agentGate(w) {
		return nil
	}
	var req onlineRLRequest
	if err := decode(w, r, &req); err != nil {
		return err
	}
	req, args, err := l.onlineRLArgs(req)
	if err != nil {
		return err
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if err := l.validateDeviceRequest(req.VisibleDevices); err != nil {
		return err
	}
	devices := l.resolveVisibleDevices(req.VisibleDevices)
	if l.runtime.active() && devicesOverlap(devices, l.runtimeDevices) {
		return fmt.Errorf("inference is using the GPU; stop inference before starting online RL")
	}
	if l.tuning.active() && devicesOverlap(devices, l.tuningDevices) {
		return fmt.Errorf("offline tuning is using the GPU; stop tuning before starting online RL")
	}
	if l.onlineRL.active() {
		return fmt.Errorf("online RL server is already running")
	}
	binName := onlineRLBinaryName(req.Method)
	if runtime.GOOS == "windows" {
		binName += ".exe"
	}
	exe := filepath.Join(appDir(), binName)
	if err := existingPath(exe, false); err != nil {
		return fmt.Errorf("%s is unavailable: %w", binName, err)
	}
	if conn, dialErr := net.DialTimeout("tcp", net.JoinHostPort("127.0.0.1", req.Port), 300*time.Millisecond); dialErr == nil {
		conn.Close()
		return fmt.Errorf("port %s is already in use", req.Port)
	}
	if err := l.onlineRL.launch(exe, args, "", devices.spec); err != nil {
		return err
	}
	if devices.auto {
		l.onlineRL.appendLog("auto device placement: GPU " + devices.spec + " (most free VRAM)")
	}
	l.onlineRLDevices = devices
	l.onlineRLConfig = req
	writeJSON(w, 200, map[string]any{"ok": true})
	return nil
}

func (l *launcher) handleOnlineRLStop(w http.ResponseWriter, r *http.Request) error {
	if !l.agentGate(w) {
		return nil
	}
	l.mu.Lock()
	err := l.onlineRL.stop()
	l.mu.Unlock()
	if err != nil {
		return err
	}
	writeJSON(w, 200, map[string]any{"ok": true})
	return nil
}

func (l *launcher) onlineRLProxyHandler(upstreamPath string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !l.agentGate(w) {
			return
		}
		port := l.onlineRLPortForRequest(r)
		target, _ := url.Parse("http://127.0.0.1:" + port)
		proxy := httputil.NewSingleHostReverseProxy(target)
		proxy.FlushInterval = -1
		orig := proxy.Director
		proxy.Director = func(req *http.Request) {
			orig(req)
			req.URL.Path = upstreamPath
			req.URL.RawPath = ""
			req.URL.RawQuery = ""
			req.Header.Del("Authorization")
		}
		proxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, e error) {
			writeJSON(w, 502, map[string]any{"error": "online RL connection: " + e.Error()})
		}
		proxy.ServeHTTP(w, r)
	}
}
