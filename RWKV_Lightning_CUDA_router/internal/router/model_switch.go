package router

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"sort"
	"strings"
	"time"

	"rwkv-lightning-cuda-router/internal/broadcast"
)

type modelSwitchRequest struct {
	Model               string   `json:"model"`
	Pool                string   `json:"pool"`
	Backends            []string `json:"backends"`
	DrainTimeoutSeconds int      `json:"drain_timeout_seconds"`
	Force               bool     `json:"force"`
	SkipUnsupported     bool     `json:"skip_unsupported"`
}

type preflightFailure struct {
	Backend         string   `json:"backend"`
	Pool            string   `json:"pool"`
	Reason          string   `json:"reason"`
	AvailableModels []string `json:"available_models,omitempty"`
}

type backendSwitchOutcome struct {
	Backend       string `json:"backend"`
	Pool          string `json:"pool"`
	PreviousModel string `json:"previous_model,omitempty"`
	LoadedModel   string `json:"loaded_model,omitempty"`
	Status        int    `json:"status"`
	Error         string `json:"error,omitempty"`
	RolledBack    bool   `json:"rolled_back,omitempty"`
}

func (p *proxy) serveAdminModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	poolFilter := strings.TrimSpace(r.URL.Query().Get("pool"))
	if r.URL.Query().Get("refresh") == "1" || r.URL.Query().Get("refresh") == "true" {
		p.probeAll(r.Context(), p.healthTimeout)
	}
	type poolModelSummary struct {
		Pool            string           `json:"pool"`
		Host            string           `json:"host,omitempty"`
		Optional        bool             `json:"optional"`
		Switchable      bool             `json:"switchable"`
		ActiveModels    []string         `json:"active_models"`
		AvailableModels []string         `json:"available_models"`
		Consistent      bool             `json:"consistent"`
		Backends        []map[string]any `json:"backends"`
	}
	p.scheduler.mu.Lock()
	now := time.Now()
	var pools []poolModelSummary
	for _, pname := range p.scheduler.poolOrder {
		if poolFilter != "" && pname != poolFilter {
			continue
		}
		ps := p.scheduler.pools[pname]
		if ps == nil {
			continue
		}
		activeSet := make(map[string]bool)
		availSet := make(map[string]bool)
		allSwitchable := true
		hasBackend := false
		var nodes []map[string]any
		for _, b := range p.scheduler.backends {
			if b.pool != pname {
				continue
			}
			hasBackend = true
			sw := b.effectiveSwitchableLocked(ps)
			if !sw {
				allSwitchable = false
			}
			if b.loadedModel != "" {
				activeSet[b.loadedModel] = true
			}
			for _, m := range b.availableModels {
				availSet[m] = true
			}
			nodes = append(nodes, map[string]any{
				"name":             b.name,
				"alive":            b.alive,
				"state":            b.effectiveStateLocked(now),
				"switchable":       sw,
				"loaded_model":     b.loadedModel,
				"available_models": b.availableModels,
			})
		}
		activeList := sortedKeys(activeSet)
		availList := sortedKeys(availSet)
		pools = append(pools, poolModelSummary{
			Pool:            pname,
			Host:            ps.host,
			Optional:        ps.optional,
			Switchable:      hasBackend && allSwitchable,
			ActiveModels:    activeList,
			AvailableModels: availList,
			Consistent:      len(activeList) <= 1,
			Backends:        nodes,
		})
	}
	p.scheduler.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"pools": pools})
}

func (p *proxy) serveAdminModelSwitch(w http.ResponseWriter, r *http.Request, body []byte) {
	var req modelSwitchRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON request body"})
		return
	}
	req.Model = strings.TrimSpace(req.Model)
	req.Pool = strings.TrimSpace(req.Pool)
	if req.Model == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "model is required"})
		return
	}
	if req.Pool != "" && len(req.Backends) > 0 {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "specify either pool or backends, not both"})
		return
	}
	drainTimeout := time.Duration(req.DrainTimeoutSeconds) * time.Second
	if req.DrainTimeoutSeconds <= 0 {
		drainTimeout = 60 * time.Second
	}

	// Resolve target backends and owning pools.
	targets, targetPools, err := p.resolveSwitchTargets(req)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	if len(targets) == 0 {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "no target backends matched switch scope"})
		return
	}

	// Lock only the affected pool(s) in deterministic sorted order; unaffected pools keep serving!
	sort.Slice(targetPools, func(i, j int) bool { return targetPools[i].name < targetPools[j].name })
	for _, ps := range targetPools {
		if !ps.switchMu.TryLock() {
			for _, prev := range targetPools {
				if prev == ps {
					break
				}
				prev.switchMu.Unlock()
			}
			writeJSON(w, http.StatusConflict, map[string]any{
				"error": fmt.Sprintf("model switch already in progress for pool %q", ps.name),
			})
			return
		}
	}
	defer func() {
		for i := len(targetPools) - 1; i >= 0; i-- {
			targetPools[i].switchMu.Unlock()
		}
	}()

	started := time.Now()

	// Phase 1: Mandatory Preflight BEFORE draining any traffic!
	probeTimeout := p.healthTimeout
	if probeTimeout <= 0 {
		probeTimeout = 2 * time.Second
	}
	p.probeTargets(r.Context(), targets, probeTimeout)

	var failures []preflightFailure
	var passed []*backend
	failedPools := make(map[string]bool)

	p.scheduler.mu.Lock()
	for _, b := range targets {
		ps := p.scheduler.pools[b.pool]
		if !b.alive {
			failures = append(failures, preflightFailure{Backend: b.name, Pool: b.pool, Reason: "unreachable"})
			failedPools[b.pool] = true
			continue
		}
		if !b.effectiveSwitchableLocked(ps) {
			failures = append(failures, preflightFailure{Backend: b.name, Pool: b.pool, Reason: "not_switchable", AvailableModels: b.availableModels})
			failedPools[b.pool] = true
			continue
		}
		if !containsString(b.availableModels, req.Model) {
			failures = append(failures, preflightFailure{Backend: b.name, Pool: b.pool, Reason: "model_not_found", AvailableModels: b.availableModels})
			failedPools[b.pool] = true
			continue
		}
		passed = append(passed, b)
	}
	p.scheduler.mu.Unlock()

	if len(failures) > 0 {
		if !req.SkipUnsupported {
			writeJSON(w, http.StatusConflict, map[string]any{
				"error":            "preflight validation failed; no traffic was drained",
				"model":            req.Model,
				"preflight_errors": failures,
			})
			return
		}
		// Never split a single pool into half-old / half-new when switching by pool.
		if req.Pool != "" && failedPools[req.Pool] {
			writeJSON(w, http.StatusConflict, map[string]any{
				"error":            fmt.Sprintf("cannot partially switch pool %q without split-brain", req.Pool),
				"model":            req.Model,
				"preflight_errors": failures,
			})
			return
		}
		if len(passed) == 0 {
			writeJSON(w, http.StatusConflict, map[string]any{
				"error":            "no target backends passed preflight validation",
				"model":            req.Model,
				"preflight_errors": failures,
			})
			return
		}
		targets = passed
	}

	// Capture previous model per backend for automatic rollback.
	prevModels := make(map[*backend]string, len(targets))
	targetSet := make(map[*backend]bool, len(targets))
	activePools := make(map[*poolState]bool)
	p.scheduler.mu.Lock()
	for _, b := range targets {
		prevModels[b] = b.loadedModel
		targetSet[b] = true
		b.switching = true
		if ps := p.scheduler.pools[b.pool]; ps != nil {
			ps.switching = true
			activePools[ps] = true
		}
	}
	p.scheduler.mu.Unlock()
	p.notifyStream()

	clearSwitching := func() {
		p.scheduler.mu.Lock()
		for _, b := range targets {
			b.switching = false
		}
		for ps := range activePools {
			ps.switching = false
		}
		p.scheduler.mu.Unlock()
		p.notifyStream()
	}

	// Phase 2: DRAINING — wait until inflight == 0 on target backends only.
	drainDeadline := time.Now().Add(drainTimeout)
	for {
		remaining := int64(0)
		p.scheduler.mu.Lock()
		for _, b := range targets {
			remaining += b.inflight
		}
		p.scheduler.mu.Unlock()
		if remaining == 0 {
			break
		}
		if time.Now().After(drainDeadline) {
			if req.Force {
				log.Printf("router model_switch force_drain pool=%q model=%q remaining_inflight=%d", req.Pool, req.Model, remaining)
				break
			}
			clearSwitching()
			writeJSON(w, http.StatusConflict, map[string]any{
				"error":              fmt.Sprintf("drain timeout exceeded with %d inflight requests on target backends", remaining),
				"model":              req.Model,
				"remaining_inflight": remaining,
			})
			return
		}
		select {
		case <-r.Context().Done():
			clearSwitching()
			writeJSON(w, http.StatusRequestTimeout, map[string]any{"error": "switch request cancelled while draining"})
			return
		case <-time.After(25 * time.Millisecond):
		}
	}

	// Phase 3: Broadcast POST /v1/model/load concurrently to all target backends.
	loadBody, _ := json.Marshal(map[string]string{"model": req.Model})
	bTargets := make([]broadcast.Target, len(targets))
	for i, b := range targets {
		hdr := make(http.Header)
		hdr.Set("Content-Type", "application/json")
		if b.backendPassword != "" {
			hdr.Set("Authorization", "Bearer "+b.backendPassword)
		}
		bTargets[i] = broadcast.Target{Name: b.name, URL: b.baseURL, Header: hdr}
	}
	loadPolicy := broadcast.Policy{Attempts: 1, AttemptTimeout: 300 * time.Second}
	loadCtx, cancelLoad := context.WithTimeout(r.Context(), 300*time.Second)
	defer cancelLoad()

	responses := broadcast.Run(loadCtx, p.client, bTargets, broadcast.Request{
		Method: http.MethodPost,
		Path:   "/v1/model/load",
		Header: http.Header{"Content-Type": []string{"application/json"}},
		Body:   loadBody,
	}, loadPolicy, false, nil)

	outcomes := make([]backendSwitchOutcome, len(targets))
	var succeeded []*backend
	allOK := true
	for i, resp := range responses {
		b := targets[i]
		out := backendSwitchOutcome{
			Backend:       b.name,
			Pool:          b.pool,
			PreviousModel: prevModels[b],
			Status:        resp.Status,
		}
		if err := resp.Failure(); err != nil {
			out.Error = err.Error()
			allOK = false
		} else {
			var ack struct {
				ID     string `json:"id"`
				Loaded bool   `json:"loaded"`
			}
			if json.Unmarshal(resp.Body, &ack) != nil || !ack.Loaded || (ack.ID != "" && ack.ID != req.Model) {
				out.Error = "backend did not confirm requested model load"
				allOK = false
			} else {
				out.LoadedModel = req.Model
				succeeded = append(succeeded, b)
			}
		}
		outcomes[i] = out
	}

	// Phase 4: Automatic parallel rollback if any target backend failed.
	// Roll back both confirmed-loaded backends AND transport-error (Status==0, e.g. EOF/timeout)
	// backends whose server-side load may still have completed after the socket closed.
	if !allOK {
		rollbackFailed := make(map[*backend]bool)
		reloadedSet := make(map[*backend]bool, len(targets))
		for _, b := range succeeded {
			reloadedSet[b] = true
		}
		type rbJob struct {
			idx     int
			backend *backend
			prev    string
		}
		var rbJobs []rbJob
		for i, b := range targets {
			needRollback := outcomes[i].Error == "" || outcomes[i].Status == 0
			if !needRollback {
				continue
			}
			prev := prevModels[b]
			if prev == "" || prev == req.Model {
				continue
			}
			reloadedSet[b] = true
			rbJobs = append(rbJobs, rbJob{idx: i, backend: b, prev: prev})
		}
		if len(rbJobs) > 0 {
			type rbOutcome struct {
				idx int
				ok  bool
			}
			ch := make(chan rbOutcome, len(rbJobs))
			for _, job := range rbJobs {
				go func(j rbJob) {
					rbBody, _ := json.Marshal(map[string]string{"model": j.prev})
					rbHdr := http.Header{"Content-Type": []string{"application/json"}}
					if j.backend.backendPassword != "" {
						rbHdr.Set("Authorization", "Bearer "+j.backend.backendPassword)
					}
					rbCtx, rbCancel := context.WithTimeout(context.Background(), 180*time.Second)
					rbRes := broadcast.Run(rbCtx, p.client, []broadcast.Target{{Name: j.backend.name, URL: j.backend.baseURL, Header: rbHdr}}, broadcast.Request{
						Method: http.MethodPost,
						Path:   "/v1/model/load",
						Header: http.Header{"Content-Type": []string{"application/json"}},
						Body:   rbBody,
					}, broadcast.Policy{Attempts: 1, AttemptTimeout: 180 * time.Second}, false, nil)
					rbCancel()
					ok := len(rbRes) == 1 && rbRes[0].Failure() == nil
					ch <- rbOutcome{idx: j.idx, ok: ok}
				}(job)
			}
			for range rbJobs {
				res := <-ch
				b := targets[res.idx]
				if res.ok {
					outcomes[res.idx].RolledBack = true
					outcomes[res.idx].LoadedModel = prevModels[b]
				} else {
					rollbackFailed[b] = true
				}
			}
		}
		p.scheduler.mu.Lock()
		// Clear session/adapter caches for every backend whose engine may have been reloaded.
		p.scheduler.clearBackendCachesLocked(reloadedSet)
		for b := range rollbackFailed {
			b.loadedModel = req.Model
			b.mismatch = true
		}
		p.scheduler.mu.Unlock()
		clearSwitching()
		writeJSON(w, http.StatusBadGateway, map[string]any{
			"error":            "model switch failed on one or more backends; rollback attempted",
			"model":            req.Model,
			"results":          outcomes,
			"preflight_errors": failures,
			"elapsed_ms":       time.Since(started).Milliseconds(),
		})
		return
	}

	// Phase 5: Commit new model state, clear ONLY target backends' sessions & adapters, persist state.json.
	p.scheduler.mu.Lock()
	for _, b := range targets {
		b.loadedModel = req.Model
		b.mismatch = false
	}
	// Only update pool targetModel when ALL backends of that pool were switched;
	// partial backend switches via backends[] must NOT cause untouched siblings to fail drift check.
	for ps := range activePools {
		poolTotal := 0
		poolSwitched := 0
		for _, b := range p.scheduler.backends {
			if b.pool == ps.name {
				poolTotal++
				if targetSet[b] {
					poolSwitched++
				}
			}
		}
		if poolTotal > 0 && poolSwitched == poolTotal {
			ps.targetModel = req.Model
		} else if ps.targetModel != "" && ps.targetModel != req.Model {
			// Pool is now intentionally heterogeneous across backends[]; clear uniform targetModel guard.
			ps.targetModel = ""
		}
	}
	p.scheduler.clearBackendCachesLocked(targetSet)
	p.scheduler.mu.Unlock()
	clearSwitching()

	if err := p.persistState(); err != nil {
		log.Printf("router state_save_error action=model_switch error=%q", err.Error())
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"status":           "switched",
		"model":            req.Model,
		"pool":             req.Pool,
		"results":          outcomes,
		"skipped":          failures,
		"elapsed_ms":       time.Since(started).Milliseconds(),
	})
}

func (p *proxy) resolveSwitchTargets(req modelSwitchRequest) ([]*backend, []*poolState, error) {
	p.scheduler.mu.Lock()
	defer p.scheduler.mu.Unlock()

	var targets []*backend
	poolSet := make(map[*poolState]bool)

	if len(req.Backends) > 0 {
		byName := make(map[string]*backend, len(p.scheduler.backends))
		for _, b := range p.scheduler.backends {
			byName[b.name] = b
		}
		seen := make(map[string]bool, len(req.Backends))
		for _, rawName := range req.Backends {
			name := strings.TrimSpace(rawName)
			if name == "" || seen[name] {
				continue
			}
			b := byName[name]
			if b == nil {
				return nil, nil, fmt.Errorf("backend %q not found", name)
			}
			seen[name] = true
			targets = append(targets, b)
			if ps := p.scheduler.pools[b.pool]; ps != nil {
				poolSet[ps] = true
			}
		}
	} else {
		poolName := req.Pool
		if poolName == "" {
			if len(p.scheduler.pools) == 1 {
				poolName = p.scheduler.poolOrder[0]
			} else {
				return nil, nil, fmt.Errorf("pool or backends is required in multi-pool mode (available pools: %s)", strings.Join(p.scheduler.poolOrder, ", "))
			}
		}
		ps := p.scheduler.pools[poolName]
		if ps == nil {
			return nil, nil, fmt.Errorf("pool %q not found", poolName)
		}
		poolSet[ps] = true
		for _, b := range p.scheduler.backends {
			if b.pool == poolName {
				targets = append(targets, b)
			}
		}
	}

	pools := make([]*poolState, 0, len(poolSet))
	for ps := range poolSet {
		pools = append(pools, ps)
	}
	return targets, pools, nil
}

func (p *proxy) probeTargets(ctx context.Context, targets []*backend, timeout time.Duration) {
	done := make(chan struct{}, len(targets))
	for _, b := range targets {
		go func(b *backend) {
			p.probeBackend(ctx, b, timeout)
			done <- struct{}{}
		}(b)
	}
	for range targets {
		<-done
	}
}

func containsString(items []string, target string) bool {
	for _, item := range items {
		if item == target {
			return true
		}
	}
	return false
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
