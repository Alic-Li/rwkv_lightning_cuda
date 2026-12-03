package router

import (
	"fmt"
	"net/http"
	"sort"
	"strings"
	"time"
)

type backendStatusSnapshot struct {
	Name            string                `json:"name"`
	URL             string                `json:"url"`
	Pool            string                `json:"pool"`
	Weight          float64               `json:"weight"`
	Source          string                `json:"source"`
	Alive           bool                  `json:"alive"`
	State           string                `json:"state"`
	Drained         bool                  `json:"drained"`
	Switchable      bool                  `json:"switchable"`
	ModelID         string                `json:"model_id"`
	AvailableModels []string              `json:"available_models,omitempty"`
	Inflight        int64                 `json:"inflight"`
	ActiveRequests  int                   `json:"active_requests"`
	RTTMS           float64               `json:"rtt_ms"`
	PrefillTPS      float64               `json:"prefill_tps"`
	DecodeTPS       float64               `json:"decode_tps"`
	PrefixCache     prefixCacheMetrics    `json:"prefix_cache"`
	PrefillQueue    prefillQueueMetrics   `json:"prefill_queue"`
	Adapters        adapterCacheTelemetry `json:"adapters"`
	GPU             *gpuTelemetry         `json:"gpu,omitempty"`
	RequestsTotal   uint64                `json:"requests_total"`
	ErrorsTotal     uint64                `json:"errors_total"`
	AvgTTFTMS       float64               `json:"avg_ttft_ms"`
	LastError       string                `json:"last_error,omitempty"`
	LastCheck       string                `json:"last_check,omitempty"`
}

type poolStatusSnapshot struct {
	Name               string                  `json:"name"`
	Host               string                  `json:"host,omitempty"`
	Optional           bool                    `json:"optional"`
	State              string                  `json:"state"`
	Switchable         bool                    `json:"switchable"`
	TargetModel        string                  `json:"target_model,omitempty"`
	ActiveModels       []string                `json:"active_models"`
	AvailableModels    []string                `json:"available_models,omitempty"`
	HealthyBackends    int                     `json:"healthy_backends"`
	TotalBackends      int                     `json:"total_backends"`
	Inflight           int64                   `json:"inflight"`
	QueuedRequests     uint64                  `json:"queued_requests"`
	PrefillTPS         float64                 `json:"prefill_tps"`
	DecodeTPS          float64                 `json:"decode_tps"`
	PrefixCache        prefixCacheMetrics      `json:"prefix_cache"`
	FreeVRAMBytes      uint64                  `json:"free_vram_bytes"`
	TotalVRAMBytes     uint64                  `json:"total_vram_bytes"`
	GPU                gpuAggregateSummary     `json:"gpu"`
	Backends           []backendStatusSnapshot `json:"backends"`
}

type clusterStatusSnapshot struct {
	State                    string               `json:"state"`
	Version                  string               `json:"version"`
	Timestamp                string               `json:"timestamp"`
	ActiveModels             []string             `json:"active_models"`
	HealthyBackends          int                  `json:"healthy_backends"`
	TotalBackends            int                  `json:"total_backends"`
	RequiredHealthyBackends  int                  `json:"required_healthy_backends"`
	RequiredTotalBackends    int                  `json:"required_total_backends"`
	TotalInflight            int64                `json:"total_inflight"`
	TotalQueued              uint64               `json:"total_queued"`
	GlobalPrefillTPS         float64              `json:"global_prefill_tps"`
	GlobalDecodeTPS          float64              `json:"global_decode_tps"`
	GlobalPrefixCache        prefixCacheMetrics   `json:"global_prefix_cache"`
	FreeVRAMBytes            uint64               `json:"free_vram_bytes"`
	TotalVRAMBytes           uint64               `json:"total_vram_bytes"`
	GPU                      gpuAggregateSummary  `json:"gpu"`
	ActiveSessions           int                  `json:"active_sessions"`
	RegisteredAdapters       []string             `json:"registered_adapters"`
	Pools                    []poolStatusSnapshot `json:"pools"`
}

type gpuPowerKey struct {
	host   string
	serial string
}

type gpuAggregator struct {
	deviceCount int
	utilSum     float64
	utilCount   int
	maxTemp     float64
	hasTemp     bool
	maxMemTemp  float64
	hasMemTemp  bool
	seenBoards  map[gpuPowerKey]bool
	powerSum    float64
	hasPower    bool
	capSum      float64
	hasCap      bool
}

func newGPUAggregator() *gpuAggregator {
	return &gpuAggregator{seenBoards: make(map[gpuPowerKey]bool)}
}

func (a *gpuAggregator) add(host, nodeName string, g *gpuTelemetry) {
	if g == nil {
		return
	}
	a.deviceCount++
	if g.UtilizationPct != nil {
		a.utilSum += *g.UtilizationPct
		a.utilCount++
	}
	if g.TempC != nil {
		if !a.hasTemp || *g.TempC > a.maxTemp {
			a.maxTemp = *g.TempC
			a.hasTemp = true
		}
	}
	if g.MemTempC != nil {
		if !a.hasMemTemp || *g.MemTempC > a.maxMemTemp {
			a.maxMemTemp = *g.MemTempC
			a.hasMemTemp = true
		}
	}
	// Only aggregate power when the device reports a real wattage measurement
	// (secondary MI250 GCDs leave power_watts nil with power_scope="shared"),
	// and deduplicate by (host, board_serial) so a physical board is never double-counted.
	if g.PowerWatts != nil {
		serial := strings.TrimSpace(g.BoardSerial)
		if serial == "" {
			serial = strings.TrimSpace(g.PCIBusID)
		}
		if serial == "" {
			serial = nodeName
		}
		key := gpuPowerKey{host: host, serial: serial}
		if !a.seenBoards[key] {
			a.seenBoards[key] = true
			a.powerSum += *g.PowerWatts
			a.hasPower = true
			if g.PowerCapWatts != nil && *g.PowerCapWatts > 0 {
				a.capSum += *g.PowerCapWatts
				a.hasCap = true
			}
		}
	}
}

func (a *gpuAggregator) summary() gpuAggregateSummary {
	if a.deviceCount == 0 {
		return gpuAggregateSummary{}
	}
	out := gpuAggregateSummary{
		Available:   true,
		DeviceCount: a.deviceCount,
		BoardCount:  len(a.seenBoards),
	}
	if a.utilCount > 0 {
		v := a.utilSum / float64(a.utilCount)
		out.AvgUtilPct = &v
	}
	if a.hasTemp {
		v := a.maxTemp
		out.MaxTempC = &v
	}
	if a.hasMemTemp {
		v := a.maxMemTemp
		out.MaxMemTempC = &v
	}
	if a.hasPower {
		v := a.powerSum
		out.TotalPowerWatts = &v
	}
	if a.hasCap {
		v := a.capSum
		out.TotalPowerCapW = &v
	}
	return out
}

func (p *proxy) buildClusterSnapshot() clusterStatusSnapshot {
	p.scheduler.mu.Lock()
	defer p.scheduler.mu.Unlock()

	now := time.Now()
	p.scheduler.evictExpiredSessionsLocked(now)

	poolOrder := p.scheduler.poolOrder
	if len(poolOrder) == 0 {
		// Handle legacy tests that construct scheduler without pools.
		seen := make(map[string]bool)
		for _, b := range p.scheduler.backends {
			pn := b.pool
			if pn == "" {
				pn = "default"
			}
			if !seen[pn] {
				seen[pn] = true
				poolOrder = append(poolOrder, pn)
			}
		}
	}

	clusterActiveModels := make(map[string]bool)
	var pools []poolStatusSnapshot
	var (
		totalHealthy, totalCount               int
		reqHealthy, reqTotal                   int
		anyRequiredPoolEmpty                   bool
		anySwitching                           bool
		totalInflight                          int64
		totalQueued                            uint64
		globalPrefillTPS, globalDecodeTPS      float64
		globalFreeVRAM, globalTotalVRAM        uint64
		globalHits, globalMisses, globalEvict  uint64
		globalUsedSlots, globalCapSlots        uint64
		globalPromptTok, globalCachedTok       uint64
		globalPrefixAvail                      bool
	)
	globalGPU := newGPUAggregator()

	for _, pname := range poolOrder {
		ps := p.scheduler.pools[pname]
		var (
			pHost       string
			pOptional   bool
			pTarget     string
			pSwitching  bool
		)
		if ps != nil {
			pHost = ps.host
			pOptional = ps.optional
			pTarget = ps.targetModel
			pSwitching = ps.switching
		}
		if pSwitching {
			anySwitching = true
		}

		pActiveModels := make(map[string]bool)
		pAvailModels := make(map[string]bool)
		pGPU := newGPUAggregator()
		var (
			pBackends                              []backendStatusSnapshot
			pHealthy, pTotal                       int
			pAllSwitchable                         = true
			pInflight                              int64
			pQueued                                uint64
			pPrefillTPS, pDecodeTPS                float64
			pFreeVRAM, pTotalVRAM                  uint64
			pHits, pMisses, pEvict                 uint64
			pUsedSlots, pCapSlots                  uint64
			pPromptTok, pCachedTok                 uint64
			pPrefixAvail                           bool
		)

		for _, b := range p.scheduler.backends {
			bp := b.pool
			if bp == "" {
				bp = "default"
			}
			if bp != pname {
				continue
			}
			pTotal++
			totalCount++
			if !pOptional {
				reqTotal++
			}
			st := b.effectiveStateLocked(now)
			healthy := (st == circuitClosed || st == circuitHalfOpen) && (!b.probedOnce || b.alive)
			if healthy {
				pHealthy++
				totalHealthy++
				if !pOptional {
					reqHealthy++
				}
			}
			sw := b.effectiveSwitchableLocked(ps)
			if !sw {
				pAllSwitchable = false
			}
			if b.loadedModel != "" {
				pActiveModels[b.loadedModel] = true
				clusterActiveModels[b.loadedModel] = true
			}
			for _, m := range b.availableModels {
				pAvailModels[m] = true
			}

			prefillTPS := b.throughput.PrefillTPS
			decodeTPS := b.throughput.DecodeTPS
			if !b.throughput.Available {
				prefillTPS = b.gwStats.EstPrefillTPS
				decodeTPS = b.gwStats.EstDecodeTPS
			}

			avgTTFT := 0.0
			if b.gwStats.TTFTCount > 0 {
				avgTTFT = b.gwStats.TTFTSumMS / float64(b.gwStats.TTFTCount)
			}
			src := "dynamic"
			if b.fromConfig {
				src = "config"
			}
			lastCheck := ""
			if !b.lastCheck.IsZero() {
				lastCheck = b.lastCheck.UTC().Format(time.RFC3339)
			}

			pBackends = append(pBackends, backendStatusSnapshot{
				Name:            b.name,
				URL:             b.baseURL.String(),
				Pool:            pname,
				Weight:          b.weight,
				Source:          src,
				Alive:           b.alive || !b.probedOnce,
				State:           st,
				Drained:         b.drained,
				Switchable:      sw,
				ModelID:         b.loadedModel,
				AvailableModels: b.availableModels,
				Inflight:        b.inflight,
				ActiveRequests:  b.activeReqsCount,
				RTTMS:           b.rttMS,
				PrefillTPS:      prefillTPS,
				DecodeTPS:       decodeTPS,
				PrefixCache:     b.prefixCache,
				PrefillQueue:    b.prefillQueue,
				Adapters:        b.adapterStats,
				GPU:             cloneGPUTelemetry(b.gpu),
				RequestsTotal:   b.gwStats.RequestsTotal,
				ErrorsTotal:     b.gwStats.ErrorsTotal,
				AvgTTFTMS:       avgTTFT,
				LastError:       b.lastError,
				LastCheck:       lastCheck,
			})

			if b.alive && b.gpu != nil {
				gpuHost := pHost
				if gpuHost == "" && b.baseURL != nil {
					gpuHost = b.baseURL.Hostname()
				}
				pGPU.add(gpuHost, b.name, b.gpu)
				globalGPU.add(gpuHost, b.name, b.gpu)
			}

			pInflight += b.inflight
			pQueued += b.prefillQueue.QueuedRequests
			pPrefillTPS += prefillTPS
			pDecodeTPS += decodeTPS
			pFreeVRAM += b.prefillQueue.FreeVRAMBytes
			pTotalVRAM += b.prefillQueue.TotalVRAMBytes
			if b.prefixCache.Available {
				pPrefixAvail = true
				pHits += b.prefixCache.Hits
				pMisses += b.prefixCache.Misses
				pEvict += b.prefixCache.Evictions
				pUsedSlots += b.prefixCache.UsedSlots
				pCapSlots += b.prefixCache.CapacitySlots
			}
			if b.throughput.Available {
				pPromptTok += b.throughput.PromptTokens
				pCachedTok += b.throughput.CachedPromptTokens
			}
		}

		pState := "ready"
		if pSwitching {
			pState = "switching"
		} else if pHealthy == 0 {
			if pOptional {
				pState = "offline_optional"
			} else {
				pState = "unhealthy"
				anyRequiredPoolEmpty = true
			}
		} else if pHealthy < pTotal {
			pState = "degraded"
		}

		pPC := prefixCacheMetrics{
			Available:     pPrefixAvail,
			Hits:          pHits,
			Misses:        pMisses,
			Evictions:     pEvict,
			UsedSlots:     pUsedSlots,
			CapacitySlots: pCapSlots,
		}
		if pHits+pMisses > 0 {
			pPC.ReqHitRatio = float64(pHits) / float64(pHits+pMisses)
		}
		if pPromptTok > 0 {
			pPC.TokenHitRatio = float64(pCachedTok) / float64(pPromptTok)
		}

		pools = append(pools, poolStatusSnapshot{
			Name:            pname,
			Host:            pHost,
			Optional:        pOptional,
			State:           pState,
			Switchable:      pTotal > 0 && pAllSwitchable,
			TargetModel:     pTarget,
			ActiveModels:    sortedKeys(pActiveModels),
			AvailableModels: sortedKeys(pAvailModels),
			HealthyBackends: pHealthy,
			TotalBackends:   pTotal,
			Inflight:        pInflight,
			QueuedRequests:  pQueued,
			PrefillTPS:      pPrefillTPS,
			DecodeTPS:       pDecodeTPS,
			PrefixCache:     pPC,
			FreeVRAMBytes:   pFreeVRAM,
			TotalVRAMBytes:  pTotalVRAM,
			GPU:             pGPU.summary(),
			Backends:        pBackends,
		})

		totalInflight += pInflight
		totalQueued += pQueued
		globalPrefillTPS += pPrefillTPS
		globalDecodeTPS += pDecodeTPS
		globalFreeVRAM += pFreeVRAM
		globalTotalVRAM += pTotalVRAM
		if pPrefixAvail {
			globalPrefixAvail = true
			globalHits += pHits
			globalMisses += pMisses
			globalEvict += pEvict
			globalUsedSlots += pUsedSlots
			globalCapSlots += pCapSlots
		}
		globalPromptTok += pPromptTok
		globalCachedTok += pCachedTok
	}

	gPC := prefixCacheMetrics{
		Available:     globalPrefixAvail,
		Hits:          globalHits,
		Misses:        globalMisses,
		Evictions:     globalEvict,
		UsedSlots:     globalUsedSlots,
		CapacitySlots: globalCapSlots,
	}
	if globalHits+globalMisses > 0 {
		gPC.ReqHitRatio = float64(globalHits) / float64(globalHits+globalMisses)
	}
	if globalPromptTok > 0 {
		gPC.TokenHitRatio = float64(globalCachedTok) / float64(globalPromptTok)
	}

	var adapters []string
	for id, entry := range p.scheduler.adapters {
		if entry != nil && !entry.deleted {
			adapters = append(adapters, id)
		}
	}
	sort.Strings(adapters)

	clusterState := "ready"
	if totalHealthy == 0 || (anyRequiredPoolEmpty && !anySwitching) {
		clusterState = "unhealthy"
	} else if anySwitching {
		clusterState = "switching"
	} else if (reqTotal > 0 && reqHealthy < reqTotal) || (reqTotal == 0 && totalHealthy < totalCount) {
		clusterState = "degraded"
	}

	return clusterStatusSnapshot{
		State:                   clusterState,
		Version:                 versionLine(),
		Timestamp:               now.UTC().Format(time.RFC3339),
		ActiveModels:            sortedKeys(clusterActiveModels),
		HealthyBackends:         totalHealthy,
		TotalBackends:           totalCount,
		RequiredHealthyBackends: reqHealthy,
		RequiredTotalBackends:   reqTotal,
		TotalInflight:           totalInflight,
		TotalQueued:             totalQueued,
		GlobalPrefillTPS:        globalPrefillTPS,
		GlobalDecodeTPS:         globalDecodeTPS,
		GlobalPrefixCache:       gPC,
		FreeVRAMBytes:           globalFreeVRAM,
		TotalVRAMBytes:          globalTotalVRAM,
		GPU:                     globalGPU.summary(),
		ActiveSessions:          len(p.scheduler.sessions),
		RegisteredAdapters:      adapters,
		Pools:                   pools,
	}
}

func (p *proxy) serveGatewayHealthz(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		w.Header().Set("Allow", "GET, HEAD")
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	snap := p.buildClusterSnapshot()
	code := http.StatusOK
	if snap.State == "unhealthy" {
		code = http.StatusServiceUnavailable
	}
	poolStates := make(map[string]any, len(snap.Pools))
	for _, ps := range snap.Pools {
		poolStates[ps.Name] = map[string]any{
			"state":            ps.State,
			"optional":         ps.optionalFlag(),
			"healthy_backends": ps.HealthyBackends,
			"total_backends":   ps.TotalBackends,
			"active_models":    ps.ActiveModels,
		}
	}
	writeJSON(w, code, map[string]any{
		"state":                     snap.State,
		"active_models":             snap.ActiveModels,
		"healthy_backends":          snap.HealthyBackends,
		"total_backends":            snap.TotalBackends,
		"required_healthy_backends": snap.RequiredHealthyBackends,
		"required_total_backends":   snap.RequiredTotalBackends,
		"pools":                     poolStates,
	})
}

func (ps poolStatusSnapshot) optionalFlag() bool { return ps.Optional }

func (p *proxy) buildStatusPayload() map[string]any {
	snap := p.buildClusterSnapshot()
	return map[string]any{
		"cluster": map[string]any{
			"state":                     snap.State,
			"version":                   snap.Version,
			"timestamp":                 snap.Timestamp,
			"active_models":             snap.ActiveModels,
			"healthy_backends":          snap.HealthyBackends,
			"total_backends":            snap.TotalBackends,
			"required_healthy_backends": snap.RequiredHealthyBackends,
			"required_total_backends":   snap.RequiredTotalBackends,
			"total_inflight":            snap.TotalInflight,
			"total_queued":              snap.TotalQueued,
			"global_prefill_tps":        snap.GlobalPrefillTPS,
			"global_decode_tps":         snap.GlobalDecodeTPS,
			"global_prefix_cache":       snap.GlobalPrefixCache,
			"free_vram_bytes":           snap.FreeVRAMBytes,
			"total_vram_bytes":          snap.TotalVRAMBytes,
			"gpu":                       snap.GPU,
			"active_sessions":           snap.ActiveSessions,
			"registered_adapters":       snap.RegisteredAdapters,
		},
		"pools": snap.Pools,
	}
}

func (p *proxy) serveGatewayStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	writeJSON(w, http.StatusOK, p.buildStatusPayload())
}

func (p *proxy) serveGatewayMetrics(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	snap := p.buildClusterSnapshot()
	var sb strings.Builder

	sb.WriteString("# HELP rwkv_gw_global_tps Cluster aggregate token throughput (tokens/sec).\n")
	sb.WriteString("# TYPE rwkv_gw_global_tps gauge\n")
	fmt.Fprintf(&sb, "rwkv_gw_global_tps{phase=\"prefill\"} %.4f\n", snap.GlobalPrefillTPS)
	fmt.Fprintf(&sb, "rwkv_gw_global_tps{phase=\"decode\"} %.4f\n", snap.GlobalDecodeTPS)

	sb.WriteString("# HELP rwkv_gw_global_prefix_cache_hit_ratio Cluster prefix cache hit ratio.\n")
	sb.WriteString("# TYPE rwkv_gw_global_prefix_cache_hit_ratio gauge\n")
	fmt.Fprintf(&sb, "rwkv_gw_global_prefix_cache_hit_ratio{unit=\"token\"} %.6f\n", snap.GlobalPrefixCache.TokenHitRatio)
	fmt.Fprintf(&sb, "rwkv_gw_global_prefix_cache_hit_ratio{unit=\"request\"} %.6f\n", snap.GlobalPrefixCache.ReqHitRatio)

	sb.WriteString("# HELP rwkv_gw_active_sessions Number of tracked sticky sessions.\n")
	sb.WriteString("# TYPE rwkv_gw_active_sessions gauge\n")
	fmt.Fprintf(&sb, "rwkv_gw_active_sessions %d\n", snap.ActiveSessions)

	sb.WriteString("# HELP rwkv_gw_pool_up Pool availability (1=ready/degraded, 0=offline/unhealthy).\n")
	sb.WriteString("# TYPE rwkv_gw_pool_up gauge\n")
	sb.WriteString("# HELP rwkv_gw_pool_switchable Whether all nodes in pool support dynamic model switching.\n")
	sb.WriteString("# TYPE rwkv_gw_pool_switchable gauge\n")
	sb.WriteString("# HELP rwkv_gw_pool_tps Pool aggregate token throughput (tokens/sec).\n")
	sb.WriteString("# TYPE rwkv_gw_pool_tps gauge\n")

	for _, ps := range snap.Pools {
		up := 0
		if ps.HealthyBackends > 0 {
			up = 1
		}
		sw := 0
		if ps.Switchable {
			sw = 1
		}
		opt := "false"
		if ps.Optional {
			opt = "true"
		}
		fmt.Fprintf(&sb, "rwkv_gw_pool_up{pool=%q,host=%q,optional=%q} %d\n", ps.Name, ps.Host, opt, up)
		fmt.Fprintf(&sb, "rwkv_gw_pool_switchable{pool=%q,host=%q} %d\n", ps.Name, ps.Host, sw)
		fmt.Fprintf(&sb, "rwkv_gw_pool_tps{pool=%q,host=%q,phase=\"prefill\"} %.4f\n", ps.Name, ps.Host, ps.PrefillTPS)
		fmt.Fprintf(&sb, "rwkv_gw_pool_tps{pool=%q,host=%q,phase=\"decode\"} %.4f\n", ps.Name, ps.Host, ps.DecodeTPS)
	}

	sb.WriteString("# HELP rwkv_gw_backend_up Backend reachability (1=up, 0=down).\n")
	sb.WriteString("# TYPE rwkv_gw_backend_up gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_circuit_state Backend circuit state (0=closed, 1=half_open, 2=open, 3=draining/switching/mismatch).\n")
	sb.WriteString("# TYPE rwkv_gw_backend_circuit_state gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_inflight Active inflight batch slots on backend.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_inflight gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_tps Backend token throughput (tokens/sec).\n")
	sb.WriteString("# TYPE rwkv_gw_backend_tps gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_prefix_cache_hit_ratio Backend prefix cache hit ratio.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_prefix_cache_hit_ratio gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_prefix_cache_slots Backend prefix cache slots.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_prefix_cache_slots gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_vram_bytes Backend VRAM bytes.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_vram_bytes gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_prefill_queue_depth Backend queued prefill requests.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_prefill_queue_depth gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_requests_total Total proxied requests to backend.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_requests_total counter\n")
	sb.WriteString("# HELP rwkv_gw_backend_errors_total Total failed proxied requests to backend.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_errors_total counter\n")
	sb.WriteString("# HELP rwkv_gw_backend_gpu_utilization_pct Physical GPU compute utilization percent.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_gpu_utilization_pct gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_gpu_temp_celsius Physical GPU edge/core temperature in Celsius.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_gpu_temp_celsius gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_gpu_mem_temp_celsius Physical GPU memory/HBM temperature in Celsius.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_gpu_mem_temp_celsius gauge\n")
	sb.WriteString("# HELP rwkv_gw_backend_gpu_power_watts Physical GPU board/device power draw in Watts.\n")
	sb.WriteString("# TYPE rwkv_gw_backend_gpu_power_watts gauge\n")

	for _, ps := range snap.Pools {
		for _, b := range ps.Backends {
			labels := fmt.Sprintf("pool=%q,host=%q,node=%q,model=%q", ps.Name, ps.Host, b.Name, b.ModelID)
			up := 0
			if b.Alive && (b.State == circuitClosed || b.State == circuitHalfOpen) {
				up = 1
			}
			cState := 0
			switch b.State {
			case circuitHalfOpen:
				cState = 1
			case circuitOpen:
				cState = 2
			case "draining", "switching", "mismatch":
				cState = 3
			}
			fmt.Fprintf(&sb, "rwkv_gw_backend_up{%s} %d\n", labels, up)
			fmt.Fprintf(&sb, "rwkv_gw_backend_circuit_state{%s} %d\n", labels, cState)
			fmt.Fprintf(&sb, "rwkv_gw_backend_inflight{%s} %d\n", labels, b.Inflight)
			fmt.Fprintf(&sb, "rwkv_gw_backend_tps{%s,phase=\"prefill\"} %.4f\n", labels, b.PrefillTPS)
			fmt.Fprintf(&sb, "rwkv_gw_backend_tps{%s,phase=\"decode\"} %.4f\n", labels, b.DecodeTPS)
			fmt.Fprintf(&sb, "rwkv_gw_backend_prefix_cache_hit_ratio{%s,unit=\"token\"} %.6f\n", labels, b.PrefixCache.TokenHitRatio)
			fmt.Fprintf(&sb, "rwkv_gw_backend_prefix_cache_hit_ratio{%s,unit=\"request\"} %.6f\n", labels, b.PrefixCache.ReqHitRatio)
			fmt.Fprintf(&sb, "rwkv_gw_backend_prefix_cache_slots{%s,state=\"used\"} %d\n", labels, b.PrefixCache.UsedSlots)
			fmt.Fprintf(&sb, "rwkv_gw_backend_prefix_cache_slots{%s,state=\"capacity\"} %d\n", labels, b.PrefixCache.CapacitySlots)
			fmt.Fprintf(&sb, "rwkv_gw_backend_vram_bytes{%s,state=\"free\"} %d\n", labels, b.PrefillQueue.FreeVRAMBytes)
			fmt.Fprintf(&sb, "rwkv_gw_backend_vram_bytes{%s,state=\"total\"} %d\n", labels, b.PrefillQueue.TotalVRAMBytes)
			fmt.Fprintf(&sb, "rwkv_gw_backend_prefill_queue_depth{%s} %d\n", labels, b.PrefillQueue.QueuedRequests)
			fmt.Fprintf(&sb, "rwkv_gw_backend_requests_total{%s} %d\n", labels, b.RequestsTotal)
			fmt.Fprintf(&sb, "rwkv_gw_backend_errors_total{%s} %d\n", labels, b.ErrorsTotal)
			if b.GPU != nil {
				if b.GPU.UtilizationPct != nil {
					fmt.Fprintf(&sb, "rwkv_gw_backend_gpu_utilization_pct{%s} %.2f\n", labels, *b.GPU.UtilizationPct)
				}
				if b.GPU.TempC != nil {
					fmt.Fprintf(&sb, "rwkv_gw_backend_gpu_temp_celsius{%s} %.2f\n", labels, *b.GPU.TempC)
				}
				if b.GPU.MemTempC != nil {
					fmt.Fprintf(&sb, "rwkv_gw_backend_gpu_mem_temp_celsius{%s} %.2f\n", labels, *b.GPU.MemTempC)
				}
				if b.GPU.PowerWatts != nil {
					fmt.Fprintf(&sb, "rwkv_gw_backend_gpu_power_watts{%s} %.2f\n", labels, *b.GPU.PowerWatts)
				}
			}
		}
	}

	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write([]byte(sb.String()))
}

func (p *proxy) serveAggregatedModels(w http.ResponseWriter, r *http.Request) bool {
	if r.Method != http.MethodGet {
		return false
	}
	p.scheduler.mu.Lock()
	now := time.Now()
	type modelAgg struct {
		pools           map[string]bool
		switchablePools map[string]bool
		healthy         int
	}
	agg := make(map[string]*modelAgg)
	anyProbed := false
	for _, b := range p.scheduler.backends {
		if b.probedOnce {
			anyProbed = true
		}
		if b.loadedModel == "" {
			continue
		}
		st := b.effectiveStateLocked(now)
		if (st != circuitClosed && st != circuitHalfOpen) || (b.probedOnce && !b.alive) {
			continue
		}
		entry := agg[b.loadedModel]
		if entry == nil {
			entry = &modelAgg{
				pools:           make(map[string]bool),
				switchablePools: make(map[string]bool),
			}
			agg[b.loadedModel] = entry
		}
		entry.healthy++
		entry.pools[b.pool] = true
		if b.effectiveSwitchableLocked(p.scheduler.pools[b.pool]) {
			entry.switchablePools[b.pool] = true
		}
	}
	p.scheduler.mu.Unlock()

	// If no probes have run and no models are cached yet (e.g. legacy passthrough tests), let normal proxy handle it.
	if !anyProbed || len(agg) == 0 {
		return false
	}

	modelIDs := make([]string, 0, len(agg))
	for id := range agg {
		modelIDs = append(modelIDs, id)
	}
	sort.Strings(modelIDs)

	created := now.Unix()
	data := make([]map[string]any, 0, len(modelIDs))
	for _, id := range modelIDs {
		a := agg[id]
		data = append(data, map[string]any{
			"id":               id,
			"object":           "model",
			"created":          created,
			"owned_by":         "rwkv_lighting_cuda",
			"pools":            sortedKeys(a.pools),
			"healthy_backends": a.healthy,
			"switchable_pools": sortedKeys(a.switchablePools),
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   data,
	})
	return true
}

func (p *proxy) recordGatewayRequest(b *backend, ttft time.Duration, total time.Duration, errored bool, estPromptTok, estDecodeTok uint64) {
	now := time.Now()
	p.scheduler.mu.Lock()
	defer p.scheduler.mu.Unlock()
	b.gwStats.RequestsTotal++
	if errored {
		b.gwStats.ErrorsTotal++
	}
	if ttft > 0 {
		b.gwStats.TTFTCount++
		b.gwStats.TTFTSumMS += float64(ttft.Microseconds()) / 1000.0
	}
	if total > 0 {
		b.gwStats.LatencyCount++
		b.gwStats.LatencySumMS += float64(total.Microseconds()) / 1000.0
	}
	b.gwStats.PromptTokens += estPromptTok
	b.gwStats.DecodeTokens += estDecodeTok
	if b.gwStats.WindowStarted.IsZero() {
		b.gwStats.WindowStarted = now
	}
	b.gwStats.WindowPrefill += estPromptTok
	b.gwStats.WindowDecode += estDecodeTok
	elapsed := now.Sub(b.gwStats.WindowStarted).Seconds()
	if elapsed >= 2.0 {
		b.gwStats.EstPrefillTPS = float64(b.gwStats.WindowPrefill) / elapsed
		b.gwStats.EstDecodeTPS = float64(b.gwStats.WindowDecode) / elapsed
		b.gwStats.WindowStarted = now
		b.gwStats.WindowPrefill = 0
		b.gwStats.WindowDecode = 0
	}
}
