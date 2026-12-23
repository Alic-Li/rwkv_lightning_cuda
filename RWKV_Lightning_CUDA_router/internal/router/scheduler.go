package router

import (
	"fmt"
	"math"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	circuitClosed   = "closed"
	circuitOpen     = "open"
	circuitHalfOpen = "half_open"
)

type routeError struct {
	status int
	msg    string
}

func (e *routeError) Error() string { return e.msg }

type prefillQueueMetrics struct {
	HardMaxBSZ       int    `json:"hard_max_bsz"`
	DynamicMaxBSZ    int    `json:"dynamic_max_bsz"`
	ReservedBSZ      int    `json:"reserved_bsz"`
	AvailableBSZ     int    `json:"available_bsz"`
	QueuedRequests   uint64 `json:"queued_requests"`
	FreeVRAMBytes    uint64 `json:"free_vram_bytes"`
	TotalVRAMBytes   uint64 `json:"total_vram_bytes"`
	ReserveVRAMBytes uint64 `json:"reserve_vram_bytes"`
	BytesPerBSZ      uint64 `json:"bytes_per_bsz"`
}

type prefixCacheMetrics struct {
	Available     bool    `json:"available"`
	Hits          uint64  `json:"hits"`
	Misses        uint64  `json:"misses"`
	Evictions     uint64  `json:"evictions"`
	UsedSlots     uint64  `json:"used_slots"`
	CapacitySlots uint64  `json:"capacity_slots"`
	TokenHitRatio float64 `json:"token_hit_ratio"`
	ReqHitRatio   float64 `json:"req_hit_ratio"`
}

type throughputCounters struct {
	Available           bool
	PromptTokens        uint64
	CachedPromptTokens  uint64
	GeneratedTokens     uint64
	PrefillMS           float64
	DecodeMS            float64
	SampledAt           time.Time
	PrefillTPS          float64
	DecodeTPS           float64
	WindowTokenHitRatio float64
	WindowReqHitRatio   float64
	PrevHits            uint64
	PrevMisses          uint64
}

type adapterCacheTelemetry struct {
	GPUHits      uint64  `json:"gpu_hits"`
	GPUMisses    uint64  `json:"gpu_misses"`
	GPUBytes     uint64  `json:"gpu_bytes"`
	GPUPeakBytes uint64  `json:"gpu_peak_bytes"`
	RAMBytes     uint64  `json:"ram_bytes"`
	RAMHits      uint64  `json:"ram_hits"`
	H2DMS        float64 `json:"h2d_ms"`
	Uploads      uint64  `json:"uploads"`
}

type gpuTelemetry struct {
	PCIBusID       string   `json:"pci_bus_id,omitempty"`
	BoardSerial    string   `json:"board_serial,omitempty"`
	VRAMUsedBytes  uint64   `json:"vram_used_bytes,omitempty"`
	VRAMTotalBytes uint64   `json:"vram_total_bytes,omitempty"`
	UtilizationPct *float64 `json:"utilization_pct"`
	TempC          *float64 `json:"temp_c"`
	JunctionTempC  *float64 `json:"junction_temp_c"`
	MemTempC       *float64 `json:"mem_temp_c"`
	PowerWatts     *float64 `json:"power_watts"`
	PowerCapWatts  *float64 `json:"power_cap_watts"`
	PowerScope     string   `json:"power_scope,omitempty"`
}

func cloneGPUTelemetry(g *gpuTelemetry) *gpuTelemetry {
	if g == nil {
		return nil
	}
	cp := *g
	clonePtr := func(p *float64) *float64 {
		if p == nil {
			return nil
		}
		v := *p
		return &v
	}
	cp.UtilizationPct = clonePtr(g.UtilizationPct)
	cp.TempC = clonePtr(g.TempC)
	cp.JunctionTempC = clonePtr(g.JunctionTempC)
	cp.MemTempC = clonePtr(g.MemTempC)
	cp.PowerWatts = clonePtr(g.PowerWatts)
	cp.PowerCapWatts = clonePtr(g.PowerCapWatts)
	return &cp
}

type gpuAggregateSummary struct {
	Available       bool     `json:"available"`
	DeviceCount     int      `json:"device_count"`
	BoardCount      int      `json:"board_count"`
	AvgUtilPct      *float64 `json:"avg_utilization_pct"`
	MaxTempC        *float64 `json:"max_temp_c"`
	MaxMemTempC     *float64 `json:"max_mem_temp_c"`
	TotalPowerWatts *float64 `json:"total_power_watts"`
	TotalPowerCapW  *float64 `json:"total_power_cap_watts"`
}

type gatewayRequestTelemetry struct {
	RequestsTotal  uint64
	ErrorsTotal    uint64
	TTFTCount      uint64
	TTFTSumMS      float64
	LatencyCount   uint64
	LatencySumMS   float64
	PromptTokens   uint64
	DecodeTokens   uint64
	WindowStarted  time.Time
	WindowDecode   uint64
	WindowPrefill  uint64
	EstDecodeTPS   float64
	EstPrefillTPS  float64
}

type poolState struct {
	name            string
	host            string
	switchable      string // auto | true | false
	optional        bool
	defaultWeight   float64
	backendPassword string
	modelAliases    map[string]string
	targetModel     string
	switching       bool
	switchMu        sync.Mutex
}

type backend struct {
	name            string
	baseURL         *url.URL
	pool            string
	weight          float64
	switchableCfg   string // auto | true | false
	backendPassword string
	passwordEnv     string
	fromConfig      bool

	inflight  int64
	unhealthy time.Time

	drained   bool
	switching bool
	mismatch  bool

	circuitState          string
	consecutiveFailures   int
	halfOpenSuccesses     int
	halfOpenProbeInflight bool
	currentCooldown       time.Duration

	alive           bool
	probedOnce      bool
	lastCheck       time.Time
	lastError       string
	rttMS           float64
	loadedModel     string
	availableModels []string
	dynamicLoading  bool
	activeReqsCount int
	prefillQueue    prefillQueueMetrics
	prefixCache     prefixCacheMetrics
	throughput      throughputCounters
	adapterStats    adapterCacheTelemetry
	gpu             *gpuTelemetry
	gwStats         gatewayRequestTelemetry
}

func (b *backend) effectiveSwitchableLocked(ps *poolState) bool {
	cfg := b.switchableCfg
	if cfg == "" && ps != nil {
		cfg = ps.switchable
	}
	switch cfg {
	case switchableTrue:
		return true
	case switchableFalse:
		return false
	default:
		return b.dynamicLoading || len(b.availableModels) > 0
	}
}

func (b *backend) effectiveStateLocked(now time.Time) string {
	if b.switching {
		return "switching"
	}
	if b.drained {
		return "draining"
	}
	if b.mismatch {
		return "mismatch"
	}
	if b.circuitState == circuitOpen {
		if !now.Before(b.unhealthy) {
			return circuitHalfOpen
		}
		return circuitOpen
	}
	if b.circuitState == circuitHalfOpen {
		return circuitHalfOpen
	}
	if b.circuitState == "" && now.Before(b.unhealthy) {
		return circuitOpen
	}
	return circuitClosed
}

type routeRequest struct {
	bsz            int64
	session        string
	stateID        string
	adapterID      string
	adapterVersion string
	pool           string
	model          string
	exclude        map[*backend]bool
}

type scheduler struct {
	mu               sync.Mutex
	backends         []*backend
	pools            map[string]*poolState
	poolOrder        []string
	defaultPool      string
	modelRoutingMode string
	baseConfigNames  map[string]bool

	next             uint64
	sessions         map[string]*backend
	sessionAt        map[string]time.Time
	sessionTTL       time.Duration
	sessionMax       int
	cooldown         time.Duration
	maxCooldown      time.Duration
	circuitThreshold int

	states       map[string]*statePlacement
	stateEpoch   uint64
	adapters     map[string]*adapterPlacement
	adapterEpoch uint64
}

func (s *scheduler) acquire(bsz int64, session, stateID string) (*backend, func(), error) {
	return s.acquireWithAdapter(bsz, session, stateID, "", "")
}

func (s *scheduler) acquireWithAdapter(bsz int64, session, stateID, adapterID, adapterVersion string) (*backend, func(), error) {
	return s.acquireRoute(routeRequest{
		bsz:            bsz,
		session:        session,
		stateID:        stateID,
		adapterID:      adapterID,
		adapterVersion: adapterVersion,
	})
}

func (s *scheduler) resolveAlias(poolName, model string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.resolveAliasLocked(poolName, model)
}

func (s *scheduler) resolveAliasLocked(poolName, model string) string {
	if model == "" {
		return ""
	}
	if poolName != "" {
		if ps := s.pools[poolName]; ps != nil {
			if mapped, ok := ps.modelAliases[model]; ok && mapped != "" {
				return mapped
			}
		}
	}
	for _, name := range s.poolOrder {
		if ps := s.pools[name]; ps != nil {
			if mapped, ok := ps.modelAliases[model]; ok && mapped != "" {
				return mapped
			}
		}
	}
	return model
}

func (s *scheduler) isCircuitEligibleLocked(b *backend, now time.Time) (bool, bool) {
	if b.drained || b.switching || b.mismatch {
		return false, false
	}
	switch b.circuitState {
	case circuitOpen:
		if now.Before(b.unhealthy) {
			return false, false
		}
		// Cooldown expired: transition to half-open and allow a single probe request.
		b.circuitState = circuitHalfOpen
		b.halfOpenSuccesses = 0
		b.halfOpenProbeInflight = false
		return true, true
	case circuitHalfOpen:
		if b.halfOpenProbeInflight {
			return false, false
		}
		return true, true
	default:
		// Legacy behavior when circuitState is empty (direct struct literals in unit tests).
		if now.Before(b.unhealthy) {
			return false, false
		}
		return true, false
	}
}

func (s *scheduler) acquireRoute(req routeRequest) (*backend, func(), error) {
	bsz := req.bsz
	if bsz < 1 {
		bsz = 1
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	s.evictExpiredSessionsLocked(now)

	// Stage 1: Explicit pool pinning.
	poolFilter := strings.TrimSpace(req.pool)
	if poolFilter != "" {
		if s.pools == nil {
			return nil, nil, &routeError{status: http.StatusNotFound, msg: fmt.Sprintf("pool %q not found", poolFilter)}
		}
		if _, ok := s.pools[poolFilter]; !ok {
			return nil, nil, &routeError{status: http.StatusNotFound, msg: fmt.Sprintf("pool %q not found", poolFilter)}
		}
	}

	var scope []*backend
	for _, b := range s.backends {
		if poolFilter != "" && b.pool != poolFilter {
			continue
		}
		scope = append(scope, b)
	}
	if len(scope) == 0 {
		return nil, nil, &routeError{status: http.StatusServiceUnavailable, msg: "no backends configured for requested pool"}
	}

	// Stage 2: Model-Aware filtering (prevent silent cross-model misrouting).
	modelFilter := s.resolveAliasLocked(poolFilter, strings.TrimSpace(req.model))
	candidates := scope
	if modelFilter != "" {
		var matched []*backend
		anyModelKnown := false
		for _, b := range scope {
			knownModel := b.loadedModel
			if knownModel == "" {
				if ps := s.pools[b.pool]; ps != nil && ps.targetModel != "" {
					knownModel = ps.targetModel
				}
			}
			if knownModel != "" {
				anyModelKnown = true
			}
			if knownModel == modelFilter {
				matched = append(matched, b)
			}
		}
		if len(matched) > 0 {
			candidates = matched
		} else if anyModelKnown {
			if s.modelRoutingMode == routingStrict {
				return nil, nil, &routeError{
					status: http.StatusNotFound,
					msg:    fmt.Sprintf("model %q is not loaded on any configured backend", modelFilter),
				}
			}
			// prefer_exact fallback: if no backend matches the requested model, route to default_pool
			// when no explicit pool was given (preserves compatibility with legacy placeholder model IDs).
			if poolFilter == "" && s.defaultPool != "" {
				var defScope []*backend
				for _, b := range scope {
					if b.pool == s.defaultPool {
						defScope = append(defScope, b)
					}
				}
				if len(defScope) > 0 {
					candidates = defScope
				}
			}
		}
	} else if poolFilter == "" && s.defaultPool != "" && len(s.pools) > 1 {
		// Unspecified model in a multi-pool setup: prefer default pool if it has any eligible backend.
		var defScope []*backend
		for _, b := range scope {
			if b.pool == s.defaultPool {
				defScope = append(defScope, b)
			}
		}
		if len(defScope) > 0 {
			candidates = defScope
		}
	}

	// Build fast candidate lookup map for session affinity verification.
	inCandidates := make(map[*backend]bool, len(candidates))
	for _, b := range candidates {
		inCandidates[b] = true
	}

	// Stage 3 & 4a: Session affinity inside eligible candidate set.
	if req.session != "" && s.sessions != nil {
		if b := s.sessions[req.session]; b != nil && inCandidates[b] && !req.exclude[b] {
			if ok, isProbe := s.isCircuitEligibleLocked(b, now); ok &&
				s.stateReadyLocked(req.stateID, b) &&
				s.adapterReadyLocked(req.adapterID, req.adapterVersion, b) {
				b.inflight += bsz
				if isProbe {
					b.halfOpenProbeInflight = true
				}
				if s.sessionAt == nil {
					s.sessionAt = make(map[string]time.Time)
				}
				s.sessionAt[req.session] = now
				return b, s.releaseFunc(b, bsz, isProbe), nil
			}
		}
	}

	// Stage 3 & 4b: Queue-aware weighted scoring among eligible candidates.
	var chosen *backend
	var chosenIsProbe bool
	best := math.Inf(1)
	n := len(candidates)
	start := int(s.next % uint64(n))
	for offset := 0; offset < n; offset++ {
		b := candidates[(start+offset)%n]
		if req.exclude[b] {
			continue
		}
		ok, isProbe := s.isCircuitEligibleLocked(b, now)
		if !ok || !s.stateReadyLocked(req.stateID, b) || !s.adapterReadyLocked(req.adapterID, req.adapterVersion, b) {
			continue
		}
		w := b.weight
		if w <= 0 {
			w = 1
		}
		load := (float64(b.inflight) + float64(b.prefillQueue.QueuedRequests)*2.0) / w
		if b.prefillQueue.DynamicMaxBSZ > 0 && b.prefillQueue.AvailableBSZ == 0 {
			load += 1000.0
		}
		if isProbe {
			load += 50.0 // prefer closed backends over half-open probe when alternatives exist
		}
		if load < best {
			best = load
			chosen = b
			chosenIsProbe = isProbe
		}
	}

	if chosen == nil {
		if req.adapterID != "" {
			return nil, nil, &routeError{status: http.StatusServiceUnavailable, msg: "no healthy upstream backend has the requested adapter/version and State ready; specify adapter_version when multiple versions are registered"}
		}
		if req.stateID != "" {
			return nil, nil, &routeError{status: http.StatusServiceUnavailable, msg: "no healthy upstream backend has the requested State ready"}
		}
		if modelFilter != "" && len(candidates) < len(scope) {
			return nil, nil, &routeError{status: http.StatusServiceUnavailable, msg: fmt.Sprintf("no healthy upstream backend is currently available for model %q", modelFilter)}
		}
		return nil, nil, &routeError{status: http.StatusServiceUnavailable, msg: "all upstream backends are temporarily unavailable"}
	}

	s.next = (s.next + 1) % uint64(len(s.backends))
	chosen.inflight += bsz
	if chosenIsProbe {
		chosen.halfOpenProbeInflight = true
	}
	if req.session != "" {
		if s.sessions == nil {
			s.sessions = make(map[string]*backend)
		}
		if s.sessionAt == nil {
			s.sessionAt = make(map[string]time.Time)
		}
		s.sessions[req.session] = chosen
		s.sessionAt[req.session] = now
		s.trimSessionsLocked()
	}
	return chosen, s.releaseFunc(chosen, bsz, chosenIsProbe), nil
}

func (s *scheduler) evictExpiredSessionsLocked(now time.Time) {
	if s.sessionTTL <= 0 || len(s.sessionAt) == 0 {
		return
	}
	cutoff := now.Add(-s.sessionTTL)
	for sid, ts := range s.sessionAt {
		if ts.Before(cutoff) {
			delete(s.sessionAt, sid)
			delete(s.sessions, sid)
		}
	}
}

func (s *scheduler) trimSessionsLocked() {
	if s.sessionMax <= 0 || len(s.sessions) <= s.sessionMax {
		return
	}
	type pair struct {
		id string
		at time.Time
	}
	items := make([]pair, 0, len(s.sessions))
	for id := range s.sessions {
		items = append(items, pair{id: id, at: s.sessionAt[id]})
	}
	sort.Slice(items, func(i, j int) bool { return items[i].at.Before(items[j].at) })
	removeCount := len(items) - s.sessionMax
	for i := 0; i < removeCount; i++ {
		delete(s.sessions, items[i].id)
		delete(s.sessionAt, items[i].id)
	}
}

func (s *scheduler) releaseFunc(b *backend, bsz int64, isProbe bool) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			s.mu.Lock()
			b.inflight -= bsz
			if b.inflight < 0 {
				b.inflight = 0
			}
			if isProbe {
				b.halfOpenProbeInflight = false
			}
			s.mu.Unlock()
		})
	}
}

// failed records a transport/upstream failure and updates the 3-state circuit breaker.
func (s *scheduler) failed(b *backend) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.recordFailureLocked(b, "")
}

func (s *scheduler) recordFailureLocked(b *backend, reason string) {
	if reason != "" {
		b.lastError = reason
	}
	// Legacy compatibility: when circuitThreshold == 0 (direct struct literal in tests),
	// preserve simple cooldown semantics without half-open penalty.
	if s.circuitThreshold <= 0 {
		if s.cooldown > 0 {
			b.unhealthy = time.Now().Add(s.cooldown)
		}
		return
	}
	threshold := s.circuitThreshold
	baseCooldown := s.cooldown
	if baseCooldown <= 0 {
		baseCooldown = 5 * time.Second
	}
	maxCooldown := s.maxCooldown
	if maxCooldown < baseCooldown {
		maxCooldown = baseCooldown
	}

	if b.circuitState == circuitHalfOpen {
		// Half-open probe failed: immediately re-open with exponential backoff.
		nextCD := b.currentCooldown * 2
		if nextCD < baseCooldown {
			nextCD = baseCooldown
		}
		if nextCD > maxCooldown {
			nextCD = maxCooldown
		}
		b.circuitState = circuitOpen
		b.currentCooldown = nextCD
		b.halfOpenSuccesses = 0
		b.unhealthy = time.Now().Add(nextCD)
		return
	}

	b.consecutiveFailures++
	if b.consecutiveFailures >= threshold {
		nextCD := b.currentCooldown * 2
		if b.circuitState != circuitOpen || nextCD < baseCooldown {
			nextCD = baseCooldown
		}
		if nextCD > maxCooldown {
			nextCD = maxCooldown
		}
		b.circuitState = circuitOpen
		b.currentCooldown = nextCD
		b.unhealthy = time.Now().Add(nextCD)
	}
}

func (s *scheduler) recordSuccess(b *backend) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.recordSuccessLocked(b)
}

func (s *scheduler) recordSuccessLocked(b *backend) {
	b.consecutiveFailures = 0
	b.lastError = ""
	if b.circuitState == circuitHalfOpen {
		b.halfOpenSuccesses++
		if b.halfOpenSuccesses >= 2 {
			b.circuitState = circuitClosed
			b.currentCooldown = 0
			b.unhealthy = time.Time{}
			b.halfOpenSuccesses = 0
		}
		return
	}
	if b.circuitState == circuitOpen && !time.Now().Before(b.unhealthy) {
		b.circuitState = circuitClosed
		b.currentCooldown = 0
		b.unhealthy = time.Time{}
	}
}

// recordHealthProbeSuccessLocked recovers a backend immediately when an active
// health probe confirms the node is serving HTTP 200 (e.g. right after cold
// boot or an upstream pool model switch), avoiding a stale 30s backoff wait.
func (s *scheduler) recordHealthProbeSuccessLocked(b *backend) {
	b.consecutiveFailures = 0
	b.lastError = ""
	if b.circuitState == circuitOpen || b.circuitState == circuitHalfOpen {
		b.circuitState = circuitClosed
		b.currentCooldown = 0
		b.unhealthy = time.Time{}
		b.halfOpenSuccesses = 0
	}
}

// acquireAll reserves every backend while a state-store or adapter operation is in progress.
func (s *scheduler) acquireAll() ([]*backend, func()) {
	backends, release, _ := s.acquireForResource("")
	return backends, release
}

// acquireForResource selects target backends for synchronized resource routes (/v1/adapters, /v1/state/*).
// Backends currently undergoing a model switch are skipped (preventing inflight drain starvation and
// concurrent adapter writes during /v1/model/load). For optional pools, individually offline (probed dead/open)
// backends are skipped so an offline optional node never blocks the primary pool.
func (s *scheduler) acquireForResource(poolFilter string) ([]*backend, func(), error) {
	s.mu.Lock()
	poolFilter = strings.TrimSpace(poolFilter)
	now := time.Now()

	var backends []*backend
	matchedPoolCount := 0
	switchingSkipped := 0
	for _, b := range s.backends {
		if poolFilter != "" && b.pool != poolFilter {
			continue
		}
		matchedPoolCount++
		if b.switching {
			switchingSkipped++
			continue
		}
		if poolFilter == "" {
			if ps := s.pools[b.pool]; ps != nil && ps.optional && b.probedOnce {
				if !b.alive || b.effectiveStateLocked(now) == circuitOpen {
					continue
				}
			}
		}
		backends = append(backends, b)
	}
	if len(backends) == 0 && switchingSkipped > 0 && switchingSkipped == matchedPoolCount {
		s.mu.Unlock()
		return nil, func() {}, &routeError{status: http.StatusConflict, msg: "target pool is currently switching models"}
	}
	for _, b := range backends {
		b.inflight++
	}
	s.mu.Unlock()
	var once sync.Once
	return backends, func() {
		once.Do(func() {
			s.mu.Lock()
			for _, b := range backends {
				b.inflight--
				if b.inflight < 0 {
					b.inflight = 0
				}
			}
			s.mu.Unlock()
		})
	}, nil
}

func (s *scheduler) clearBackendCachesLocked(targets map[*backend]bool) {
	if len(targets) == 0 {
		return
	}
	for sid, b := range s.sessions {
		if targets[b] {
			delete(s.sessions, sid)
			delete(s.sessionAt, sid)
		}
	}
	for _, entry := range s.adapters {
		if entry == nil {
			continue
		}
		for _, nodes := range entry.ready {
			for b := range targets {
				delete(nodes, b)
			}
		}
	}
}

func (s *scheduler) addBackend(cfg backendConfig) (*backend, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b, createdPool, err := s.buildBackend(cfg, false)
	if err != nil {
		return nil, false, err
	}
	b.passwordEnv = strings.TrimSpace(cfg.BackendPasswordEnv)
	s.backends = append(s.backends, b)
	return b, createdPool, nil
}

func (s *scheduler) rollbackAddedBackend(name string, createdPool bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var poolName string
	for i, b := range s.backends {
		if b.name == name {
			poolName = b.pool
			s.backends = append(s.backends[:i], s.backends[i+1:]...)
			s.clearBackendCachesLocked(map[*backend]bool{b: true})
			break
		}
	}
	if createdPool && poolName != "" {
		s.removePoolIfEmptyLocked(poolName)
	}
}

func (s *scheduler) removeBackend(name string) (*backend, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	idx := -1
	var removed *backend
	for i, b := range s.backends {
		if b.name == name {
			idx = i
			removed = b
			break
		}
	}
	if idx < 0 {
		return nil, fmt.Errorf("backend %q not found", name)
	}
	s.backends = append(s.backends[:idx], s.backends[idx+1:]...)
	s.clearBackendCachesLocked(map[*backend]bool{removed: true})
	return removed, nil
}

func (s *scheduler) setBackendDrained(name string, drained bool) (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, b := range s.backends {
		if b.name == name {
			b.drained = drained
			if !drained {
				b.mismatch = false
			}
			return b.inflight, nil
		}
	}
	return 0, fmt.Errorf("backend %q not found", name)
}

func (s *scheduler) snapshotBackends() []*backend {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*backend, len(s.backends))
	copy(out, s.backends)
	return out
}

func (s *scheduler) backendByName(name string) *backend {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, b := range s.backends {
		if b.name == name {
			return b
		}
	}
	return nil
}

func (s *scheduler) poolByName(name string) *poolState {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.pools[name]
}
