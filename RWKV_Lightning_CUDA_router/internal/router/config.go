package router

import (
	"errors"
	"fmt"
	"math"
	"net"
	"net/url"
	"os"
	"strings"
	"time"
)

type config struct {
	Listen                             string          `toml:"listen"`
	MaxRequestBodyBytes                int64           `toml:"max_request_body_bytes"`
	RequestTimeoutSeconds              int             `toml:"request_timeout_seconds"`
	FailureCooldownSeconds             int             `toml:"failure_cooldown_seconds"`
	StateUploadMaxAttempts             int             `toml:"state_upload_max_attempts"`
	StateUploadAttemptTimeoutSeconds   int             `toml:"state_upload_attempt_timeout_seconds"`
	StateUploadRetryBaseMS             int             `toml:"state_upload_retry_base_ms"`
	StateUploadRetryMaxMS              int             `toml:"state_upload_retry_max_ms"`
	AdapterUploadMaxAttempts           int             `toml:"adapter_upload_max_attempts"`
	AdapterUploadAttemptTimeoutSeconds int             `toml:"adapter_upload_attempt_timeout_seconds"`
	AdapterUploadRetryBaseMS           int             `toml:"adapter_upload_retry_base_ms"`
	AdapterUploadRetryMaxMS            int             `toml:"adapter_upload_retry_max_ms"`
	StateFile                          string          `toml:"state_file"`
	AdminKey                           string          `toml:"admin_key"`
	AdminKeySHA256                     string          `toml:"admin_key_sha256"`
	ProtectAdapters                    bool            `toml:"protect_adapters"`
	DashboardEnabled                   *bool           `toml:"dashboard_enabled"`
	DefaultPool                        string          `toml:"default_pool"`
	ModelRoutingMode                   string          `toml:"model_routing_mode"`
	HealthIntervalMS                   *int            `toml:"health_interval_ms"`
	HealthTimeoutMS                    int             `toml:"health_timeout_ms"`
	CircuitFailureThreshold            int             `toml:"circuit_failure_threshold"`
	CircuitMaxCooldownSeconds          int             `toml:"circuit_max_cooldown_seconds"`
	PreFirstByteRetries                *int            `toml:"pre_first_byte_retries"`
	SessionTTLSeconds                  int             `toml:"session_ttl_seconds"`
	SessionMaxEntries                  int             `toml:"session_max_entries"`
	Pools                              []poolConfig    `toml:"pools"`
	Backends                           []backendConfig `toml:"backends"`
}

type poolConfig struct {
	Name               string            `toml:"name"`
	Host               string            `toml:"host"`
	Switchable         string            `toml:"switchable"` // auto | true | false
	Optional           bool              `toml:"optional"`
	DefaultWeight      float64           `toml:"default_weight"`
	BackendPassword    string            `toml:"backend_password"`
	BackendPasswordEnv string            `toml:"backend_password_env"`
	ModelAliases       map[string]string `toml:"model_aliases"`
}

type backendConfig struct {
	Name               string  `toml:"name"`
	URL                string  `toml:"url"`
	Pool               string  `toml:"pool"`
	Weight             float64 `toml:"weight"`
	Switchable         string  `toml:"switchable"` // optional override: auto | true | false
	BackendPassword    string  `toml:"backend_password"`
	BackendPasswordEnv string  `toml:"backend_password_env"`
}

const (
	switchableAuto  = "auto"
	switchableTrue  = "true"
	switchableFalse = "false"

	routingPreferExact = "prefer_exact"
	routingStrict      = "strict"
)

func normalizeSwitchable(v string, fallback string) (string, error) {
	v = strings.ToLower(strings.TrimSpace(v))
	if v == "" {
		if fallback != "" {
			return fallback, nil
		}
		return switchableAuto, nil
	}
	switch v {
	case switchableAuto, switchableTrue, switchableFalse:
		return v, nil
	default:
		return "", fmt.Errorf("switchable must be auto, true, or false (got %q)", v)
	}
}

func resolvePassword(direct, envName, fallback string) string {
	if envName != "" {
		if v := os.Getenv(envName); v != "" {
			return v
		}
	}
	if direct != "" {
		return direct
	}
	return fallback
}

func normalizeRoutingMode(mode string) (string, error) {
	mode = strings.ToLower(strings.TrimSpace(mode))
	if mode == "" {
		return routingPreferExact, nil
	}
	if mode != routingPreferExact && mode != routingStrict {
		return "", fmt.Errorf("model_routing_mode must be prefer_exact or strict (got %q)", mode)
	}
	return mode, nil
}

func (c config) healthInterval() time.Duration {
	if c.HealthIntervalMS == nil {
		return 2 * time.Second
	}
	if *c.HealthIntervalMS <= 0 {
		return 0
	}
	return time.Duration(*c.HealthIntervalMS) * time.Millisecond
}

func (c config) healthTimeout() time.Duration {
	if c.HealthTimeoutMS <= 0 {
		return 1500 * time.Millisecond
	}
	return time.Duration(c.HealthTimeoutMS) * time.Millisecond
}

func (c config) preFirstByteRetries() int {
	if c.PreFirstByteRetries == nil {
		return 2
	}
	if *c.PreFirstByteRetries < 0 {
		return 0
	}
	return *c.PreFirstByteRetries
}

func (c config) dashboardEnabled() (bool, error) {
	if env := strings.TrimSpace(os.Getenv("RWKV_GATEWAY_DASHBOARD")); env != "" {
		switch strings.ToLower(env) {
		case "1", "true", "yes", "on":
			return true, nil
		case "0", "false", "no", "off":
			return false, nil
		default:
			return false, fmt.Errorf("RWKV_GATEWAY_DASHBOARD must be true/false/1/0 (got %q)", env)
		}
	}
	if c.DashboardEnabled != nil {
		return *c.DashboardEnabled, nil
	}
	return true, nil
}

func newScheduler(c config) (*scheduler, error) {
	if c.Listen == "" {
		return nil, errors.New("listen is required")
	}
	if _, _, err := net.SplitHostPort(c.Listen); err != nil {
		return nil, fmt.Errorf("listen must be host:port: %w", err)
	}
	if _, err := configuredUploadPolicy(c); err != nil {
		return nil, err
	}
	if _, err := configuredAdapterUploadPolicy(c); err != nil {
		return nil, err
	}
	if c.MaxRequestBodyBytes < 0 || c.RequestTimeoutSeconds < 0 || c.FailureCooldownSeconds < 0 {
		return nil, errors.New("timeout, cooldown, and body limit cannot be negative")
	}
	if c.HealthIntervalMS != nil && *c.HealthIntervalMS < 0 {
		return nil, errors.New("health_interval_ms cannot be negative")
	}
	if c.HealthTimeoutMS < 0 || c.CircuitFailureThreshold < 0 || c.CircuitMaxCooldownSeconds < 0 || c.SessionTTLSeconds < 0 || c.SessionMaxEntries < 0 {
		return nil, errors.New("gateway timing and threshold values cannot be negative")
	}
	if c.PreFirstByteRetries != nil && *c.PreFirstByteRetries < 0 {
		return nil, errors.New("pre_first_byte_retries cannot be negative")
	}
	routingMode, err := normalizeRoutingMode(c.ModelRoutingMode)
	if err != nil {
		return nil, err
	}
	if len(c.Backends) == 0 && len(c.Pools) == 0 {
		return nil, errors.New("at least one [[backends]] entry is required")
	}

	cooldown := time.Duration(c.FailureCooldownSeconds) * time.Second
	maxCooldown := time.Duration(c.CircuitMaxCooldownSeconds) * time.Second
	if maxCooldown == 0 {
		if cooldown > 0 {
			maxCooldown = 30 * time.Second
			if maxCooldown < cooldown {
				maxCooldown = cooldown
			}
		} else {
			maxCooldown = 30 * time.Second
		}
	}
	threshold := c.CircuitFailureThreshold
	if threshold == 0 {
		threshold = 3
	}
	sessionTTL := time.Duration(c.SessionTTLSeconds) * time.Second
	if sessionTTL == 0 {
		sessionTTL = 30 * time.Minute
	}
	sessionMax := c.SessionMaxEntries
	if sessionMax == 0 {
		sessionMax = 65536
	}

	s := &scheduler{
		sessions:         make(map[string]*backend),
		sessionAt:        make(map[string]time.Time),
		cooldown:         cooldown,
		maxCooldown:      maxCooldown,
		circuitThreshold: threshold,
		sessionTTL:       sessionTTL,
		sessionMax:       sessionMax,
		modelRoutingMode: routingMode,
		pools:            make(map[string]*poolState),
		baseConfigNames:  make(map[string]bool),
	}

	for i, pc := range c.Pools {
		name := strings.TrimSpace(pc.Name)
		if name == "" {
			return nil, fmt.Errorf("pools[%d].name is required", i)
		}
		if _, exists := s.pools[name]; exists {
			return nil, fmt.Errorf("duplicate pool name %q", name)
		}
		sw, err := normalizeSwitchable(pc.Switchable, switchableAuto)
		if err != nil {
			return nil, fmt.Errorf("pools[%d]: %w", i, err)
		}
		w := pc.DefaultWeight
		if w == 0 {
			w = 1
		}
		if w < 0 || math.IsNaN(w) || math.IsInf(w, 0) {
			return nil, fmt.Errorf("pools[%d].default_weight must be positive", i)
		}
		aliases := make(map[string]string, len(pc.ModelAliases))
		for k, v := range pc.ModelAliases {
			aliases[k] = v
		}
		s.pools[name] = &poolState{
			name:            name,
			host:            strings.TrimSpace(pc.Host),
			switchable:      sw,
			optional:        pc.Optional,
			defaultWeight:   w,
			backendPassword: resolvePassword(pc.BackendPassword, pc.BackendPasswordEnv, ""),
			modelAliases:    aliases,
		}
		s.poolOrder = append(s.poolOrder, name)
	}

	seenBackends := make(map[string]bool)
	for i, item := range c.Backends {
		b, _, err := s.buildBackend(item, true)
		if err != nil {
			return nil, fmt.Errorf("backends[%d]: %w", i, err)
		}
		if seenBackends[b.name] {
			return nil, fmt.Errorf("duplicate backend name %q", b.name)
		}
		seenBackends[b.name] = true
		s.baseConfigNames[b.name] = true
		s.backends = append(s.backends, b)
	}

	if len(s.backends) == 0 && c.StateFile == "" {
		return nil, errors.New("at least one [[backends]] entry is required")
	}

	s.defaultPool = strings.TrimSpace(c.DefaultPool)
	if s.defaultPool != "" {
		if _, ok := s.pools[s.defaultPool]; !ok {
			return nil, fmt.Errorf("default_pool %q does not exist in configured pools", s.defaultPool)
		}
	} else if len(s.poolOrder) > 0 {
		s.defaultPool = s.poolOrder[0]
	}

	return s, nil
}

func (s *scheduler) ensurePoolLocked(name string) (*poolState, bool) {
	name = strings.TrimSpace(name)
	if name == "" {
		name = "default"
	}
	if p, ok := s.pools[name]; ok {
		return p, false
	}
	if s.pools == nil {
		s.pools = make(map[string]*poolState)
	}
	p := &poolState{
		name:          name,
		switchable:    switchableAuto,
		defaultWeight: 1,
		modelAliases:  make(map[string]string),
	}
	s.pools[name] = p
	s.poolOrder = append(s.poolOrder, name)
	return p, true
}

func (s *scheduler) removePoolIfEmptyLocked(name string) {
	for _, b := range s.backends {
		if b.pool == name {
			return
		}
	}
	delete(s.pools, name)
	for i, pn := range s.poolOrder {
		if pn == name {
			s.poolOrder = append(s.poolOrder[:i], s.poolOrder[i+1:]...)
			break
		}
	}
}

func (s *scheduler) buildBackend(item backendConfig, fromConfig bool) (*backend, bool, error) {
	u, err := url.Parse(strings.TrimSpace(item.URL))
	if err != nil || u.Scheme == "" || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return nil, false, errors.New("url must be an absolute http(s) URL")
	}
	poolName := strings.TrimSpace(item.Pool)
	if poolName == "" {
		if len(s.poolOrder) == 1 {
			poolName = s.poolOrder[0]
		} else {
			poolName = "default"
		}
	}
	existingPool := s.pools[poolName]
	defaultWeight := 1.0
	defaultSwitchable := switchableAuto
	defaultPassword := ""
	if existingPool != nil {
		if existingPool.defaultWeight > 0 {
			defaultWeight = existingPool.defaultWeight
		}
		defaultSwitchable = existingPool.switchable
		defaultPassword = existingPool.backendPassword
	}

	w := item.Weight
	if w == 0 {
		w = defaultWeight
	}
	if w < 0 || math.IsNaN(w) || math.IsInf(w, 0) {
		return nil, false, errors.New("weight must be positive")
	}
	sw, err := normalizeSwitchable(item.Switchable, defaultSwitchable)
	if err != nil {
		return nil, false, err
	}
	name := strings.TrimSpace(item.Name)
	if name == "" {
		name = u.Host
	}
	for _, existing := range s.backends {
		if existing.name == name {
			return nil, false, fmt.Errorf("backend %q already exists", name)
		}
	}

	// Only mutate s.pools AFTER all validation and duplicate checks succeed!
	ps, createdPool := s.ensurePoolLocked(poolName)
	return &backend{
		name:            name,
		baseURL:         u,
		pool:            ps.name,
		weight:          w,
		switchableCfg:   sw,
		backendPassword: resolvePassword(item.BackendPassword, item.BackendPasswordEnv, defaultPassword),
		fromConfig:      fromConfig,
		circuitState:    circuitClosed,
	}, createdPool, nil
}
