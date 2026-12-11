package router

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

const maxAdminBodyBytes = 1 << 20 // 1 MiB cap for control-plane JSON bodies

func (p *proxy) serveAdminBackends(w http.ResponseWriter, r *http.Request, cleanPath string) {
	path := strings.TrimPrefix(cleanPath, "/admin/backends")
	path = strings.TrimPrefix(path, "/")

	// /admin/backends
	if path == "" {
		switch r.Method {
		case http.MethodGet:
			p.handleListBackends(w)
		case http.MethodPost:
			if !p.auth.requireAdmin(w, r) {
				return
			}
			body, _, err := readBodyLimit(r, maxAdminBodyBytes)
			if err != nil {
				writeJSON(w, bodyErrorStatus(err), map[string]any{"error": err.Error()})
				return
			}
			p.handleAddBackend(w, r, body)
		default:
			w.Header().Set("Allow", "GET, POST")
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		}
		return
	}

	parts := strings.Split(path, "/")
	name := parts[0]
	if name == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "missing backend name"})
		return
	}

	// /admin/backends/{name}
	if len(parts) == 1 {
		if r.Method != http.MethodDelete {
			w.Header().Set("Allow", "DELETE")
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		if !p.auth.requireAdmin(w, r) {
			return
		}
		p.handleDeleteBackend(w, name)
		return
	}

	// /admin/backends/{name}/drain or /enable
	if len(parts) == 2 && (parts[1] == "drain" || parts[1] == "enable") {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
			return
		}
		if !p.auth.requireAdmin(w, r) {
			return
		}
		drained := parts[1] == "drain"
		inflight, err := p.scheduler.setBackendDrained(name, drained)
		if err != nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"error": err.Error()})
			return
		}
		if err := p.persistState(); err != nil {
			writeJSON(w, http.StatusInternalServerError, map[string]any{"error": fmt.Sprintf("failed to persist state: %v", err)})
			return
		}
		state := "enabled"
		if drained {
			state = "draining"
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"backend":  name,
			"state":    state,
			"drained":  drained,
			"inflight": inflight,
		})
		return
	}

	writeJSON(w, http.StatusNotFound, map[string]any{"error": "unknown admin backend route"})
}

func (p *proxy) handleListBackends(w http.ResponseWriter) {
	p.scheduler.mu.Lock()
	now := time.Now()
	items := make([]map[string]any, 0, len(p.scheduler.backends))
	for _, b := range p.scheduler.backends {
		ps := p.scheduler.pools[b.pool]
		source := "dynamic"
		if b.fromConfig {
			source = "config"
		}
		items = append(items, map[string]any{
			"name":         b.name,
			"url":          b.baseURL.String(),
			"pool":         b.pool,
			"weight":       b.weight,
			"source":       source,
			"drained":      b.drained,
			"alive":        b.alive,
			"state":        b.effectiveStateLocked(now),
			"switchable":   b.effectiveSwitchableLocked(ps),
			"loaded_model": b.loadedModel,
			"inflight":     b.inflight,
		})
	}
	p.scheduler.mu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"backends": items})
}

func (p *proxy) handleAddBackend(w http.ResponseWriter, r *http.Request, body []byte) {
	var req struct {
		Name               string  `json:"name"`
		URL                string  `json:"url"`
		Pool               string  `json:"pool"`
		Weight             float64 `json:"weight"`
		Switchable         string  `json:"switchable"`
		BackendPassword    string  `json:"backend_password"`
		BackendPasswordEnv string  `json:"backend_password_env"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON request body"})
		return
	}
	b, createdPool, err := p.scheduler.addBackend(backendConfig{
		Name:               req.Name,
		URL:                req.URL,
		Pool:               req.Pool,
		Weight:             req.Weight,
		Switchable:         req.Switchable,
		BackendPassword:    req.BackendPassword,
		BackendPasswordEnv: req.BackendPasswordEnv,
	})
	if err != nil {
		code := http.StatusBadRequest
		if strings.Contains(err.Error(), "already exists") {
			code = http.StatusConflict
		}
		writeJSON(w, code, map[string]any{"error": err.Error()})
		return
	}
	if err := p.persistState(); err != nil {
		p.scheduler.rollbackAddedBackend(b.name, createdPool)
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": fmt.Sprintf("failed to persist state: %v", err)})
		return
	}
	// Run a quick probe so loadedModel & health are populated immediately when reachable.
	probeTimeout := p.healthTimeout
	if probeTimeout <= 0 {
		probeTimeout = 1500 * time.Millisecond
	}
	p.probeBackend(r.Context(), b, probeTimeout)

	p.scheduler.mu.Lock()
	resp := map[string]any{
		"name":         b.name,
		"url":          b.baseURL.String(),
		"pool":         b.pool,
		"weight":       b.weight,
		"source":       "dynamic",
		"alive":        b.alive,
		"loaded_model": b.loadedModel,
	}
	p.scheduler.mu.Unlock()
	writeJSON(w, http.StatusCreated, resp)
}

func (p *proxy) handleDeleteBackend(w http.ResponseWriter, name string) {
	removed, err := p.scheduler.removeBackend(name)
	if err != nil {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": err.Error()})
		return
	}
	if err := p.persistState(); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": fmt.Sprintf("failed to persist state: %v", err)})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"deleted": true,
		"backend": removed.name,
		"pool":    removed.pool,
	})
}

func (p *proxy) persistState() error {
	p.notifyStream()
	if p.stateStore == nil {
		return nil
	}
	return p.stateStore.saveSnapshot(p.scheduler.buildPersistedSnapshot)
}
