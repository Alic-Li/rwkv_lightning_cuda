package router

import (
	"encoding/json"
	"time"
)

func (s *scheduler) routeDiagnostic(id, version, stateID string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	entry := s.adapters[id]
	state := s.states[stateID]
	nodes := []map[string]any{}
	for _, b := range s.backends {
		st := b.effectiveStateLocked(now)
		node := map[string]any{
			"backend":       b.name,
			"pool":          b.pool,
			"state":         st,
			"healthy":       st == circuitClosed || st == circuitHalfOpen,
			"drained":       b.drained,
			"switching":     b.switching,
			"mismatch":      b.mismatch,
			"loaded_model":  b.loadedModel,
			"state_ready":   s.stateReadyLocked(stateID, b),
			"adapter_ready": s.adapterReadyLocked(id, version, b),
		}
		if entry != nil {
			node["busy"] = entry.busy
			node["deleted"] = entry.deleted || entry.deletedVersions[version]
		}
		if state != nil {
			node["state_busy"] = state.active
			node["state_deleted"] = state.deleted
		}
		nodes = append(nodes, node)
	}
	value, _ := json.Marshal(nodes)
	return string(value)
}
