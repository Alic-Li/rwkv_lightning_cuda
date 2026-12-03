package router

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

type persistedBackend struct {
	Name               string  `json:"name"`
	URL                string  `json:"url"`
	Pool               string  `json:"pool"`
	Weight             float64 `json:"weight"`
	Switchable         string  `json:"switchable,omitempty"`
	BackendPasswordEnv string  `json:"backend_password_env,omitempty"`
}

type persistedState struct {
	Version         int                `json:"version"`
	UpdatedAt       string             `json:"updated_at"`
	AddedBackends   []persistedBackend `json:"added_backends,omitempty"`
	RemovedBackends []string           `json:"removed_backends,omitempty"`
	DrainedBackends []string           `json:"drained_backends,omitempty"`
	PoolTargetModel map[string]string  `json:"pool_target_model,omitempty"`
}

type stateStore struct {
	path string
	mu   sync.Mutex
}

func newStateStore(path string) *stateStore {
	if path == "" {
		return nil
	}
	return &stateStore{path: path}
}

func (st *stateStore) load() (*persistedState, error) {
	if st == nil || st.path == "" {
		return nil, nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	data, err := os.ReadFile(st.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, nil
		}
		return nil, err
	}
	if len(data) == 0 {
		return nil, nil
	}
	var out persistedState
	if err := json.Unmarshal(data, &out); err != nil {
		return nil, fmt.Errorf("parse state file %q: %w", st.path, err)
	}
	return &out, nil
}

func (st *stateStore) saveSnapshot(build func() persistedState) error {
	if st == nil || st.path == "" {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	// Capture snapshot while holding stateStore.mu (fixed lock order: stateStore.mu -> scheduler.mu)
	// so concurrent admin mutations can never overwrite a newer snapshot with an older one.
	snapshot := build()
	return st.writeLocked(snapshot)
}

func (st *stateStore) save(snapshot persistedState) error {
	if st == nil || st.path == "" {
		return nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.writeLocked(snapshot)
}

func (st *stateStore) writeLocked(snapshot persistedState) error {
	snapshot.Version = 1
	snapshot.UpdatedAt = time.Now().UTC().Format(time.RFC3339Nano)
	data, err := json.MarshalIndent(snapshot, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	dir := filepath.Dir(st.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".rwkv-gateway-state-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, st.path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func (s *scheduler) applyPersistedState(st *persistedState) error {
	if st == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	removed := make(map[string]bool, len(st.RemovedBackends))
	for _, name := range st.RemovedBackends {
		removed[name] = true
	}
	if len(removed) > 0 {
		kept := s.backends[:0]
		for _, b := range s.backends {
			if removed[b.name] {
				continue
			}
			kept = append(kept, b)
		}
		s.backends = kept
	}

	existing := make(map[string]*backend, len(s.backends))
	for _, b := range s.backends {
		existing[b.name] = b
	}
	for _, item := range st.AddedBackends {
		if removed[item.Name] {
			continue
		}
		if _, dup := existing[item.Name]; dup {
			continue
		}
		b, _, err := s.buildBackend(backendConfig{
			Name:               item.Name,
			URL:                item.URL,
			Pool:               item.Pool,
			Weight:             item.Weight,
			Switchable:         item.Switchable,
			BackendPasswordEnv: item.BackendPasswordEnv,
		}, false)
		if err != nil {
			return fmt.Errorf("restore backend %q: %w", item.Name, err)
		}
		b.passwordEnv = item.BackendPasswordEnv
		s.backends = append(s.backends, b)
		existing[b.name] = b
	}

	drained := make(map[string]bool, len(st.DrainedBackends))
	for _, name := range st.DrainedBackends {
		drained[name] = true
	}
	for _, b := range s.backends {
		if drained[b.name] {
			b.drained = true
		}
	}

	for poolName, modelID := range st.PoolTargetModel {
		if ps, ok := s.pools[poolName]; ok && modelID != "" {
			ps.targetModel = modelID
		}
	}
	return nil
}

func (s *scheduler) buildPersistedSnapshot() persistedState {
	s.mu.Lock()
	defer s.mu.Unlock()

	present := make(map[string]bool, len(s.backends))
	var added []persistedBackend
	var drained []string
	for _, b := range s.backends {
		present[b.name] = true
		if !b.fromConfig {
			added = append(added, persistedBackend{
				Name:               b.name,
				URL:                b.baseURL.String(),
				Pool:               b.pool,
				Weight:             b.weight,
				Switchable:         b.switchableCfg,
				BackendPasswordEnv: b.passwordEnv,
			})
		}
		if b.drained {
			drained = append(drained, b.name)
		}
	}
	var removed []string
	for name := range s.baseConfigNames {
		if !present[name] {
			removed = append(removed, name)
		}
	}
	sort.Strings(removed)
	sort.Strings(drained)
	sort.Slice(added, func(i, j int) bool { return added[i].Name < added[j].Name })

	targets := make(map[string]string)
	for name, ps := range s.pools {
		if ps.targetModel != "" {
			targets[name] = ps.targetModel
		}
	}
	if len(targets) == 0 {
		targets = nil
	}
	return persistedState{
		AddedBackends:   added,
		RemovedBackends: removed,
		DrainedBackends: drained,
		PoolTargetModel: targets,
	}
}
