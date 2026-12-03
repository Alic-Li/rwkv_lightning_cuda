package router

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

type backendStatusPayload struct {
	Status         string `json:"status"`
	DynamicLoading bool   `json:"dynamic_loading"`
	Model          struct {
		ID     string `json:"id"`
		Name   string `json:"name"`
		Path   string `json:"path"`
		Loaded *bool  `json:"loaded"`
	} `json:"model"`
	ActiveRequests []json.RawMessage `json:"active_requests"`
	PrefillQueue   *struct {
		HardMaxBSZ       int    `json:"hard_max_bsz"`
		DynamicMaxBSZ    int    `json:"dynamic_max_bsz"`
		ReservedBSZ      int    `json:"reserved_bsz"`
		AvailableBSZ     int    `json:"available_bsz"`
		QueuedRequests   uint64 `json:"queued_requests"`
		FreeVRAMBytes    uint64 `json:"free_vram_bytes"`
		TotalVRAMBytes   uint64 `json:"total_vram_bytes"`
		ReserveVRAMBytes uint64 `json:"reserve_vram_bytes"`
		BytesPerBSZ      uint64 `json:"bytes_per_bsz"`
	} `json:"prefill_queue"`
	PrefixCache *struct {
		Hits          uint64 `json:"hits"`
		Misses        uint64 `json:"misses"`
		Evictions     uint64 `json:"evictions"`
		UsedSlots     uint64 `json:"used_slots"`
		CapacitySlots uint64 `json:"capacity_slots"`
	} `json:"prefix_cache"`
	Throughput *struct {
		PromptTokens       uint64  `json:"prompt_tokens"`
		CachedPromptTokens uint64  `json:"cached_prompt_tokens"`
		GeneratedTokens    uint64  `json:"generated_tokens"`
		PrefillMS          float64 `json:"prefill_ms"`
		DecodeMS           float64 `json:"decode_ms"`
	} `json:"throughput"`
	GPU *gpuTelemetry `json:"gpu"`
}

type backendModelsPayload struct {
	Loaded    string   `json:"loaded"`
	Available []string `json:"available"`
	Data      []struct {
		ID     string `json:"id"`
		Status string `json:"status"`
	} `json:"data"`
}

func (p *proxy) startHealthLoop(ctx context.Context, interval, timeout time.Duration) {
	if interval <= 0 {
		return
	}
	if timeout <= 0 {
		timeout = 1500 * time.Millisecond
	}
	activeInterval := streamActiveInterval
	if interval < activeInterval {
		activeInterval = interval
	}
	currentInterval := func() time.Duration {
		if p.streamHub != nil && p.streamHub.subscriberCount() > 0 {
			return activeInterval
		}
		return interval
	}
	go func() {
		p.probeAll(ctx, timeout)
		cur := currentInterval()
		timer := time.NewTimer(cur)
		defer timer.Stop()
		var wakeCh <-chan struct{}
		if p.streamHub != nil {
			wakeCh = p.streamHub.wakeCh
		}
		for {
			select {
			case <-ctx.Done():
				return
			case <-wakeCh:
				next := currentInterval()
				if next != cur {
					cur = next
					if !timer.Stop() {
						select {
						case <-timer.C:
						default:
						}
					}
					// If switching to active fast mode, probe immediately so dashboard gets crisp hardware telemetry.
					if cur == activeInterval {
						p.probeAll(ctx, timeout)
					}
					timer.Reset(cur)
				}
			case <-timer.C:
				p.probeAll(ctx, timeout)
				cur = currentInterval()
				timer.Reset(cur)
			}
		}
	}()
}

func (p *proxy) probeAll(ctx context.Context, timeout time.Duration) {
	backends := p.scheduler.snapshotBackends()
	var wg sync.WaitGroup
	for _, b := range backends {
		wg.Add(1)
		go func(b *backend) {
			defer wg.Done()
			p.probeBackend(ctx, b, timeout)
		}(b)
	}
	wg.Wait()
	p.broadcastStreamNow()
}

func (p *proxy) httpGetBackendJSON(ctx context.Context, b *backend, path string, out any) (int, time.Duration, error) {
	u := *b.baseURL
	u.Path = joinPath(b.baseURL.Path, path)
	u.RawQuery = ""
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return 0, 0, err
	}
	req.Header.Set("Accept-Encoding", "identity")
	if b.backendPassword != "" {
		req.Header.Set("Authorization", "Bearer "+b.backendPassword)
	}
	started := time.Now()
	resp, err := p.client.Do(req)
	elapsed := time.Since(started)
	if err != nil {
		return 0, elapsed, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return resp.StatusCode, elapsed, err
	}
	if resp.StatusCode >= 200 && resp.StatusCode < 300 && out != nil && len(body) > 0 {
		if err := json.Unmarshal(body, out); err != nil {
			return resp.StatusCode, elapsed, err
		}
	}
	return resp.StatusCode, elapsed, nil
}

func (p *proxy) probeBackend(ctx context.Context, b *backend, timeout time.Duration) {
	if timeout <= 0 {
		timeout = 1500 * time.Millisecond
	}
	probeCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var statusPayload backendStatusPayload
	statusCode, rtt, statusErr := p.httpGetBackendJSON(probeCtx, b, "/v1/server/status", &statusPayload)

	var modelsPayload backendModelsPayload
	modelsCode, modelsRTT, modelsErr := p.httpGetBackendJSON(probeCtx, b, "/v1/models", &modelsPayload)

	var adapterPayload adapterCacheTelemetry
	adapterCode, _, adapterErr := p.httpGetBackendJSON(probeCtx, b, "/v1/adapters", &adapterPayload)

	now := time.Now()
	statusOK := statusErr == nil && statusCode >= 200 && statusCode < 300
	modelsOK := modelsErr == nil && modelsCode >= 200 && modelsCode < 300
	alive := statusOK || modelsOK

	// Never penalize or mark backends down when the caller's parent context was cancelled
	// (e.g. client disconnecting during GET /admin/models?refresh=1 or gateway shutdown).
	if !alive && ctx.Err() != nil {
		return
	}

	p.scheduler.mu.Lock()
	defer p.scheduler.mu.Unlock()

	b.probedOnce = true
	b.lastCheck = now
	if statusOK {
		b.rttMS = float64(rtt.Microseconds()) / 1000.0
	} else if modelsOK {
		b.rttMS = float64(modelsRTT.Microseconds()) / 1000.0
	}

	if !alive {
		b.alive = false
		errMsg := ""
		if statusErr != nil {
			errMsg = statusErr.Error()
		} else if modelsErr != nil {
			errMsg = modelsErr.Error()
		} else {
			errMsg = "probe returned non-2xx"
		}
		p.scheduler.recordFailureLocked(b, errMsg)
		return
	}

	b.alive = true
	p.scheduler.recordHealthProbeSuccessLocked(b)

	// Extract loaded model and available models.
	loaded := strings.TrimSpace(statusPayload.Model.ID)
	if loaded == "" && modelsOK {
		if modelsPayload.Loaded != "" {
			loaded = strings.TrimSpace(modelsPayload.Loaded)
		} else if len(modelsPayload.Data) == 1 {
			loaded = strings.TrimSpace(modelsPayload.Data[0].ID)
		} else {
			for _, item := range modelsPayload.Data {
				if item.Status == "loaded" {
					loaded = strings.TrimSpace(item.ID)
					break
				}
			}
		}
	}
	if loaded != "" {
		b.loadedModel = loaded
	} else if statusPayload.Model.Loaded != nil && !*statusPayload.Model.Loaded {
		b.loadedModel = ""
	}

	if statusOK && statusPayload.DynamicLoading {
		b.dynamicLoading = true
	}
	if modelsOK && len(modelsPayload.Available) > 0 {
		avail := make([]string, len(modelsPayload.Available))
		copy(avail, modelsPayload.Available)
		b.availableModels = avail
		b.dynamicLoading = true
	}

	// Check pool targetModel drift (exclude drifted node automatically).
	if ps := p.scheduler.pools[b.pool]; ps != nil && ps.targetModel != "" && !b.switching {
		b.mismatch = b.loadedModel != "" && b.loadedModel != ps.targetModel
	}

	if statusOK {
		b.activeReqsCount = len(statusPayload.ActiveRequests)
		if statusPayload.PrefillQueue != nil {
			b.prefillQueue = prefillQueueMetrics{
				HardMaxBSZ:       statusPayload.PrefillQueue.HardMaxBSZ,
				DynamicMaxBSZ:    statusPayload.PrefillQueue.DynamicMaxBSZ,
				ReservedBSZ:      statusPayload.PrefillQueue.ReservedBSZ,
				AvailableBSZ:     statusPayload.PrefillQueue.AvailableBSZ,
				QueuedRequests:   statusPayload.PrefillQueue.QueuedRequests,
				FreeVRAMBytes:    statusPayload.PrefillQueue.FreeVRAMBytes,
				TotalVRAMBytes:   statusPayload.PrefillQueue.TotalVRAMBytes,
				ReserveVRAMBytes: statusPayload.PrefillQueue.ReserveVRAMBytes,
				BytesPerBSZ:      statusPayload.PrefillQueue.BytesPerBSZ,
			}
		}

		if statusPayload.PrefixCache != nil {
			pc := statusPayload.PrefixCache
			prevHits := b.throughput.PrevHits
			prevMisses := b.throughput.PrevMisses
			dHits := safeDelta(pc.Hits, prevHits)
			dMisses := safeDelta(pc.Misses, prevMisses)
			reqRatio := b.prefixCache.ReqHitRatio
			if dHits+dMisses > 0 {
				reqRatio = float64(dHits) / float64(dHits+dMisses)
			} else if pc.Hits+pc.Misses > 0 {
				reqRatio = float64(pc.Hits) / float64(pc.Hits+pc.Misses)
			}
			b.prefixCache = prefixCacheMetrics{
				Available:     true,
				Hits:          pc.Hits,
				Misses:        pc.Misses,
				Evictions:     pc.Evictions,
				UsedSlots:     pc.UsedSlots,
				CapacitySlots: pc.CapacitySlots,
				TokenHitRatio: b.prefixCache.TokenHitRatio,
				ReqHitRatio:   reqRatio,
			}
			b.throughput.PrevHits = pc.Hits
			b.throughput.PrevMisses = pc.Misses
		}

		if statusPayload.Throughput != nil {
			tp := statusPayload.Throughput
			if b.throughput.Available && !b.throughput.SampledAt.IsZero() {
				dt := now.Sub(b.throughput.SampledAt).Seconds()
				if dt > 0.05 {
					dPrompt := safeDelta(tp.PromptTokens, b.throughput.PromptTokens)
					dCached := safeDelta(tp.CachedPromptTokens, b.throughput.CachedPromptTokens)
					dGen := safeDelta(tp.GeneratedTokens, b.throughput.GeneratedTokens)
					dCompute := uint64(0)
					if dPrompt > dCached {
						dCompute = dPrompt - dCached
					}
					b.throughput.PrefillTPS = float64(dCompute) / dt
					b.throughput.DecodeTPS = float64(dGen) / dt
					if dPrompt > 0 {
						b.throughput.WindowTokenHitRatio = float64(dCached) / float64(dPrompt)
						b.prefixCache.TokenHitRatio = b.throughput.WindowTokenHitRatio
					} else if tp.PromptTokens > 0 {
						b.prefixCache.TokenHitRatio = float64(tp.CachedPromptTokens) / float64(tp.PromptTokens)
					}
				}
			} else if tp.PromptTokens > 0 {
				b.prefixCache.TokenHitRatio = float64(tp.CachedPromptTokens) / float64(tp.PromptTokens)
			}
			b.throughput.Available = true
			b.throughput.PromptTokens = tp.PromptTokens
			b.throughput.CachedPromptTokens = tp.CachedPromptTokens
			b.throughput.GeneratedTokens = tp.GeneratedTokens
			b.throughput.PrefillMS = tp.PrefillMS
			b.throughput.DecodeMS = tp.DecodeMS
			b.throughput.SampledAt = now
		}

		b.gpu = cloneGPUTelemetry(statusPayload.GPU)
	} else {
		b.gpu = nil
	}

	if adapterErr == nil && adapterCode >= 200 && adapterCode < 300 {
		b.adapterStats = adapterPayload
	}
}

func safeDelta(cur, prev uint64) uint64 {
	if cur >= prev {
		return cur - prev
	}
	return cur
}
