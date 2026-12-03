package router

import (
	"context"
	"encoding/json"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

const (
	maxStreamSubscribers = 32
	streamActiveInterval = 500 * time.Millisecond
	streamCoalesceWindow = 200 * time.Millisecond
	streamKeepaliveTick  = 15 * time.Second
)

type streamSubscriber struct {
	ch chan []byte
}

type statusStreamHub struct {
	mu           sync.Mutex
	subs         map[*streamSubscriber]struct{}
	subCount     atomic.Int64
	wakeCh       chan struct{}
	debouncePend bool
	debounceStop *time.Timer
	closed       bool
}

func newStatusStreamHub() *statusStreamHub {
	return &statusStreamHub{
		subs:   make(map[*streamSubscriber]struct{}),
		wakeCh: make(chan struct{}, 1),
	}
}

func (h *statusStreamHub) subscriberCount() int64 {
	if h == nil {
		return 0
	}
	return h.subCount.Load()
}

func (h *statusStreamHub) signalWake() {
	select {
	case h.wakeCh <- struct{}{}:
	default:
	}
}

func (h *statusStreamHub) subscribe() (*streamSubscriber, bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed || len(h.subs) >= maxStreamSubscribers {
		return nil, false
	}
	sub := &streamSubscriber{ch: make(chan []byte, 1)}
	wasEmpty := len(h.subs) == 0
	h.subs[sub] = struct{}{}
	h.subCount.Store(int64(len(h.subs)))
	if wasEmpty {
		h.signalWake()
	}
	return sub, true
}

func (h *statusStreamHub) unsubscribe(sub *streamSubscriber) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if _, ok := h.subs[sub]; !ok {
		return
	}
	delete(h.subs, sub)
	h.subCount.Store(int64(len(h.subs)))
	if len(h.subs) == 0 {
		h.signalWake()
	}
}

func (h *statusStreamHub) closeAll() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.closed = true
	if h.debounceStop != nil {
		h.debounceStop.Stop()
		h.debounceStop = nil
		h.debouncePend = false
	}
	for sub := range h.subs {
		delete(h.subs, sub)
	}
	h.subCount.Store(0)
	h.signalWake()
}

// publish pushes a serialized JSON status snapshot to every active subscriber
// using non-blocking drop-oldest semantics so slow tabs never stall the gateway.
func (h *statusStreamHub) publish(payload []byte) {
	if h == nil || len(payload) == 0 || h.subCount.Load() == 0 {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.closed || len(h.subs) == 0 {
		return
	}
	for sub := range h.subs {
		select {
		case sub.ch <- payload:
		default:
			select {
			case <-sub.ch:
			default:
			}
			select {
			case sub.ch <- payload:
			default:
			}
		}
	}
}

// scheduleCoalesced schedules a debounced status push at most once per 200ms
// when subscribers are connected; zero-cost atomic no-op when no tab is open.
func (h *statusStreamHub) scheduleCoalesced(build func() []byte) {
	if h == nil || h.subCount.Load() == 0 {
		return
	}
	h.mu.Lock()
	if h.closed || len(h.subs) == 0 || h.debouncePend {
		h.mu.Unlock()
		return
	}
	h.debouncePend = true
	h.debounceStop = time.AfterFunc(streamCoalesceWindow, func() {
		h.mu.Lock()
		h.debouncePend = false
		h.debounceStop = nil
		active := !h.closed && len(h.subs) > 0
		h.mu.Unlock()
		if !active {
			return
		}
		h.publish(build())
	})
	h.mu.Unlock()
}

func (p *proxy) buildStatusJSON() []byte {
	b, err := json.Marshal(p.buildStatusPayload())
	if err != nil {
		return nil
	}
	return b
}

func (p *proxy) notifyStream() {
	if p.streamHub == nil {
		return
	}
	p.streamHub.scheduleCoalesced(p.buildStatusJSON)
}

func (p *proxy) broadcastStreamNow() {
	if p.streamHub == nil || p.streamHub.subscriberCount() == 0 {
		return
	}
	p.streamHub.publish(p.buildStatusJSON())
}

func (p *proxy) serveGatewayStream(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	// If gateway has admin_key configured, require valid X-Admin-Key or Bearer header.
	if p.auth != nil && p.auth.enabled {
		code, msg := p.auth.check(r)
		if code != http.StatusOK {
			writeJSON(w, http.StatusUnauthorized, map[string]any{"error": msg})
			return
		}
	}
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "streaming unsupported"})
		return
	}
	sub, ok := p.streamHub.subscribe()
	if !ok {
		writeJSON(w, http.StatusTooManyRequests, map[string]any{"error": "too many dashboard stream subscribers"})
		return
	}
	defer p.streamHub.unsubscribe(sub)

	// Clear write deadline so long-lived SSE connections survive any future WriteTimeout.
	rc := http.NewResponseController(w)
	_ = rc.SetWriteDeadline(time.Time{})

	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache, no-transform")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	writeEvent := func(data []byte) bool {
		if len(data) == 0 {
			return true
		}
		if _, err := w.Write([]byte("event: status\ndata: ")); err != nil {
			return false
		}
		if _, err := w.Write(data); err != nil {
			return false
		}
		if _, err := w.Write([]byte("\n\n")); err != nil {
			return false
		}
		flusher.Flush()
		return true
	}

	// Send initial snapshot immediately on connect.
	if !writeEvent(p.buildStatusJSON()) {
		return
	}

	shutdownDone := (<-chan struct{})(nil)
	if p.shutdownCtx != nil {
		shutdownDone = p.shutdownCtx.Done()
	}
	keepalive := time.NewTicker(streamKeepaliveTick)
	defer keepalive.Stop()

	for {
		select {
		case <-r.Context().Done():
			return
		case <-shutdownDone:
			return
		case payload := <-sub.ch:
			if !writeEvent(payload) {
				return
			}
		case <-keepalive.C:
			if _, err := w.Write([]byte(": keepalive\n\n")); err != nil {
				return
			}
			flusher.Flush()
		}
	}
}

func (p *proxy) setShutdownContext(ctx context.Context) {
	p.shutdownCtx = ctx
	if ctx != nil && p.streamHub != nil {
		go func() {
			<-ctx.Done()
			p.streamHub.closeAll()
		}()
	}
}
