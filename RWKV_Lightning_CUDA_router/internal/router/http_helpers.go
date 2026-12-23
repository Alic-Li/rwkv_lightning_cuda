package router

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"path"
	"strings"
)

type flushingWriter struct{ http.ResponseWriter }

func (w flushingWriter) Write(p []byte) (int, error) {
	n, err := w.ResponseWriter.Write(p)
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
	return n, err
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

type bodyReadError struct {
	status int
	msg    string
}

func (e *bodyReadError) Error() string { return e.msg }

func bodyErrorStatus(err error) int {
	var be *bodyReadError
	if errors.As(err, &be) && be.status != 0 {
		return be.status
	}
	return http.StatusRequestEntityTooLarge
}

func canonicalPath(raw string) string {
	return path.Clean("/" + raw)
}

func readBodyLimit(r *http.Request, maxBody int64) ([]byte, bool, error) {
	encoding := strings.ToLower(strings.TrimSpace(r.Header.Get("Content-Encoding")))
	switch encoding {
	case "", "identity":
		if maxBody > 0 && r.ContentLength > maxBody {
			return nil, false, &bodyReadError{status: http.StatusRequestEntityTooLarge, msg: "request body exceeds configured limit"}
		}
		reader := io.Reader(r.Body)
		if maxBody > 0 {
			reader = io.LimitReader(r.Body, maxBody+1)
		}
		body, err := io.ReadAll(reader)
		if err != nil {
			return nil, false, &bodyReadError{status: http.StatusBadRequest, msg: err.Error()}
		}
		if maxBody > 0 && int64(len(body)) > maxBody {
			return nil, false, &bodyReadError{status: http.StatusRequestEntityTooLarge, msg: "request body exceeds configured limit"}
		}
		return body, false, nil

	case "gzip":
		// Bound compressed input as well as decompressed output to prevent zip-bomb memory exhaustion.
		rawReader := io.Reader(r.Body)
		if maxBody > 0 {
			if r.ContentLength > maxBody {
				return nil, false, &bodyReadError{status: http.StatusRequestEntityTooLarge, msg: "compressed request body exceeds configured limit"}
			}
			rawReader = io.LimitReader(r.Body, maxBody+1)
		}
		raw, err := io.ReadAll(rawReader)
		if err != nil {
			return nil, false, &bodyReadError{status: http.StatusBadRequest, msg: err.Error()}
		}
		if maxBody > 0 && int64(len(raw)) > maxBody {
			return nil, false, &bodyReadError{status: http.StatusRequestEntityTooLarge, msg: "compressed request body exceeds configured limit"}
		}
		gz, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, false, &bodyReadError{status: http.StatusBadRequest, msg: "invalid gzip request body"}
		}
		defer gz.Close()
		decLimit := maxBody
		if decLimit <= 0 {
			decLimit = 537919488 // default 512 MiB zip-bomb guard when max_request_body_bytes is unset
		}
		decReader := io.LimitReader(gz, decLimit+1)
		body, err := io.ReadAll(decReader)
		if err != nil {
			return nil, false, &bodyReadError{status: http.StatusBadRequest, msg: "corrupted gzip request body"}
		}
		if int64(len(body)) > decLimit {
			return nil, false, &bodyReadError{status: http.StatusRequestEntityTooLarge, msg: "decompressed request body exceeds configured limit"}
		}
		return body, true, nil

	default:
		return nil, false, &bodyReadError{status: http.StatusUnsupportedMediaType, msg: "unsupported Content-Encoding: " + encoding}
	}
}

func (p *proxy) readBody(r *http.Request) ([]byte, bool, error) {
	return readBodyLimit(r, p.maxBody)
}

func usesSessionAffinity(path string) bool {
	return strings.HasPrefix(path, "/state/") || strings.Contains(path, "completion") || strings.Contains(path, "translate") || strings.Contains(path, "FIM") || strings.Contains(path, "big_batch")
}

func batchSize(r *http.Request, body []byte) (int64, string) {
	path := r.URL.Path
	if !usesSessionAffinity(path) {
		return 1, ""
	}
	var payload map[string]json.RawMessage
	if json.Unmarshal(body, &payload) != nil {
		return 1, ""
	}
	session := ""
	if raw := payload["session_id"]; raw != nil {
		_ = json.Unmarshal(raw, &session)
	}
	if session == "" {
		session = strings.TrimSpace(r.Header.Get("X-RWKV-Session-Id"))
	}
	for _, key := range []string{"contents", "text_list", "prompts", "inputs", "prompt"} {
		var values []json.RawMessage
		if raw := payload[key]; raw != nil && json.Unmarshal(raw, &values) == nil && len(values) > 0 {
			return int64(len(values)), session
		}
	}
	for _, key := range []string{"bsz", "batch_size"} {
		var value int64
		if raw := payload[key]; raw != nil && json.Unmarshal(raw, &value) == nil && value > 0 {
			return value, session
		}
	}
	return 1, session
}

func isOpenAIModelValidatedPath(p string) bool {
	return p == "/v1/chat/completions" || p == "/v1/completions" || p == "/v1/responses"
}

// extractRoutingHints reads explicit pool selection (X-RWKV-Pool header, JSON "pool", or "<pool>/<model>")
// and target model from the request, returning a cleaned body when gateway-only fields were stripped or rewritten.
func (p *proxy) extractRoutingHints(r *http.Request, body []byte) (poolName, modelName string, cleaned []byte) {
	cleaned = body
	poolName = strings.TrimSpace(r.Header.Get("X-RWKV-Pool"))
	if poolName == "" {
		poolName = strings.TrimSpace(r.URL.Query().Get("pool"))
	}
	if len(body) == 0 {
		return poolName, "", cleaned
	}
	var payload map[string]json.RawMessage
	if json.Unmarshal(body, &payload) != nil {
		return poolName, "", cleaned
	}
	modified := false
	if raw := payload["pool"]; raw != nil {
		var bodyPool string
		if json.Unmarshal(raw, &bodyPool) == nil && strings.TrimSpace(bodyPool) != "" {
			if poolName == "" {
				poolName = strings.TrimSpace(bodyPool)
			}
			delete(payload, "pool")
			modified = true
		}
	}
	if raw := payload["model"]; raw != nil {
		var m string
		if json.Unmarshal(raw, &m) == nil {
			m = strings.TrimSpace(m)
			if idx := strings.IndexByte(m, '/'); idx > 0 {
				prefix := m[:idx]
				rest := m[idx+1:]
				if rest != "" && p.scheduler.poolByName(prefix) != nil {
					if poolName == "" {
						poolName = prefix
					}
					modelName = rest
					payload["model"], _ = json.Marshal(rest)
					modified = true
				} else {
					modelName = m
				}
			} else {
				modelName = m
			}
		}
	}
	// OpenAI endpoints check the loaded ID, so forward the model behind an alias.
	if modelName != "" && isOpenAIModelValidatedPath(r.URL.Path) {
		if resolved := p.scheduler.resolveAlias(poolName, modelName); resolved != modelName {
			payload["model"], _ = json.Marshal(resolved)
			modified = true
		}
	}
	if modified {
		if encoded, err := json.Marshal(payload); err == nil {
			cleaned = encoded
		}
	}
	return poolName, modelName, cleaned
}

func requestPoolFilter(r *http.Request) string {
	if v := strings.TrimSpace(r.Header.Get("X-RWKV-Pool")); v != "" {
		return v
	}
	return strings.TrimSpace(r.URL.Query().Get("pool"))
}

func copyHeaders(dst, src http.Header) {
	for k, values := range src {
		if hopHeader(k) {
			continue
		}
		dst.Del(k)
		for _, v := range values {
			dst.Add(k, v)
		}
	}
}

func hopHeader(k string) bool {
	switch strings.ToLower(k) {
	case "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "x-admin-key", "x-rwkv-pool":
		return true
	}
	return false
}

func applyBackendPassword(h http.Header, password string) {
	if password != "" {
		h.Set("Authorization", "Bearer "+password)
	}
}

func joinPath(base, request string) string {
	return strings.TrimRight(base, "/") + "/" + strings.TrimLeft(request, "/")
}
