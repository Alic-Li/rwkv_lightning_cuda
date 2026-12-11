package router

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
)

const adminKeyEnvVar = "RWKV_GATEWAY_ADMIN_KEY"

type adminAuth struct {
	enabled         bool
	keyHash         [32]byte
	protectAdapters bool
}

func newAdminAuth(c config) (*adminAuth, error) {
	auth := &adminAuth{
		protectAdapters: c.ProtectAdapters,
	}
	if envKey := strings.TrimSpace(os.Getenv(adminKeyEnvVar)); envKey != "" {
		auth.keyHash = sha256.Sum256([]byte(envKey))
		auth.enabled = true
		return auth, nil
	}
	if hexHash := strings.TrimSpace(c.AdminKeySHA256); hexHash != "" {
		decoded, err := hex.DecodeString(hexHash)
		if err != nil || len(decoded) != sha256.Size {
			return nil, fmt.Errorf("admin_key_sha256 must be a 64-character hex SHA-256 digest")
		}
		copy(auth.keyHash[:], decoded)
		auth.enabled = true
		return auth, nil
	}
	if key := strings.TrimSpace(c.AdminKey); key != "" {
		auth.keyHash = sha256.Sum256([]byte(key))
		auth.enabled = true
		return auth, nil
	}
	return auth, nil
}

func extractAdminKey(r *http.Request) string {
	if key := strings.TrimSpace(r.Header.Get("X-Admin-Key")); key != "" {
		return key
	}
	authz := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(authz) > 7 && strings.EqualFold(authz[:7], "Bearer ") {
		return strings.TrimSpace(authz[7:])
	}
	return ""
}

func (a *adminAuth) check(r *http.Request) (int, string) {
	if a == nil || !a.enabled {
		log.Printf("router admin_audit method=%s path=%q remote=%q result=denied reason=admin_key_unconfigured", r.Method, r.URL.Path, r.RemoteAddr)
		return http.StatusForbidden, "admin_key is not configured on this gateway"
	}
	token := extractAdminKey(r)
	if token == "" {
		log.Printf("router admin_audit method=%s path=%q remote=%q result=denied reason=missing_key", r.Method, r.URL.Path, r.RemoteAddr)
		return http.StatusUnauthorized, "missing admin key (use Authorization: Bearer <key> or X-Admin-Key)"
	}
	got := sha256.Sum256([]byte(token))
	if subtle.ConstantTimeCompare(got[:], a.keyHash[:]) != 1 {
		log.Printf("router admin_audit method=%s path=%q remote=%q result=denied reason=invalid_key", r.Method, r.URL.Path, r.RemoteAddr)
		return http.StatusUnauthorized, "invalid admin key"
	}
	log.Printf("router admin_audit method=%s path=%q remote=%q result=allowed", r.Method, r.URL.Path, r.RemoteAddr)
	return http.StatusOK, ""
}

func (a *adminAuth) requireAdmin(w http.ResponseWriter, r *http.Request) bool {
	code, msg := a.check(r)
	if code == http.StatusOK {
		return true
	}
	writeJSON(w, code, map[string]any{"error": msg})
	return false
}

func isProtectedServerControlRoute(cleanLowerPath string) bool {
	return cleanLowerPath == "/v1/server/stop" || cleanLowerPath == "/v1/server/pause" || cleanLowerPath == "/v1/server/resume"
}

func isBlockedDirectModelLoadRoute(cleanLowerPath string) bool {
	return cleanLowerPath == "/v1/model/load"
}

func (p *proxy) serveGatewayAuthInfo(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		w.Header().Set("Allow", "GET")
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJSON(w, http.StatusOK, map[string]any{
		"key_required": p.auth != nil && p.auth.enabled,
	})
}

func (p *proxy) serveGatewayAuthVerify(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", "POST")
		writeJSON(w, http.StatusMethodNotAllowed, map[string]any{"error": "method not allowed"})
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	if p.auth == nil || !p.auth.enabled {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "key_required": false})
		return
	}
	code, msg := p.auth.check(r)
	if code == http.StatusOK {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true})
		return
	}
	writeJSON(w, http.StatusUnauthorized, map[string]any{"error": msg})
}
