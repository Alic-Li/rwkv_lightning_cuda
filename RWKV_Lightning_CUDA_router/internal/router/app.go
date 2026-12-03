package router

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/BurntSushi/toml"
)

// version is stamped by release builds via
// -ldflags "-X rwkv-lightning-cuda-router/internal/router.version=v<VERSION>".
var version = "dev"

// versionLine is the --version output: "<program> <version>" on one line,
// without the tag's "v" prefix so it matches the C++ binaries.
func versionLine() string {
	return "rwkv_router " + strings.TrimPrefix(version, "v")
}

func newGatewayProxy(c config, client *http.Client) (*proxy, error) {
	s, err := newScheduler(c)
	if err != nil {
		return nil, err
	}
	auth, err := newAdminAuth(c)
	if err != nil {
		return nil, err
	}
	dashEnabled, err := c.dashboardEnabled()
	if err != nil {
		return nil, err
	}
	store := newStateStore(c.StateFile)
	if store != nil {
		persisted, err := store.load()
		if err != nil {
			return nil, err
		}
		if err := s.applyPersistedState(persisted); err != nil {
			return nil, err
		}
	}
	policy, err := configuredUploadPolicy(c)
	if err != nil {
		return nil, err
	}
	adapterPolicy, err := configuredAdapterUploadPolicy(c)
	if err != nil {
		return nil, err
	}
	if client == nil {
		client = &http.Client{
			Transport: &http.Transport{
				Proxy:                 http.ProxyFromEnvironment,
				MaxIdleConns:          1024,
				MaxIdleConnsPerHost:   256,
				IdleConnTimeout:       30 * time.Second,
				ResponseHeaderTimeout: 0,
				ExpectContinueTimeout: time.Second,
			},
		}
	}
	return &proxy{
		adapterUploadPolicy: adapterPolicy,
		uploadPolicy:        policy,
		scheduler:           s,
		maxBody:             c.MaxRequestBodyBytes,
		timeout:             time.Duration(c.RequestTimeoutSeconds) * time.Second,
		client:              client,
		auth:                auth,
		stateStore:          store,
		healthTimeout:       c.healthTimeout(),
		preFirstByteRetries: c.preFirstByteRetries(),
		dashboardEnabled:    dashEnabled,
		streamHub:           newStatusStreamHub(),
	}, nil
}

func Main() {
	path := flag.String("config", "config.toml", "TOML configuration file")
	stateFlag := flag.String("state", "", "Optional runtime state.json path (overrides state_file in TOML)")
	showVersion := flag.Bool("version", false, "print the version and exit")
	flag.BoolVar(showVersion, "v", false, "print the version and exit")
	flag.Parse()
	if *showVersion {
		fmt.Println(versionLine())
		return
	}
	var c config
	meta, err := toml.DecodeFile(*path, &c)
	if err != nil {
		log.Fatalf("read config: %v", err)
	}
	if unknown := meta.Undecoded(); len(unknown) > 0 {
		log.Fatalf("read config: unknown TOML key %q", unknown[0])
	}
	if strings.TrimSpace(*stateFlag) != "" {
		c.StateFile = strings.TrimSpace(*stateFlag)
	}
	p, err := newGatewayProxy(c, nil)
	if err != nil {
		log.Fatalf("invalid config: %v", err)
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	p.setShutdownContext(ctx)
	p.startHealthLoop(ctx, c.healthInterval(), c.healthTimeout())

	server := &http.Server{
		Addr:              c.Listen,
		Handler:           p,
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	go func() {
		<-ctx.Done()
		shutCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = server.Shutdown(shutCtx)
	}()

	log.Printf("RWKV gateway listening on %s with %d backends across %d pools (admin_auth=%v, state_file=%q)",
		c.Listen, len(p.scheduler.snapshotBackends()), len(p.scheduler.pools), p.auth.enabled, c.StateFile)
	if err := server.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
}
