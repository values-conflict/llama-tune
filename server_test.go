package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestWaitHealthy(t *testing.T) {
	ok := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	defer ok.Close()
	never := make(chan struct{})
	if err := waitHealthy(context.Background(), ok.URL, never); err != nil {
		t.Errorf("healthy server: %v", err)
	}

	// the process exits before the server ever answers: fail now, not after
	// the whole health timeout
	exited := make(chan struct{})
	close(exited)
	start := time.Now()
	err := waitHealthy(context.Background(), "http://127.0.0.1:1/health", exited)
	if err == nil || !strings.Contains(err.Error(), "exited") || time.Since(start) > time.Second {
		t.Errorf("exited process: %v after %v", err, time.Since(start))
	}

	// a cancelled context is reported as such
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := waitHealthy(ctx, "http://127.0.0.1:1/health", never); err != context.Canceled {
		t.Errorf("cancelled: %v", err)
	}
}

func TestCompletion(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/completions" || r.Method != "POST" {
			http.Error(w, "nope", 404)
			return
		}
		json.NewDecoder(r.Body).Decode(&got)
		w.Write([]byte(`{"usage":{"prompt_tokens":77},"timings":{"prompt_n":0,"prompt_per_second":123.5,"predicted_per_second":9.25,"draft_n":8,"draft_n_accepted":6}}`))
	}))
	defer srv.Close()

	d, err := completion(context.Background(), srv.URL, "hi", 16, time.Minute)
	if err != nil {
		t.Fatal(err)
	}
	if d.PP != 123.5 || d.TG != 9.25 || d.DraftN != 8 || d.DraftAcc != 6 || d.acceptRate() != 0.75 {
		t.Errorf("timings = %+v", d)
	}
	if d.PromptN != 77 { // falls back to usage when timings has none
		t.Errorf("prompt_n = %d", d.PromptN)
	}
	if _, err := time.Parse(time.RFC3339, d.At); err != nil {
		t.Errorf("measured_at = %q", d.At)
	}
	if got["prompt"] != "hi" || got["max_tokens"] != float64(16) || got["ignore_eos"] != true || got["temperature"] != float64(0) {
		t.Errorf("request body = %v", got)
	}

	bad := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Error(w, "overloaded", 503) }))
	defer bad.Close()
	if _, err := completion(context.Background(), bad.URL, "hi", 1, time.Minute); err == nil || !strings.Contains(err.Error(), "http 503") {
		t.Errorf("503: %v", err)
	}
	junk := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte("not json")) }))
	defer junk.Close()
	if _, err := completion(context.Background(), junk.URL, "hi", 1, time.Minute); err == nil {
		t.Error("a bad body must be an error")
	}
}

func TestServerProcStop(t *testing.T) {
	srv, err := startServer(exec.Command("sleep", "60"), nil)
	if err != nil {
		t.Skipf("cannot run sleep: %v", err)
	}
	start := time.Now()
	srv.stop()
	srv.stop() // idempotent: a second stop must neither block nor panic
	select {
	case <-srv.done:
	default:
		t.Error("done must be closed once stopped")
	}
	if time.Since(start) > 5*time.Second {
		t.Errorf("stop took %v", time.Since(start))
	}
	srv.stop() // and again after the fact
}

func TestServerProcStopEscalatesToKill(t *testing.T) {
	old := stopGrace
	stopGrace = 300 * time.Millisecond
	defer func() { stopGrace = old }()

	// ignores SIGTERM (an ignored disposition survives the exec)
	srv, err := startServer(exec.Command("sh", "-c", `trap "" TERM; exec sleep 60`), nil)
	if err != nil {
		t.Skipf("cannot run sh: %v", err)
	}
	time.Sleep(100 * time.Millisecond) // let the shell install the trap and exec
	start := time.Now()
	srv.stop()
	if d := time.Since(start); d < 250*time.Millisecond || d > 5*time.Second {
		t.Errorf("a TERM-proof process should be killed after the grace period, took %v", d)
	}
}

func TestServerProcSeesEarlyExit(t *testing.T) {
	srv, err := startServer(exec.Command("true"), nil)
	if err != nil {
		t.Skipf("cannot run true: %v", err)
	}
	select {
	case <-srv.done:
	case <-time.After(5 * time.Second):
		t.Fatal("done never closed for a process that exited")
	}
	srv.stop() // nothing to stop: must return immediately
}

func TestGuardOrphan(t *testing.T) {
	cmd := exec.Command("true")
	guardOrphan(cmd)
	if cmd.SysProcAttr == nil || cmd.SysProcAttr.Pdeathsig != syscall.SIGKILL {
		t.Errorf("SysProcAttr = %+v", cmd.SysProcAttr)
	}
	// an existing SysProcAttr is extended, not replaced
	cmd = exec.Command("true")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	guardOrphan(cmd)
	if !cmd.SysProcAttr.Setpgid || cmd.SysProcAttr.Pdeathsig != syscall.SIGKILL {
		t.Errorf("SysProcAttr = %+v", cmd.SysProcAttr)
	}
}

func TestMakePromptIsUniquePerDepthAndRepeat(t *testing.T) {
	seen := map[string]bool{}
	for which := 0; which < 3; which++ {
		for rep := 0; rep < 3; rep++ {
			p := makePrompt(4096, which, rep)
			if seen[p] {
				t.Errorf("prompt (%d,%d) repeats an earlier one", which, rep)
			}
			seen[p] = true
		}
	}
	if p := makePrompt(4096, 0, 0); !strings.HasPrefix(p, "Benchmark sample 1-1. ") {
		t.Errorf("prefix: %.40s", p)
	}
	// ~4.6 chars per token
	if n := len(makePrompt(10000, 0, 0)); n < 44000 || n > 48000 {
		t.Errorf("a 10000 token prompt is %d chars", n)
	}
	if len(makePrompt(0, 0, 0)) == 0 {
		t.Error("a zero depth still yields a prompt")
	}
}

func TestRequestTimeout(t *testing.T) {
	if requestTimeout(0) != 30*time.Minute {
		t.Errorf("floor = %v", requestTimeout(0))
	}
	if d := requestTimeout(262144); d < 7*time.Hour || d > 8*time.Hour {
		t.Errorf("262144 ctx = %v, want about 7.8h", d)
	}
	if requestTimeout(4096) >= requestTimeout(65536) {
		t.Error("deeper prompts get more time")
	}
}

func TestTailOfAndExtractBuild(t *testing.T) {
	dir := t.TempDir()
	log := filepath.Join(dir, "server.log")
	os.WriteFile(log, []byte("one\ntwo\nbuild: 4521 (a1b2c3d) with gcc\nthree\nfour\n"), 0644)
	if got := tailOf(log, 2); got != "four\n" && got != "three\nfour\n" && !strings.HasSuffix(got, "four\n") {
		t.Errorf("tail = %q", got)
	}
	if got := tailOf(log, 100); !strings.HasPrefix(got, "one\n") {
		t.Errorf("short file tail = %q", got)
	}
	if tailOf(filepath.Join(dir, "nope"), 3) != "(no log)" {
		t.Error("missing log")
	}
	if got := extractBuild(log); got != "4521 (a1b2c3d)" {
		t.Errorf("build = %q", got)
	}
	if extractBuild(filepath.Join(dir, "nope")) != "" {
		t.Error("missing log has no build")
	}
	if serverLogPath("d", "c") != filepath.Join("d", "server-c.log") {
		t.Error("serverLogPath")
	}
}

func TestFreePort(t *testing.T) {
	p, err := freePort()
	if err != nil || p <= 0 {
		t.Errorf("port = %d, %v", p, err)
	}
}
