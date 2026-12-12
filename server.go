package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"time"
)

// errLoadFailed marks a server that never became healthy (a model/context
// load failure). That outcome is deterministic for a given config and box -
// re-running on resume just burns minutes reaching the same wall - so the
// harness records it and skips the candidate unless -force is given (or the
// candidate's flags change). An interrupted run is NOT a load failure.
var errLoadFailed = errors.New("server failed to load")

// stopGrace is how long a server gets to exit after SIGTERM before SIGKILL.
var stopGrace = 60 * time.Second

// healthTimeout bounds how long a server may take to become healthy;
// healthPoll is how often /health is polled meanwhile.
var (
	healthTimeout = 20 * time.Minute
	healthPoll    = 2 * time.Second
)

// guardOrphan makes the kernel kill the child if this process dies without
// getting to stop it (kill -9, OOM killer): an orphaned llama server would
// keep holding GPU memory and make the next candidate fail to load.
// Pdeathsig is tied to the parent *thread*; the Go runtime never retires a
// thread unless it exited while locked, and withAffinity always unlocks.
func guardOrphan(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.Pdeathsig = syscall.SIGKILL
}

// serverProc is a started llama server. There is exactly one Wait, owned by
// a goroutine that closes done; everything else only watches done, so no
// state of the exec.Cmd is read concurrently with it.
type serverProc struct {
	cmd  *exec.Cmd
	done chan struct{} // closed once the process has exited and been reaped
}

func startServer(cmd *exec.Cmd, pin []int) (*serverProc, error) {
	guardOrphan(cmd)
	// the server inherits our affinity at execve; the harness can release it
	if err := withAffinity(pin, cmd.Start); err != nil {
		return nil, err
	}
	p := &serverProc{cmd: cmd, done: make(chan struct{})}
	go func() {
		_ = cmd.Wait()
		close(p.done)
	}()
	return p, nil
}

// stop terminates the server (SIGTERM, then SIGKILL after stopGrace) and
// waits for it to be gone. Safe to call any number of times.
func (p *serverProc) stop() {
	select {
	case <-p.done:
		return
	default:
	}
	_ = p.cmd.Process.Signal(syscall.SIGTERM)
	select {
	case <-p.done:
	case <-time.After(stopGrace):
		_ = p.cmd.Process.Kill()
		<-p.done
	}
}

// runTier2 starts llama-server with the given flags and benchmarks it at
// each workload depth over the OpenAI-compatible API. Depths whose repeats
// all completed are returned even when a later depth fails; a cancelled ctx
// is returned as ctx.Err().
func runTier2(ctx context.Context, cand *Candidate, resolved map[string]string, wl Workload, modelPath, llamaBin, runDir string, warm *gpuWarm) ([]DepthResult, error) {
	if resolved == nil {
		return nil, fmt.Errorf("broken inherit chain")
	}

	port, err := freePort()
	if err != nil {
		return nil, err
	}

	args := []string{"serve"}
	args = append(args, "--host", "127.0.0.1", "--port", fmt.Sprintf("%d", port))
	// keep the prompt cache small and deterministic for benchmarking
	if _, ok := resolved["cache-ram"]; !ok {
		args = append(args, "--cache-ram", "512")
	}
	args = append(args, serverArgs(resolved)...)
	if isHFRef(modelPath) {
		args = append(args, "-hf", modelPath)
	} else {
		args = append(args, "-m", modelPath)
	}

	logPath := serverLogPath(runDir, cand.Name)
	logF, err := os.Create(logPath)
	if err != nil {
		return nil, err
	}
	defer logF.Close()

	cmd := exec.Command(llamaBin, args...)
	cmd.Stderr = logF // llama logs to stderr; stdout stays /dev/null
	srv, err := startServer(cmd, pinCPUs(resolved))
	if err != nil {
		return nil, err
	}
	// runs before logF.Close (LIFO): the final log chunk that only appears
	// on shutdown (memory breakdown) still lands in the log
	defer srv.stop()

	url := fmt.Sprintf("http://127.0.0.1:%d", port)
	healthCtx, cancel := context.WithTimeout(ctx, healthTimeout)
	defer cancel()
	if err := waitHealthy(healthCtx, url+"/health", srv.done); err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err() // interrupted: says nothing about the config
		}
		// include the tail of the log for quick diagnosis
		return nil, fmt.Errorf("%w: %v\nlog tail:\n%s", errLoadFailed, err, tailOf(logPath, 12))
	}

	// warmup: trigger shader compilation / lazy init on a throwaway request
	if wl.Warmup {
		if _, err := completion(ctx, url, "hello, this is a warmup request.", 8, 30*time.Minute); err != nil {
			return nil, fmt.Errorf("warmup request failed: %w", err)
		}
	}

	// let the GPU spend its boost allowance on throwaway prefills, so every
	// measured row runs in the sustained state (see warm.go)
	warm.run(ctx, cand.Name, func(stop context.Context) error {
		depth := 1024
		if len(wl.Depths) > 0 && wl.Depths[0] < depth {
			depth = wl.Depths[0]
		}
		// the request in flight finishes (stop only ends the loop): cutting
		// a prefill short would leave the slot half-filled for the next one
		for k := 0; stop.Err() == nil; k++ {
			if _, err := completion(ctx, url, makePrompt(depth, 1000+k, 0), 4, requestTimeout(depth)); err != nil {
				if ctx.Err() != nil {
					return nil
				}
				return err
			}
		}
		return nil
	})
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}

	var out []DepthResult
	for i, depth := range wl.Depths {
		reps := make([]DepthResult, 0, wl.Repeats)
		for r := 0; r < wl.Repeats; r++ {
			smp := startGPUSampler()
			d, err := completion(ctx, url, makePrompt(depth, i, r), wl.Gen, requestTimeout(depth))
			g := smp.stop()
			d.GPUMHz, d.GPUTempC = g.MHz, g.TempC
			if err != nil {
				// keep the depths measured so far; one bad depth should not
				// discard the whole candidate
				return out, fmt.Errorf("depth %d repeat %d: %w", depth, r, err)
			}
			reps = append(reps, d)
		}
		d := aggregateRepeats(reps)
		d.Depth = depth
		out = append(out, d)
		acc := ""
		if d.acceptRate() >= 0 {
			acc = fmt.Sprintf(" acc=%.2f", d.acceptRate())
		}
		mean := ""
		if d.Repeats > 1 {
			mean = fmt.Sprintf(" (mean of %d)", d.Repeats)
		}
		fmt.Printf("  [%s] depth %6d (prompt %6d): pp %7.1f t/s, tg %7.2f t/s%s%s\n",
			cand.Name, depth, d.PromptN, d.PP, d.TG, acc, mean)
	}
	return out, nil
}

// aggregateRepeats folds the repeats of one depth into a single row: mean
// pp and tg, pooled speculative counts (so the acceptance rate is over all
// drafted tokens). Failed repeats (zero pp or tg) are left out; if none is
// valid the result is a zero row, which resume will re-measure.
func aggregateRepeats(rs []DepthResult) DepthResult {
	var out DepthResult
	var pp, tg float64
	var promptN, mhz, temp, nMHz, nTemp, n int
	for _, r := range rs {
		if !rowValid(r) {
			continue
		}
		n++
		pp += r.PP
		tg += r.TG
		promptN += r.PromptN
		out.DraftN += r.DraftN
		out.DraftAcc += r.DraftAcc
		if r.GPUMHz > 0 {
			mhz += r.GPUMHz
			nMHz++
		}
		if r.GPUTempC > 0 {
			temp += r.GPUTempC
			nTemp++
		}
		out.At = r.At
		out.Depth = r.Depth
	}
	if n == 0 {
		return DepthResult{Depth: out.Depth, At: out.At}
	}
	out.PP = pp / float64(n)
	out.TG = tg / float64(n)
	out.PromptN = (promptN + n/2) / n
	if nMHz > 0 {
		out.GPUMHz = (mhz + nMHz/2) / nMHz
	}
	if nTemp > 0 {
		out.GPUTempC = (temp + nTemp/2) / nTemp
	}
	if n > 1 {
		out.Repeats = n
	}
	return out
}

// requestTimeout bounds one depth: a prefill at a pessimistic 10 t/s plus
// room for the decode and slow hardware. 262144 ctx -> about 7.8 h.
func requestTimeout(depth int) time.Duration {
	return 30*time.Minute + time.Duration(float64(depth)/600.0)*time.Minute
}

type completionResp struct {
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
	Timings struct {
		PromptN         int     `json:"prompt_n"`
		PromptPerSecond float64 `json:"prompt_per_second"`
		PredictedN      int     `json:"predicted_n"`
		PredictedPerSec float64 `json:"predicted_per_second"`
		DraftN          int     `json:"draft_n"`
		DraftNAccepted  int     `json:"draft_n_accepted"`
	} `json:"timings"`
}

func completion(ctx context.Context, url, prompt string, maxTokens int, timeout time.Duration) (DepthResult, error) {
	body, _ := json.Marshal(map[string]any{
		"prompt":      prompt,
		"max_tokens":  maxTokens,
		"temperature": 0,
		"stream":      false,
		// the synthetic prompt can end on a spot where the model emits EOS at
		// token 1, which would measure a 0.00 tg depth; force the full decode
		"ignore_eos": true,
	})
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, "POST", url+"/v1/completions", bytes.NewReader(body))
	if err != nil {
		return DepthResult{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return DepthResult{}, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return DepthResult{}, err
	}
	if resp.StatusCode != 200 {
		return DepthResult{}, fmt.Errorf("http %d: %.500s", resp.StatusCode, string(data))
	}
	var cr completionResp
	if err := json.Unmarshal(data, &cr); err != nil {
		return DepthResult{}, fmt.Errorf("bad response json: %w", err)
	}
	d := DepthResult{
		PromptN:  cr.Timings.PromptN,
		PP:       cr.Timings.PromptPerSecond,
		TG:       cr.Timings.PredictedPerSec,
		DraftN:   cr.Timings.DraftN,
		DraftAcc: cr.Timings.DraftNAccepted,
		At:       time.Now().UTC().Format(time.RFC3339),
	}
	if d.PromptN == 0 {
		d.PromptN = cr.Usage.PromptTokens
	}
	return d, nil
}

// makePrompt builds a deterministic ~depth-token prompt that is unique per
// (depth, repeat) so the server prompt cache never serves a repeat.
func makePrompt(depth, which, repeat int) string {
	base := "The quick brown fox jumps over the lazy dog near the riverbank while the farmer counts the remaining grain in the barn and the children watch the smoke rise from the evening fire. "
	// roughly 4.6 chars per token
	n := int(float64(depth) * 4.6 / float64(len(base)))
	if n < 1 {
		n = 1
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Benchmark sample %d-%d. ", which+1, repeat+1)
	for i := 0; i < n; i++ {
		b.WriteString(base)
	}
	return b.String()
}

// waitHealthy polls url until it answers 200. It fails fast when the
// server process exits (done closes) instead of waiting out ctx.
func waitHealthy(ctx context.Context, url string, done <-chan struct{}) error {
	tick := time.NewTicker(healthPoll)
	defer tick.Stop()
	for {
		req, _ := http.NewRequestWithContext(ctx, "GET", url, nil)
		resp, err := http.DefaultClient.Do(req)
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode == 200 {
				return nil
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-done:
			// the process is gone: a load failure, not a slow start - fail now
			return fmt.Errorf("server process exited before becoming healthy")
		case <-tick.C:
		}
	}
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

var buildRe = regexp.MustCompile(`build: (\d+ \([0-9a-f]+\))`)

func extractBuild(logPath string) string {
	data, err := os.ReadFile(logPath)
	if err != nil {
		return ""
	}
	if loc := buildRe.FindSubmatch(data); loc != nil {
		return string(loc[1])
	}
	return ""
}

func serverLogPath(dir, cand string) string {
	return filepath.Join(dir, "server-"+cand+".log")
}

func tailOf(path string, n int) string {
	data, err := os.ReadFile(path)
	if err != nil {
		return "(no log)"
	}
	// cheap approach: keep the last n lines of the whole file; logs are small
	lines := strings.Split(string(data), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}
