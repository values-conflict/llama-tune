package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// ---- synthetic GGUF files ----------------------------------------------

type ggufKVSpec struct {
	key string
	typ uint32
	val any
}

func kvStr(k, v string) ggufKVSpec        { return ggufKVSpec{k, 8, v} }
func kvU32(k string, v uint32) ggufKVSpec { return ggufKVSpec{k, 4, v} }
func kvU64(k string, v uint64) ggufKVSpec { return ggufKVSpec{k, 10, v} }

// kvArrU32 is an array of uint32 (type 9 with element type 4).
func kvArrU32(k string, v ...uint32) ggufKVSpec { return ggufKVSpec{k, 9, v} }

func putU32(b *bytes.Buffer, v uint32) { binary.Write(b, binary.LittleEndian, v) }
func putU64(b *bytes.Buffer, v uint64) { binary.Write(b, binary.LittleEndian, v) }
func putStr(b *bytes.Buffer, s string) {
	putU64(b, uint64(len(s)))
	b.WriteString(s)
}

func putKV(b *bytes.Buffer, kv ggufKVSpec) {
	putStr(b, kv.key)
	putU32(b, kv.typ)
	switch kv.typ {
	case 4:
		putU32(b, kv.val.(uint32))
	case 8:
		putStr(b, kv.val.(string))
	case 10:
		putU64(b, kv.val.(uint64))
	case 9:
		vals := kv.val.([]uint32)
		putU32(b, 4)
		putU64(b, uint64(len(vals)))
		for _, v := range vals {
			putU32(b, v)
		}
	default:
		panic(fmt.Sprintf("test helper: unsupported kv type %d", kv.typ))
	}
}

// ggufBytes renders a GGUF v3 header: kvs, then one tensor-info entry per
// tensor name (no tensor data - the scanner never reads it).
func ggufBytes(kvs []ggufKVSpec, tensors []string) []byte {
	var b bytes.Buffer
	putU32(&b, 0x46554747)
	putU32(&b, 3)
	putU64(&b, uint64(len(tensors)))
	putU64(&b, uint64(len(kvs)))
	for _, kv := range kvs {
		putKV(&b, kv)
	}
	for _, name := range tensors {
		putStr(&b, name)
		putU32(&b, 1)  // ndim
		putU64(&b, 32) // dim
		putU32(&b, 0)  // type
		putU64(&b, 0)  // offset
	}
	return b.Bytes()
}

func writeFile(t *testing.T, path string, data []byte) string {
	t.Helper()
	if err := os.WriteFile(path, data, 0644); err != nil {
		t.Fatal(err)
	}
	return path
}

// testModelKVs is a small, ordinary llama-style model: 4 layers, 8 heads,
// 2 kv heads, embd 64, trained ctx 8192.
func testModelKVs() []ggufKVSpec {
	return []ggufKVSpec{
		kvStr("general.architecture", "llama"),
		kvU32("general.file_type", 2),
		kvU32("llama.block_count", 4),
		kvU32("llama.embedding_length", 64),
		kvU32("llama.context_length", 8192),
		kvU32("llama.attention.head_count", 8),
		kvU32("llama.attention.head_count_kv", 2),
	}
}

func testModelTensors() []string {
	var names []string
	for i := 0; i < 4; i++ {
		names = append(names,
			fmt.Sprintf("blk.%d.attn_k.weight", i),
			fmt.Sprintf("blk.%d.attn_v.weight", i))
	}
	return names
}

// newTestModel writes the small model and returns its path.
func newTestModel(t *testing.T) string {
	t.Helper()
	return writeFile(t, filepath.Join(t.TempDir(), "model.gguf"),
		ggufBytes(testModelKVs(), testModelTensors()))
}

// ---- a fake `llama` binary ----------------------------------------------
//
// The test binary doubles as the llama executable: a two-line shell wrapper
// re-execs it with LLAMA_TUNE_FAKE=1, and TestMain then runs fakeLlama
// instead of the tests. Behavior is driven by env vars:
//
//	FAKE_LOG         file that gets one line per bench/serve/completion/...
//	FAKE_SERVE_FAIL  `serve` exits 1 when its args contain this substring
//	FAKE_HANG=1      measured completions never answer (warmup still does)
//	FAKE_FIT_FAIL=1  `fit-params` exits 1
//	FAKE_BENCH_HANG=1  `bench` prints one progress marker, then hangs
//	FAKE_BENCH_CLOCKS=<file>  `bench` prints a marker per test and, as test k starts,
//	                   writes a shader clock of 1000+100k MHz to <file> (a pp_dpm_sclk)
//	FAKE_BUFFERS=1   `serve` reports Inkling-like buffer sizes (see fakeBuffers)
//	FAKE_MEM_LIMIT   with FAKE_BUFFERS: fail to allocate beyond this many MiB
//	FAKE_TG_BY_THREADS=1  tier-2 tg = --threads x (repeat+1), so candidates differ
//	(a bench with -r 100000 is the GPU warm-up: it blocks until killed)

func TestMain(m *testing.M) {
	if os.Getenv("LLAMA_TUNE_FAKE") == "1" {
		os.Exit(fakeLlama(os.Args[1:]))
	}
	healthPoll = 50 * time.Millisecond                          // fake servers come up in milliseconds
	stallPoll = 20 * time.Millisecond                           // the default stall limit is 30m+, so this cannot misfire
	gpuSysRoot = "/nonexistent"                                 // never read the dev machine real GPU; tests opt in with a fixture
	procCpuinfo, procOSRelease = "/nonexistent", "/nonexistent" // nor its CPU, kernel, or ~/.cache
	stateDir = func() string { return "" }                      // tests that want persistence point it at a temp dir
	gpuPoll = 10 * time.Millisecond
	benchPoll = 10 * time.Millisecond
	os.Exit(m.Run())
}

// fakeBin installs the wrapper and a fresh log; returns both paths.
func fakeBin(t *testing.T) (bin, logPath string) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	bin = filepath.Join(dir, "llama")
	script := fmt.Sprintf("#!/bin/sh\nLLAMA_TUNE_FAKE=1 exec '%s' \"$@\"\n", exe)
	if err := os.WriteFile(bin, []byte(script), 0755); err != nil {
		t.Fatal(err)
	}
	logPath = filepath.Join(dir, "fake.log")
	t.Setenv("FAKE_LOG", logPath)
	return bin, logPath
}

func fakeLogf(format string, a ...any) {
	p := os.Getenv("FAKE_LOG")
	if p == "" {
		return
	}
	f, err := os.OpenFile(p, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		return
	}
	defer f.Close()
	fmt.Fprintf(f, format+"\n", a...)
}

// fakeLogLines returns the fake's log lines starting with prefix.
func fakeLogLines(t *testing.T, logPath, prefix string) []string {
	t.Helper()
	data, _ := os.ReadFile(logPath)
	var out []string
	for _, l := range strings.Split(string(data), "\n") {
		if strings.HasPrefix(l, prefix) {
			out = append(out, l)
		}
	}
	return out
}

func argAfter(args []string, flag string) string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return args[i+1]
		}
	}
	return ""
}

func fakeLlama(args []string) int {
	if len(args) == 0 {
		return 2
	}
	joined := strings.Join(args, " ")
	switch args[0] {
	case "bench":
		fakeLogf("bench %s", joined)
		if argAfter(args, "-r") == "100000" {
			select {} // the GPU warm-up bench: runs until it is killed
		}
		if os.Getenv("FAKE_BENCH_HANG") == "1" {
			// one progress marker, then silence: a hung or thrashing bench
			fakeLogf("bench-pid %d", os.Getpid())
			fmt.Fprintln(os.Stderr, "llama-bench: benchmark 1/2: starting")
			select {}
		}
		threads, _ := strconv.Atoi(argAfter(args, "-t"))
		p, _ := strconv.Atoi(argAfter(args, "-p"))
		n, _ := strconv.Atoi(argAfter(args, "-n"))
		if clk := os.Getenv("FAKE_BENCH_CLOCKS"); clk != "" {
			depths := strings.Split(argAfter(args, "-d"), ",")
			k := 0
			for range depths {
				for range 2 { // a pp test, then a tg test
					k++
					fmt.Fprintf(os.Stderr, "llama-bench: benchmark %d/%d: starting\n", k, 2*len(depths))
					os.WriteFile(clk, []byte(fmt.Sprintf("0: 600Mhz \n1: %dMhz *\n", 1000+100*k)), 0644)
					time.Sleep(100 * time.Millisecond)
				}
			}
		}
		var rows []map[string]any
		for _, ds := range strings.Split(argAfter(args, "-d"), ",") {
			d, _ := strconv.Atoi(ds)
			common := map[string]any{"build_commit": "abc1234", "build_number": 42, "gpu_info": "fake gpu", "backends": "FAKE"}
			pp := map[string]any{"n_prompt": p, "n_gen": 0, "n_depth": d, "avg_ts": float64(1000 - d/100)}
			tg := map[string]any{"n_prompt": 0, "n_gen": n, "n_depth": d, "avg_ts": float64(50 + threads - d/1000)}
			for k, v := range common {
				pp[k], tg[k] = v, v
			}
			rows = append(rows, pp, tg)
		}
		json.NewEncoder(os.Stdout).Encode(rows)
		return 0

	case "fit-params":
		fakeLogf("fit-params %s", joined)
		if os.Getenv("FAKE_FIT_FAIL") == "1" {
			fmt.Fprintln(os.Stderr, "fit failed")
			return 1
		}
		ctx, _ := strconv.Atoi(argAfter(args, "-c"))
		// 2000 MiB of weights + 0.01 MiB per token for q4_0, 0.03 for f16
		perTok := 0.01
		if argAfter(args, "-ctk") == "f16" {
			perTok = 0.03
		}
		used := 2000 + int(perTok*float64(ctx))
		fmt.Fprintf(os.Stderr, "llama_params_fit: projected to use %d MiB of device memory vs. 100000 MiB of free memory\n", used)
		fmt.Printf("-c %d -ngl 99\n", ctx)
		return 0

	case "serve":
		if len(args) > 1 && args[1] == "-h" {
			fmt.Println("  --cache-type-k TYPE   KV cache type for K")
			fmt.Println("                        allowed values: f16, q8_0, q4_0, iq4_nl")
			return 0
		}
		fakeLogf("serve %s", joined)
		fakeLogf("pid %d", os.Getpid())
		if f := os.Getenv("FAKE_SERVE_FAIL"); f != "" && strings.Contains(joined, f) {
			fmt.Fprintln(os.Stderr, "fatal: cannot load model")
			return 1
		}
		fmt.Fprintln(os.Stderr, "build: 42 (abc1234) with fake")
		if os.Getenv("FAKE_BUFFERS") == "1" && !fakeBuffers(args) {
			return 1
		}
		threads, _ := strconv.Atoi(argAfter(args, "--threads"))
		var fakeMu sync.Mutex
		fakeDepths := map[int]int{}
		mux := http.NewServeMux()
		mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "ok") })
		mux.HandleFunc("/tokenize", func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Content string `json:"content"`
			}
			json.NewDecoder(r.Body).Decode(&req)
			// two characters a token, so a prompt of depth d is sized to d tokens
			json.NewEncoder(w).Encode(map[string]any{"tokens": make([]int, len(req.Content)/2)})
		})
		mux.HandleFunc("/v1/completions", func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Prompt    string `json:"prompt"`
				MaxTokens int    `json:"max_tokens"`
			}
			json.NewDecoder(r.Body).Decode(&req)
			// the file starts "// sample <depth>-<repeat+1>"; a depth's index is the
			// order the depths first arrive in, and the warm-up repeats (1001...)
			// count up from 1000 so they never collide with one
			var depth, rep, idx int
			if _, err := fmt.Sscanf(req.Prompt, "// sample %d-%d", &depth, &rep); err != nil {
				depth, rep = 0, 1 // the server's own warmup request
			}
			switch {
			case rep > warmRepeat:
				idx = rep - 1
			case depth == 0:
				idx = 0
			default:
				fakeMu.Lock()
				if i, ok := fakeDepths[depth]; ok {
					idx = i
				} else {
					idx = len(fakeDepths)
					fakeDepths[depth] = idx
				}
				fakeMu.Unlock()
				if os.Getenv("FAKE_HANG") == "1" {
					fakeLogf("hang")
					select {}
				}
			}
			fakeLogf("completion depth-index=%d repeat=%d", idx, rep-1)
			tg := float64(10 * rep) // repeat 0 -> 10, repeat 1 -> 20
			if os.Getenv("FAKE_TG_BY_THREADS") == "1" {
				tg = float64(threads) * float64(rep) // candidates differ by their --threads
			}
			json.NewEncoder(w).Encode(map[string]any{
				"usage": map[string]any{"prompt_tokens": len(req.Prompt) / 5},
				"timings": map[string]any{
					"prompt_n":             len(req.Prompt) / 5,
					"prompt_per_second":    float64(100 + idx),
					"predicted_n":          req.MaxTokens,
					"predicted_per_second": tg,
				},
			})
		})
		port := argAfter(args, "--port")
		fmt.Fprintf(os.Stderr, "srv  server_on_li: listening on http://127.0.0.1:%s\n", port)
		if err := http.ListenAndServe("127.0.0.1:"+port, mux); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		return 0
	}
	return 2
}

// captureStdout runs fn and returns what it wrote to os.Stdout.
func captureStdout(t *testing.T, fn func()) string {
	t.Helper()
	old := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	done := make(chan string)
	go func() {
		var b bytes.Buffer
		io.Copy(&b, r)
		done <- b.String()
	}()
	func() {
		defer func() { os.Stdout = old; w.Close() }()
		fn()
	}()
	return <-done
}

// fakeBuffers prints the buffer sizes a model like Inkling would report
// (weights 16000 MiB, a kv cache that grows with ctx, and a compute buffer
// that grows with ubatch x ctx: ~0.0976 MiB per ctx token at ub 512), and
// fails like llama does when FAKE_MEM_LIMIT (MiB) would be exceeded.
func fakeBuffers(args []string) bool {
	ctx, _ := strconv.Atoi(argAfter(args, "-c"))
	ub, _ := strconv.Atoi(argAfter(args, "-ub"))
	ratio := map[string]float64{"q4_0": 1, "iq4_nl": 1, "q8_0": 1.889, "f16": 3.556}[argAfter(args, "-ctk")]
	if ratio == 0 {
		ratio = 1
	}
	weights := 16000.0
	kv := (50 + 0.009*float64(ctx)) * ratio
	compute := 200 + 0.0976*float64(ub)/512*float64(ctx)
	fmt.Fprintf(os.Stderr, "load_tensors:      Vulkan0 model buffer size = %.2f MiB\n", weights)
	if limit, _ := strconv.ParseFloat(os.Getenv("FAKE_MEM_LIMIT"), 64); limit > 0 && weights+kv+compute > limit {
		fmt.Fprintf(os.Stderr, "ggml_gallocr_reserve_n_impl: failed to allocate Vulkan_Host buffer of size %d\n", int64(compute*1048576))
		fmt.Fprintln(os.Stderr, "graph_reserve: failed to allocate compute buffers")
		return false
	}
	fmt.Fprintf(os.Stderr, "llama_kv_cache:    Vulkan0 KV buffer size = %.2f MiB\n", kv)
	fmt.Fprintf(os.Stderr, "sched_reserve:    Vulkan0 compute buffer size = %.2f MiB\n", compute)
	return true
}

// mustRead returns a file's contents as a string.
func mustRead(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}
