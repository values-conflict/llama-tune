package main

import (
	"math"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// real lines from a llama.cpp log of Inkling-2-Mini on the HX 370 box
const realBufferLog = `
0.00.031.361 I srv    load_model: loading model '/x/Inkling-2-Mini-UD-Q4_K_XL.gguf'
0.19.145.223 I load_tensors:      Vulkan0 model buffer size = 16332.32 MiB
0.19.145.224 I load_tensors:  Vulkan_Host model buffer size =   469.31 MiB
0.19.200.000 I llama_context: Vulkan_Host  output buffer size =     0.76 MiB
0.19.300.000 I llama_kv_cache:    Vulkan0 KV buffer size =    72.00 MiB
0.19.300.001 I llama_kv_cache:    Vulkan0 KV buffer size =    67.50 MiB
0.19.310.000 I llama_memory_recurrent:    Vulkan0 RS buffer size =     3.66 MiB
0.19.400.000 I sched_reserve:    Vulkan0 compute buffer size =  1010.69 MiB
0.19.400.001 I sched_reserve: Vulkan_Host compute buffer size =    37.53 MiB
0.19.500.000 I srv  server_on_li: listening on http://127.0.0.1:27225
`

func TestParseBufferSizes(t *testing.T) {
	s := parseBufferSizes(realBufferLog)
	near := func(got, want float64) bool { return math.Abs(got-want) < 0.005 }
	if !near(s.ModelMiB, 16332.32+469.31) || !near(s.KVMiB, 72+67.5+3.66) || !near(s.ComputeMiB, 1010.69+37.53) {
		t.Errorf("sizes = %+v", s)
	}
	if z := parseBufferSizes("nothing to see here\n"); z != (bufferSizes{}) {
		t.Errorf("a log without buffer lines should parse to zero: %+v", z)
	}
}

func TestParseAllocFailure(t *testing.T) {
	// the failure lines from the real Inkling-2 run at ctx 524288, ubatch 1024
	log := `
0.19.145.856 E ggml_aligned_malloc: insufficient memory (attempted to allocate 49152.00 MB)
0.19.145.860 E ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 51539607584
0.19.146.733 E ggml_gallocr_reserve_n_impl: failed to allocate Vulkan_Host buffer of size 106423271424
0.19.146.736 E graph_reserve: failed to allocate compute buffers
`
	want := 106423271424.0 / 1048576
	if got := parseAllocFailure(log); math.Abs(got-want) > 0.01 {
		t.Errorf("largest failed allocation = %v MiB, want %v", got, want)
	}
	if parseAllocFailure("all fine") != 0 {
		t.Error("no failure, no size")
	}
}

func TestProbeArgs(t *testing.T) {
	join := func(a []string) string { return " " + strings.Join(a, " ") + " " }
	local := join(probeTarget{Model: "/m.gguf", Local: true}.args("q4_0", 16384, 4096, 512, 8080))
	for _, want := range []string{" serve ", " -m /m.gguf ", " -c 16384 ", " -b 4096 ", " -ub 512 ", " -ngl all ", " -fa on ",
		" -ctk q4_0 ", " -ctv q4_0 ", " -np 1 ", " --port 8080 ", " --no-warmup ", " -lv 4 "} {
		if !strings.Contains(local, want) {
			t.Errorf("args lack %q: %s", want, local)
		}
	}
	if strings.Contains(local, " -ot ") || strings.Contains(local, " -hf ") {
		t.Errorf("unexpected args: %s", local)
	}
	hf := join(probeTarget{Model: "org/m:q4", NGL: "20", OT: "blk.*=CPU"}.args("f16", 4096, 4096, 256, 1))
	for _, want := range []string{" -hf org/m:q4 ", " -ngl 20 ", " -ot blk.*=CPU ", " -ctk f16 "} {
		if !strings.Contains(hf, want) {
			t.Errorf("hf args lack %q: %s", want, hf)
		}
	}
}

// inkling512 is Inkling-2-Mini's measured ubatch 512 at two contexts:
// compute 640.22 MiB at ctx 4096 and 1985.24 at 16384 (device + host),
// kv 103.5 and 211.5.
func inkling512() (lo, hi loadProbe) {
	lo = loadProbe{KV: "q4_0", Ctx: 4096, UB: 512, Loaded: true, Sizes: bufferSizes{ModelMiB: 16801.63, KVMiB: 103.5, ComputeMiB: 614.69 + 25.53}}
	hi = loadProbe{KV: "q4_0", Ctx: 16384, UB: 512, Loaded: true, Sizes: bufferSizes{ModelMiB: 16801.63, KVMiB: 211.5, ComputeMiB: 1923.71 + 61.53}}
	return
}

func TestFitUBPredictsMeasuredLargerContexts(t *testing.T) {
	lo, hi := inkling512()
	f := fitUB(lo, hi)
	if f.UB != 512 || f.CS < 0.105 || f.CS > 0.115 || f.CA < 150 || f.CA > 250 {
		t.Errorf("fit = %+v", f)
	}
	b := buildBufferModel("q4_0", []loadProbe{lo, hi})
	if b == nil || b.Weights != 16801.63 || len(b.Fits) != 1 {
		t.Fatalf("model = %+v", b)
	}
	// what the box really reported at ctx 65536, ubatch 512: weights
	// 16801.63 + kv 576+67.5 + compute 6613.71+205.53
	measured := 16801.63 + 643.5 + 6613.71 + 205.53
	got, ok := b.UsageMiB("q4_0", 65536, 512)
	if !ok {
		t.Fatal("not modelled")
	}
	// extrapolating 4x beyond the second probe: close, and on the safe side
	if got < measured*0.99 || got > measured*1.12 {
		t.Errorf("predicted %.0f MiB at ctx 65536, measured %.0f", got, measured)
	}
	// the kv of another type scales with its bytes per element: q8_0 is 34/18 of q4_0
	q4, _ := b.UsageMiB("q4_0", 65536, 512)
	q8, _ := b.UsageMiB("q8_0", 65536, 512)
	if d := q8 - q4; d < 0 || d > (643.5*(34.0/18-1))*1.01 {
		t.Errorf("q8_0 costs %.0f MiB more than q4_0, want at most %.0f", d, 643.5*(34.0/18-1))
	}
}

func TestFitUBClampsNegativeGrowth(t *testing.T) {
	lo := loadProbe{Ctx: 1000, UB: 64, Loaded: true, Sizes: bufferSizes{ModelMiB: 1, KVMiB: 50, ComputeMiB: 100}}
	hi := loadProbe{Ctx: 2000, UB: 64, Loaded: true, Sizes: bufferSizes{ModelMiB: 1, KVMiB: 40, ComputeMiB: 90}}
	f := fitUB(lo, hi)
	if f.KVS != 0 || f.CS != 0 || f.KVA != 50 || f.CA != 100 {
		t.Errorf("shrinking buffers must not become negative slopes: %+v", f)
	}
}

func synthModel() *bufferModel {
	return &bufferModel{KV: "q4_0", Weights: 16000, Fits: map[int]ubFit{
		256:  {UB: 256, KVA: 50, KVS: 0.01, CA: 200, CS: 0.05},
		512:  {UB: 512, KVA: 50, KVS: 0.01, CA: 200, CS: 0.10},
		1024: {UB: 1024, KVA: 50, KVS: 0.01, CA: 200, CS: 0.25},
	}}
}

func TestBufferModelMaxCtx(t *testing.T) {
	b := synthModel()
	// fixed = 16000 + 50 + 200; per token = 0.11 -> (20000-16250)/0.11
	n := b.MaxCtx("q4_0", 512, 1, 20000)
	if n < 34000 || n > 34100 {
		t.Fatalf("maxCtx = %d", n)
	}
	if u, _ := b.UsageMiB("q4_0", n, 512); u > 20000 {
		t.Errorf("maxCtx %d needs %.1f > the budget", n, u)
	}
	if u, _ := b.UsageMiB("q4_0", n+10, 512); u <= 20000 {
		t.Errorf("maxCtx+10 still fits (%.1f)", u)
	}
	if two := b.MaxCtx("q4_0", 512, 2, 20000); two < n/2-1 || two > n/2+1 {
		t.Errorf("two slots hold half the ctx: %d vs %d", two, n)
	}
	if b.MaxCtx("q4_0", 512, 1, 16000) != 0 {
		t.Error("a budget below the fixed part fits nothing")
	}
	if b.MaxCtx("q4_0", 2048, 1, 20000) != -1 || b.MaxCtx("nope", 512, 1, 20000) != -1 {
		t.Error("an unmodelled ubatch or kv type is -1")
	}
	flat := &bufferModel{KV: "q4_0", Weights: 1000, Fits: map[int]ubFit{512: {UB: 512, CA: 100}}}
	if flat.MaxCtx("q4_0", 512, 1, 5000) != math.MaxInt32 {
		t.Error("memory that does not grow with ctx has no ctx limit")
	}
	if got := b.UBs(); len(got) != 3 || got[0] != 1024 || got[2] != 256 {
		t.Errorf("UBs = %v, want descending", got)
	}
}

func TestChooseBatching(t *testing.T) {
	b := synthModel() // budget 20000: ubatch 256 holds 62.5k, 512 holds 34.0k, 1024 holds 14.4k
	cases := []struct {
		name            string
		target, minCtx  int
		wantUB, wantCtx int
		wantFits        bool
	}{
		{"everything holds a small ctx: the biggest ubatch", 8192, 32768, 1024, 8192, true},
		{"only a small ubatch holds it", 60000, 32768, 256, 60000, true},
		{"nothing holds the target: keep the default ubatch, cut ctx", 65536, 32768, 512, 33792, true},
		{"the default is too short for minCtx: the largest ubatch that holds it", 65536, 40000, 256, 62464, true},
		{"nothing holds even minCtx", 200000, 100000, 256, 62464, false},
		{"a target below minCtx is still reachable", 4096, 32768, 1024, 4096, true},
	}
	for _, c := range cases {
		got := chooseBatching(b, "q4_0", 20000, c.target, c.minCtx, 512)
		if got.UB != c.wantUB || got.Ctx != c.wantCtx || got.Fits != c.wantFits {
			t.Errorf("%s: got ub %d ctx %d fits %v, want ub %d ctx %d fits %v (%s)",
				c.name, got.UB, got.Ctx, got.Fits, c.wantUB, c.wantCtx, c.wantFits, got.Reason)
		}
		if got.Reason == "" || len(got.Frontier) != 3 || got.Frontier[0].UB != 1024 {
			t.Errorf("%s: reason/frontier: %+v", c.name, got)
		}
	}
}

func TestBuildBufferModelDropsIncompleteUBs(t *testing.T) {
	ok := func(ub, ctx int) loadProbe {
		return loadProbe{UB: ub, Ctx: ctx, Loaded: true, Sizes: bufferSizes{ModelMiB: 100, KVMiB: 1, ComputeMiB: 10}}
	}
	failed := loadProbe{UB: 512, Ctx: 16384, Loaded: false}
	b := buildBufferModel("q4_0", []loadProbe{ok(256, 4096), ok(256, 16384), ok(512, 4096), failed})
	if b == nil || len(b.Fits) != 1 || b.Fits[256].UB != 256 {
		t.Errorf("only the complete pair may be modelled: %+v", b)
	}
	if buildBufferModel("q4_0", []loadProbe{ok(512, 4096)}) != nil {
		t.Error("a single probe cannot give a slope")
	}
	if buildBufferModel("q4_0", []loadProbe{ok(512, 4096), ok(512, 4096)}) != nil {
		t.Error("two probes at the same ctx cannot give a slope")
	}
}

func TestMemModelUsesTheBufferModel(t *testing.T) {
	mm := linearModel(t) // from plan_test: q4_0 probed, envelope 17440
	before := mm.usageMiB("q4_0", 32768, 1)
	mm.buf = synthModel()
	mm.ub = 512
	got := mm.usageMiB("q4_0", 32768, 1)
	want, _ := synthModel().UsageMiB("q4_0", 32768, 512)
	if math.Abs(float64(got)-want) > 1 || got == before {
		t.Errorf("usage with the buffer model = %d, want ~%.0f (was %d)", got, want, before)
	}
	// parallel slots multiply the context both the kv cache and the compute buffer are sized for
	if two := mm.usageMiB("q4_0", 32768, 2); two <= got {
		t.Errorf("two slots must cost more: %d vs %d", two, got)
	}
	// maxCtx comes from the buffer model too, at the chosen ubatch
	mm.envMiB, mm.margin = 20000, 0
	if n := mm.maxCtx("q4_0", 1); n != synthModel().MaxCtx("q4_0", 512, 1, 20000) {
		t.Errorf("maxCtx = %d", n)
	}
	mm.ub = 1024
	if mm.maxCtx("q4_0", 1) >= synthModel().MaxCtx("q4_0", 512, 1, 20000) {
		t.Error("a bigger ubatch must hold less ctx")
	}
}

func TestRunLoadProbeReadsTheBuffersAndStopsTheServer(t *testing.T) {
	bin, log := fakeBin(t)
	t.Setenv("FAKE_BUFFERS", "1")
	tgt := probeTarget{LlamaBin: bin, Model: "/m.gguf", Local: true, Timeout: 30 * time.Second}

	p := runLoadProbe(tgt, "q4_0", 4096, 4096, 512)
	if !p.Loaded || p.Err != nil {
		t.Fatalf("probe = %+v", p)
	}
	wantCompute := 200 + 0.0976*4096 // the fake's formula at ubatch 512
	if p.Sizes.ModelMiB != 16000 || math.Abs(p.Sizes.ComputeMiB-wantCompute) > 0.01 || p.Sizes.KVMiB < 86 || p.Sizes.KVMiB > 88 {
		t.Errorf("sizes = %+v", p.Sizes)
	}
	// the server is not left running: it is stopped as soon as it is read
	var pid int
	for _, l := range fakeLogLines(t, log, "pid ") {
		pid, _ = strconv.Atoi(strings.TrimPrefix(l, "pid "))
	}
	gone := false
	for i := 0; i < 100 && !gone; i++ {
		gone = pid != 0 && syscall.Kill(pid, 0) == syscall.ESRCH
		if !gone {
			time.Sleep(50 * time.Millisecond)
		}
	}
	if !gone {
		t.Errorf("probe server %d still running", pid)
	}
}

func TestRunLoadProbeReportsFailures(t *testing.T) {
	bin, _ := fakeBin(t)
	tgt := probeTarget{LlamaBin: bin, Model: "/m.gguf", Local: true, Timeout: 30 * time.Second}

	// llama refuses the allocation: the probe says how much it wanted
	t.Setenv("FAKE_BUFFERS", "1")
	t.Setenv("FAKE_MEM_LIMIT", "17000")
	p := runLoadProbe(tgt, "q4_0", 16384, 4096, 1024)
	if p.Loaded || p.FailedMiB < 3000 || p.Err == nil || !strings.Contains(p.Err.Error(), "failed to allocate") {
		t.Errorf("an allocation failure: %+v", p)
	}
	if p.Sizes.ModelMiB != 16000 {
		t.Errorf("the weights were reported before the failure: %+v", p.Sizes)
	}

	// the server dies for another reason
	t.Setenv("FAKE_MEM_LIMIT", "")
	t.Setenv("FAKE_SERVE_FAIL", "-ub 256")
	if p := runLoadProbe(tgt, "q4_0", 4096, 4096, 256); p.Loaded || p.Err == nil || !strings.Contains(p.Err.Error(), "exited") {
		t.Errorf("a server that dies: %+v", p)
	}

	// it comes up but its log has no buffer lines (another llama's format): refuse, do not model zeros
	t.Setenv("FAKE_SERVE_FAIL", "")
	t.Setenv("FAKE_BUFFERS", "")
	if p := runLoadProbe(tgt, "q4_0", 4096, 4096, 512); p.Loaded || p.Err == nil || !strings.Contains(p.Err.Error(), "no buffer sizes") {
		t.Errorf("a log without buffer sizes: %+v", p)
	}

	// and a server that never comes up is given up on
	t.Setenv("FAKE_BUFFERS", "1")
	t.Setenv("FAKE_SERVE_FAIL", "")
	slow := probeTarget{LlamaBin: "/bin/sleep", Model: "30", Local: true, Timeout: 300 * time.Millisecond}
	if p := runLoadProbe(slow, "q4_0", 4096, 4096, 512); p.Loaded || p.Err == nil {
		t.Errorf("a timeout: %+v", p)
	}
}

func TestProbeBuffersBuildsTheModelAndStopsAtTheFirstFailure(t *testing.T) {
	bin, _ := fakeBin(t)
	t.Setenv("FAKE_BUFFERS", "1")
	tgt := probeTarget{LlamaBin: bin, Model: "/m.gguf", Local: true, Timeout: 30 * time.Second}
	quiet := func(string, ...any) {}

	b, notes := probeBuffers(tgt, "q4_0", 65536, 4096, []int{1024, 256, 512}, quiet) // order must not matter
	if b == nil || len(b.Fits) != 3 || len(notes) != 0 {
		t.Fatalf("model = %+v notes = %v", b, notes)
	}
	if b.Weights != 16000 {
		t.Errorf("weights = %v", b.Weights)
	}
	// the fit recovers the fake's formulas: compute 200 + 0.0976*(ub/512)*ctx, kv 50 + 0.009*ctx
	if f := b.Fits[512]; math.Abs(f.CS-0.0976) > 0.0005 || math.Abs(f.CA-200) > 1 || math.Abs(f.KVS-0.009) > 0.0005 || math.Abs(f.KVA-50) > 1 {
		t.Errorf("ubatch 512 fit = %+v", f)
	}
	if f := b.Fits[1024]; math.Abs(f.CS-0.1952) > 0.001 {
		t.Errorf("ubatch 1024 fit = %+v", f)
	}

	// ubatch 1024 needs ~19.6 GB at ctx 16384: with 19 GB it fails there, and the climb ends
	t.Setenv("FAKE_MEM_LIMIT", "19000")
	b, notes = probeBuffers(tgt, "q4_0", 65536, 4096, []int{256, 512, 1024, 2048}, quiet)
	if b == nil || len(b.Fits) != 2 || b.Fits[256].UB == 0 || b.Fits[512].UB == 0 {
		t.Fatalf("only 256 and 512 should be modelled: %+v", b)
	}
	if len(notes) != 1 || !strings.Contains(notes[0], "ubatch 1024 at ctx 16384 did not load") || !strings.Contains(notes[0], "larger ubatch sizes were not tried") {
		t.Errorf("notes = %v", notes)
	}

	// not even the smallest ubatch loads: nothing to model
	t.Setenv("FAKE_MEM_LIMIT", "10000")
	b, notes = probeBuffers(tgt, "q4_0", 65536, 4096, []int{256, 512}, quiet)
	if b != nil || len(notes) != 1 {
		t.Errorf("nothing loads: %+v %v", b, notes)
	}

	// a ctx too small to read a slope from
	if b, notes := probeBuffers(tgt, "q4_0", 2048, 4096, []int{256}, quiet); b != nil || len(notes) != 1 {
		t.Errorf("tiny ctx: %+v %v", b, notes)
	}
}
