package main

import (
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
)

func linearModel(t *testing.T) *memModel {
	t.Helper()
	// weights+compute 4667 MiB, 4000 MiB of kv growth over 24576 tokens
	probes := []fitProbe{{
		KV: "q4_0", Requested: 32768, Fitted: 32768, Fits: true,
		SizeMiB: 10000, FreeMiB: 30000, LoCtx: 8192, LoSizeMiB: 6000,
	}}
	m := &ggufModel{BlockCount: 4, NEmbd: 64, NHeads: 8, NKVHeads: 2}
	res := &Resources{MemAvailMiB: 20000}
	return newMemModel(res, m, probes, 1024, 2560, 32768)
}

func TestMemModelLinear(t *testing.T) {
	mm := linearModel(t)
	if !mm.usable("q4_0") || mm.usable("f16") || mm.bounded["q4_0"] {
		t.Fatalf("usable/bounded: %+v", mm)
	}
	if mm.envMiB != 17440 { // 20000 - 2560 os reserve
		t.Errorf("envelope = %d", mm.envMiB)
	}
	// the measured slope reproduces the anchors
	if got := mm.usageMiB("q4_0", 32768, 1); got < 9990 || got > 10010 {
		t.Errorf("usage at the anchor = %d, want ~10000", got)
	}
	if got := mm.usageMiB("q4_0", 8192, 1); got < 5990 || got > 6010 {
		t.Errorf("usage at the low anchor = %d, want ~6000", got)
	}
	if ok, head := mm.fits("q4_0", 32768, 1); !ok || head < 6000 || head > 6500 {
		t.Errorf("fits at anchor: %v, headroom %d", ok, head)
	}

	// maxCtx is the exact edge of fits()
	max := mm.maxCtx("q4_0", 1)
	if max < 60000 || max > 90000 {
		t.Fatalf("maxCtx = %d", max)
	}
	if ok, _ := mm.fits("q4_0", max, 1); !ok {
		t.Errorf("maxCtx %d should fit", max)
	}
	if ok, _ := mm.fits("q4_0", max+10, 1); ok {
		t.Errorf("maxCtx+10 should not fit")
	}
	// two slots hold half the context
	if m2 := mm.maxCtx("q4_0", 2); m2 < max/2-1 || m2 > max/2+1 {
		t.Errorf("maxCtx for 2 slots = %d, want ~%d", m2, max/2)
	}
	if mm.maxCtx("f16", 1) != 0 {
		t.Error("an unprobed kv type fits nothing")
	}
}

func TestMemModelBoundedKV(t *testing.T) {
	// flat-kv architecture: 10 MiB of growth between the anchors on a 9 GB footprint
	probes := []fitProbe{{
		KV: "q4_0", Fitted: 32768, Fits: true,
		SizeMiB: 9000, FreeMiB: 30000, LoCtx: 8192, LoSizeMiB: 8990,
	}}
	res := &Resources{MemAvailMiB: 20000}
	mm := newMemModel(res, &ggufModel{}, probes, 1024, 2560, 32768)
	if !mm.bounded["q4_0"] || mm.kvMiB["q4_0"] != 0 || mm.wPlusC["q4_0"] != 9000 {
		t.Fatalf("should be bounded at the measured footprint: %+v", mm)
	}
	// ctx does not matter; every slot costs the anchor footprint
	if mm.usageMiB("q4_0", 1_000_000, 1) != 9000 || mm.usageMiB("q4_0", 1, 2) != 18000 {
		t.Errorf("usage: %d %d", mm.usageMiB("q4_0", 1_000_000, 1), mm.usageMiB("q4_0", 1, 2))
	}
	// it can never be projected beyond the anchor
	if mm.maxCtx("q4_0", 1) != 32768 {
		t.Errorf("maxCtx(1 slot) = %d", mm.maxCtx("q4_0", 1))
	}
	if mm.maxCtx("q4_0", 2) != 0 { // 2 x 9000 > 17440 - 1024
		t.Errorf("maxCtx(2 slots) = %d", mm.maxCtx("q4_0", 2))
	}
}

func TestMemModelFallsBackToGeometryWithoutSecondAnchor(t *testing.T) {
	m := &ggufModel{BlockCount: 4, NEmbd: 64, NHeads: 8, NKVHeads: 2}
	probes := []fitProbe{{KV: "f16", Fitted: 32768, Fits: true, SizeMiB: 100, FreeMiB: 30000}}
	mm := newMemModel(&Resources{MemAvailMiB: 20000}, m, probes, 1024, 2560, 32768)
	// 256 bytes/token at f16 = 256/1Mi MiB per token
	want := 256.0 / (1024 * 1024)
	if got := mm.kvMiB["f16"]; got < want*0.999 || got > want*1.001 {
		t.Errorf("kvMiB = %v, want %v", got, want)
	}
}

func TestMemModelEnvelopeIsTheSmallerOfDeviceAndContainer(t *testing.T) {
	probes := []fitProbe{{KV: "q4_0", Fitted: 32768, Fits: true, SizeMiB: 5000, FreeMiB: 9000, LoCtx: 8192, LoSizeMiB: 4000}}
	mm := newMemModel(&Resources{MemAvailMiB: 20000}, &ggufModel{}, probes, 1024, 2560, 32768)
	if mm.envMiB != 9000 {
		t.Errorf("device reports less than the container allows: envelope = %d", mm.envMiB)
	}
	// failed probes contribute nothing
	probes = []fitProbe{{KV: "q4_0", Err: errTest}, {KV: "f16", SizeMiB: 0}}
	mm = newMemModel(&Resources{MemAvailMiB: 20000}, &ggufModel{}, probes, 1024, 2560, 32768)
	if mm.usable("q4_0") || mm.usable("f16") || mm.envMiB != 17440 {
		t.Errorf("failed probes: %+v", mm)
	}
}

var errTest = &testError{}

type testError struct{}

func (*testError) Error() string { return "test error" }

func TestCacheRamMiB(t *testing.T) {
	mm := linearModel(t)
	got := mm.cacheRamMiB("q4_0", 32768, 1)
	if got <= 0 || got%256 != 0 || got > 16384 {
		t.Errorf("cacheRam = %d: want a positive multiple of 256, capped", got)
	}
	if mm.cacheRamMiB("q4_0", 1_000_000, 1) != 0 {
		t.Error("no cache ram when the config does not fit")
	}
	huge := newMemModel(&Resources{MemAvailMiB: 500000}, &ggufModel{}, []fitProbe{
		{KV: "q4_0", Fitted: 32768, Fits: true, SizeMiB: 5000, FreeMiB: 500000, LoCtx: 8192, LoSizeMiB: 4000}}, 1024, 2560, 32768)
	if got := huge.cacheRamMiB("q4_0", 32768, 1); got != 16384 {
		t.Errorf("cache ram cap = %d", got)
	}
}

func TestFitLineRegexp(t *testing.T) {
	for line, want := range map[string][2]string{
		"llama_params_fit: projected to use 12345 MiB of device memory vs. 67890 MiB of free memory": {"12345", "67890"},
		"projected to use 4096 MiB of host memory vs. 8000 MiB of total host memory":                 {"4096", "8000"},
		"projected to use 1 MiB of device memory vs. 2 MiB of free device memory":                    {"1", "2"},
	} {
		m := fitLineRe.FindStringSubmatch(line)
		if m == nil || m[1] != want[0] || m[2] != want[1] {
			t.Errorf("%q -> %v", line, m)
		}
	}
	if fitLineRe.MatchString("projected to use lots of memory") {
		t.Error("must not match prose")
	}
}

func TestKVTypesFromBinaryAndFitParams(t *testing.T) {
	bin, log := fakeBin(t)
	types, err := kvTypesFromBinary(bin)
	if err != nil || !reflect.DeepEqual(types, []string{"f16", "q8_0", "q4_0", "iq4_nl"}) {
		t.Fatalf("kv types = %v, %v", types, err)
	}
	fp := runFitParams(bin, "/m.gguf", true, "q4_0", 32768, 1024)
	if fp.Err != nil || fp.Fitted != 32768 || !fp.Fits || fp.NGl != "99" || fp.SizeMiB != 2000+327 || fp.FreeMiB != 100000 {
		t.Errorf("probe = %+v", fp)
	}
	if lines := fakeLogLines(t, log, "fit-params"); len(lines) != 1 ||
		!strings.Contains(lines[0], "-m /m.gguf") || !strings.Contains(lines[0], "-ctk q4_0 -ctv q4_0") ||
		!strings.Contains(lines[0], "--fit-target 1024") || !strings.Contains(lines[0], "-lv 4") {
		t.Errorf("fit-params invocation: %v", lines)
	}
	if hf := runFitParams(bin, "org/m:q4", false, "f16", 1000, 0); !strings.Contains(strings.Join(fakeLogLines(t, log, "fit-params"), "\n"), "-hf org/m:q4") || hf.Err != nil {
		t.Errorf("hf probe: %+v", hf)
	}

	t.Setenv("FAKE_FIT_FAIL", "1")
	if fp := runFitParams(bin, "/m.gguf", true, "q4_0", 32768, 1024); fp.Err == nil {
		t.Error("a failing fit-params must be an error")
	}
}

func TestLadderAndHelpers(t *testing.T) {
	if got := ladder(65536, 4096); !reflect.DeepEqual(got, []int{4096, 8192, 16384, 32768, 65536}) {
		t.Errorf("ladder = %v", got)
	}
	if got := ladder(1000, 4096); got != nil {
		t.Errorf("ladder below the first step = %v", got)
	}
	if joinInts([]int{1, 2, 3}) != "1, 2, 3" || minInt(2, 3) != 2 || minInt(5, 1) != 1 {
		t.Error("helpers")
	}
}

// planOutput runs `plan` against the fake llama and returns stdout / the error.
func planOutput(t *testing.T, args ...string) (string, error) {
	t.Helper()
	bin, _ := fakeBin(t)
	model := newTestModel(t)
	var err error
	out := captureStdout(t, func() {
		err = cmdPlan(append([]string{"-hf", model, "-llama-bin", bin, "-os-reserve", "0", "-margin", "0"}, args...))
	})
	return out, err
}

func TestCmdPlanEndToEnd(t *testing.T) {
	out, err := planOutput(t)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"# generated by llama-tune plan",
		"model = ", // a local path, not hf =
		"cache-type-k = q4_0",
		"cache-type-v = q4_0",
		"[baseline]",
		"[baseline-nospec]",
		"[kv-q8_0]",
		"[ubatch-512]",
		"tier2 = no",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("plan output lacks %q", want)
		}
	}
	// iq4_nl shares q4_0's block layout, so it is the same class and is not
	// offered as a separate variant
	if strings.Contains(out, "[kv-iq4_nl]") {
		t.Error("iq4_nl is the same size as q4_0 and must not be its own variant")
	}
	// the generated config must itself be valid
	if _, err := parseConfigString(out); err != nil {
		t.Errorf("plan emitted an unparseable config: %v\n%s", err, out)
	}
	for _, bad := range []string{"cache-type-k = \n", "%!"} {
		if strings.Contains(out, bad) {
			t.Errorf("plan output contains %q", bad)
		}
	}
}

func TestCmdPlanFailsClearlyWhenNothingCanBeProbed(t *testing.T) {
	t.Setenv("FAKE_FIT_FAIL", "1")
	out, err := planOutput(t)
	if err == nil || !strings.Contains(err.Error(), "no kv cache type could be fit-probed") {
		t.Fatalf("err = %v", err)
	}
	if out != "" {
		t.Errorf("a failed plan must not emit a config:\n%s", out)
	}
}

// planOutputFor is planOutput for a model the caller wrote.
func planOutputFor(t *testing.T, model string, args ...string) string {
	t.Helper()
	bin, _ := fakeBin(t)
	var err error
	out := captureStdout(t, func() {
		err = cmdPlan(append([]string{"-hf", model, "-llama-bin", bin, "-os-reserve", "0", "-margin", "0"}, args...))
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// Without MTP the baseline already runs ngram-mod with the planned values, so
// a [spec-ngram] section would measure the same flags twice: on Inkling the
// pair scored 18% apart (15.29 vs 12.91 t/s) from where in the sweep each
// ran, and screening promoted on that.  With MTP the baseline is the draft
// model and ngram is a real alternative.
func TestPlanDoesNotEmitACandidateIdenticalToTheBaseline(t *testing.T) {
	cfg, err := parseConfigString(planOutputFor(t, newTestModel(t)))
	if err != nil {
		t.Fatal(err)
	}
	if c := candidateNamed(cfg, "spec-ngram"); c != nil {
		t.Errorf("a model without MTP got a spec-ngram candidate: it duplicates the baseline")
	}
	assertNoDuplicateCandidates(t, cfg)

	mtp := writeFile(t, filepath.Join(t.TempDir(), "mtp.gguf"), ggufBytes(
		append(testModelKVs(), kvU32("llama.nextn_predict_layers", 1)),
		append(testModelTensors(), "blk.3.nextn.eh_proj.weight")))
	cfg, err = parseConfigString(planOutputFor(t, mtp))
	if err != nil {
		t.Fatal(err)
	}
	c := candidateNamed(cfg, "spec-ngram")
	if c == nil {
		t.Fatal("an MTP model lost its spec-ngram candidate")
	}
	if f := cfg.resolved(c, 0); f["spec-type"] != "ngram-mod" {
		t.Errorf("spec-ngram resolves to %v", f)
	}
	assertNoDuplicateCandidates(t, cfg)
}

func candidateNamed(cfg *Config, name string) *Candidate {
	for i := range cfg.Candidates {
		if cfg.Candidates[i].Name == name {
			return &cfg.Candidates[i]
		}
	}
	return nil
}

// assertNoDuplicateCandidates fails when two candidates resolve to the same
// flags (resolveAutoSpec applied, as a run would).
func assertNoDuplicateCandidates(t *testing.T, cfg *Config) {
	t.Helper()
	seen := map[string]string{}
	for i := range cfg.Candidates {
		c := &cfg.Candidates[i]
		f := cfg.resolved(c, 0)
		if f == nil {
			continue
		}
		resolveAutoSpec(f, false)
		keys := make([]string, 0, len(f))
		for k := range f {
			keys = append(keys, k+"="+f[k])
		}
		sort.Strings(keys)
		sig := strings.Join(keys, " ")
		if prev, dup := seen[sig]; dup {
			t.Errorf("candidates %s and %s resolve to the same flags: %s", prev, c.Name, sig)
		}
		seen[sig] = c.Name
	}
}

func TestTier1DepthsAreShallowWhateverTheContext(t *testing.T) {
	for ctx, want := range map[int][]int{
		1048576: {4096, 8192, 16384},
		16384:   {4096, 8192, 16384},
		8192:    {4096, 8192},
		4096:    {4096},
		3000:    {1024, 2048}, // too small for 4k: from 1k
		512:     {512},        // smaller than any rung: the context itself
	} {
		if got := tier1Depths(ctx); !reflect.DeepEqual(got, want) {
			t.Errorf("tier1Depths(%d) = %v, want %v", ctx, got, want)
		}
	}
}

// Tier 1 is llama-bench: it is where prompt-processing knobs and the reference
// are measured without a server, not where the tg-vs-depth curve is.  A cache
// type only changes the curve, which tier 2 measures on the real server, so
// those candidates skip tier 1; a ladder to 64k would prefill every depth
// again for numbers tier 2 already has (tg agreed within 1-2% on Qwen).
func TestPlanKeepsTier1ShallowAndOnlyForWhatNeedsIt(t *testing.T) {
	t.Setenv("FAKE_BUFFERS", "1")
	out, err := planOutput(t, "-mem", "20000")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := parseConfigString(out)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{4096, 8192}; !reflect.DeepEqual(cfg.T1.Depths, want) {
		t.Errorf("tier-1 depths = %v, want %v (the test model's context is 8192)", cfg.T1.Depths, want)
	}
	seen := map[string]bool{}
	for _, c := range cfg.Candidates {
		switch {
		case strings.HasPrefix(c.Name, "kv-"):
			seen["kv"] = true
			if !c.NoTier1 {
				t.Errorf("%s changes only the cache type, which tier 2 measures: it should skip tier 1", c.Name)
			}
		case c.Name == "baseline-nospec" || strings.HasPrefix(c.Name, "ubatch-") || strings.HasPrefix(c.Name, "threads-"):
			seen["t1"] = true
			if c.NoTier1 {
				t.Errorf("%s is what tier 1 is for", c.Name)
			}
		}
	}
	if !seen["kv"] || !seen["t1"] {
		t.Errorf("the plan has no kv candidate or no tier-1 candidate to check (seen %v):\n%s", seen, out)
	}
}
