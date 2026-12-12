package main

import (
	"bytes"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

// Qwen3.8-27B baseline-nospec, tier 2, measured on the HX 370 box
var (
	qwenDepths = []int{4096, 8192, 16384, 32768, 65536, 131072, 262144}
	qwenTG     = []float64{4.335, 4.289, 4.213, 4.046, 3.738, 3.289, 2.576}
)

func relErr(got, want float64) float64 { return math.Abs(got-want) / want }

func TestFitDepthRecoversALine(t *testing.T) {
	// 1/rate = 0.2 + 1e-6 * depth
	var depths []int
	var rates []float64
	for _, d := range []int{1000, 5000, 20000, 80000} {
		depths = append(depths, d)
		rates = append(rates, 1/(0.2+1e-6*float64(d)))
	}
	f, ok := fitDepth(depths, rates)
	if !ok || math.Abs(f.A-0.2) > 1e-9 || math.Abs(f.B-1e-6) > 1e-12 {
		t.Fatalf("fit = %+v, %v", f, ok)
	}
	if got, want := f.Rate(200000), 1/(0.2+0.2); math.Abs(got-want) > 1e-9 {
		t.Errorf("Rate(200000) = %v, want %v", got, want)
	}
}

func TestFitDepthOnRealQwenNumbers(t *testing.T) {
	// all seven depths: the line is within 1.5% at every one of them
	f, ok := fitDepth(qwenDepths, qwenTG)
	if !ok {
		t.Fatal("no fit")
	}
	for i, d := range qwenDepths {
		if e := relErr(f.Rate(d), qwenTG[i]); e > 0.015 {
			t.Errorf("depth %d: fitted %.3f vs measured %.3f (%.1f%% off)", d, f.Rate(d), qwenTG[i], 100*e)
		}
	}
	// the screening use: only the four depths up to 32k, predicting the deep ones
	// (measured: +0.7% at 65k, +0.3% at 131k, +2.6% at 262k)
	f4, _ := fitDepth(qwenDepths[:4], qwenTG[:4])
	for _, c := range []struct {
		depth int
		tol   float64
	}{{65536, 0.03}, {131072, 0.05}, {262144, 0.08}} {
		var want float64
		for i, d := range qwenDepths {
			if d == c.depth {
				want = qwenTG[i]
			}
		}
		if e := relErr(f4.Rate(c.depth), want); e > c.tol {
			t.Errorf("extrapolating from <=32k to %d: predicted %.3f, measured %.3f (%.1f%% off, tolerance %.0f%%)",
				c.depth, f4.Rate(c.depth), want, 100*e, 100*c.tol)
		}
	}
}

func TestFitDepthEdgeCases(t *testing.T) {
	if _, ok := fitDepth([]int{4096}, []float64{5}); ok {
		t.Error("one point has no slope")
	}
	if _, ok := fitDepth([]int{4096, 4096}, []float64{5, 6}); ok {
		t.Error("two points at the same depth have no slope")
	}
	if _, ok := fitDepth([]int{1, 2, 3}, []float64{0, 0, 0}); ok {
		t.Error("failed measurements (rate 0) carry no information")
	}
	// a failed (zero) row is ignored, the rest still fit
	if f, ok := fitDepth([]int{1000, 2000, 3000}, []float64{5, 0, 4}); !ok || f.Rate(1000) < 4.9 {
		t.Errorf("zero rows are skipped: %+v %v", f, ok)
	}
	// noise that makes the rate rise with depth is never extrapolated as a speedup
	f, ok := fitDepth([]int{1000, 100000}, []float64{4, 5})
	if !ok || f.B != 0 {
		t.Fatalf("slope must clamp at zero: %+v", f)
	}
	if f.Rate(1_000_000) > 4.6 || f.Rate(1_000_000) < 4.4 {
		t.Errorf("a clamped fit is flat at the mean time per token: %.3f", f.Rate(1_000_000))
	}
}

func TestDepthsUpTo(t *testing.T) {
	if got := depthsUpTo([]int{1, 5, 10, 20}, 10); !reflect.DeepEqual(got, []int{1, 5, 10}) {
		t.Errorf("got %v", got)
	}
	if got := depthsUpTo([]int{1, 5}, 0); !reflect.DeepEqual(got, []int{1, 5}) {
		t.Errorf("0 means no limit: %v", got)
	}
	if got := depthsUpTo([]int{50}, 10); got != nil {
		t.Errorf("got %v", got)
	}
}

func rowsAt(tg ...float64) func(depths ...int) []DepthResult {
	return func(depths ...int) []DepthResult {
		var out []DepthResult
		for i, d := range depths {
			out = append(out, DepthResult{Depth: d, PP: 100, TG: tg[i]})
		}
		return out
	}
}

func screenConfig(t *testing.T) *Config {
	t.Helper()
	cfg, err := parseConfigString(`
model = /m.gguf
[tier2]
depths = 4096, 32768, 262144
[base]
threads = 1
[steep]
threads = 2
[flat]
threads = 3
[dead]
threads = 4
[shallowonly]
threads = 5
depths = 4096, 32768
`)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

func candPtrs(cfg *Config) []*Candidate {
	var out []*Candidate
	for i := range cfg.Candidates {
		out = append(out, &cfg.Candidates[i])
	}
	return out
}

func TestPromoteSetRanksByPredictedDeepRateNotShallowRate(t *testing.T) {
	cfg := screenConfig(t)
	// "steep" leads at 4k but falls off with depth; "flat" starts lower and
	// holds up. 1/rate is linear in depth, so the fit sees it coming.
	m := &RunManifest{Candidates: []CandidateResult{
		{Name: "base", T2: rowsAt(9.5, 9.0)(4096, 32768)},
		{Name: "steep", T2: rowsAt(10, 7)(4096, 32768)},
		{Name: "flat", T2: rowsAt(9, 8.8)(4096, 32768)},
		{Name: "dead", T2Skip: "server failed to load"},
		{Name: "shallowonly", T2: rowsAt(50, 49)(4096, 32768)},
	}}
	s := promoteSet(m, cfg, candPtrs(cfg), 32768, 1, 0.10)
	if s.Target != 262144 {
		t.Errorf("target = %d, want the deepest configured depth", s.Target)
	}
	// maxN = 1 takes the best predicted (flat) - and the config's first candidate, the reference
	if !reflect.DeepEqual(s.Promoted, []string{"base", "flat"}) {
		t.Errorf("promoted = %v, want [base flat]", s.Promoted)
	}
	if s.Predicted["flat"] <= s.Predicted["base"] || s.Predicted["base"] <= s.Predicted["steep"] {
		t.Errorf("predictions should order flat > base > steep: %v", s.Predicted)
	}
	// steep is ahead at the screen depth and still stays shallow
	if note := s.Notes["steep"]; !strings.Contains(note, "not measured beyond depth 32768") || !strings.Contains(note, "at depth 262144 (fitted)") {
		t.Errorf("steep's note = %q", note)
	}
	if _, has := s.Notes["base"]; has {
		t.Error("a promoted candidate has no screening note")
	}
	// never promoted: failed load, and a candidate that only wants shallow depths
	for _, n := range []string{"dead", "shallowonly"} {
		if _, ok := s.Predicted[n]; ok {
			t.Errorf("%s should not be ranked", n)
		}
	}
}

func TestPromoteSetMarginAndCap(t *testing.T) {
	cfg := screenConfig(t)
	m := &RunManifest{Candidates: []CandidateResult{
		{Name: "base", T2: rowsAt(5, 5)(4096, 32768)},
		{Name: "steep", T2: rowsAt(9.0, 9.0)(4096, 32768)},
		{Name: "flat", T2: rowsAt(9.5, 9.5)(4096, 32768)}, // best
		{Name: "dead", T2: rowsAt(8.7, 8.7)(4096, 32768)}, // within 10% of the best? 8.7 >= 8.55 yes
	}}
	// three are within 10% of the best, base is not; a cap of 2 keeps the best two (+ the reference)
	s := promoteSet(m, cfg, candPtrs(cfg), 32768, 2, 0.10)
	if !reflect.DeepEqual(s.Promoted, []string{"base", "steep", "flat"}) {
		t.Errorf("cap 2 + reference: %v", s.Promoted)
	}
	// a generous cap lets everyone within the margin through
	s = promoteSet(m, cfg, candPtrs(cfg), 32768, 10, 0.10)
	if !reflect.DeepEqual(s.Promoted, []string{"base", "steep", "flat", "dead"}) {
		t.Errorf("generous cap: %v", s.Promoted)
	}
	// a tight margin leaves only the best (and the reference)
	s = promoteSet(m, cfg, candPtrs(cfg), 32768, 10, 0.01)
	if !reflect.DeepEqual(s.Promoted, []string{"base", "flat"}) {
		t.Errorf("tight margin: %v", s.Promoted)
	}
}

func TestPromoteSetKeepsAlreadyDeepCandidatesAndUsesMeasuredValues(t *testing.T) {
	cfg := screenConfig(t)
	deep := append(rowsAt(4, 4)(4096, 32768), rowsAt(3)(262144)...)
	m := &RunManifest{Candidates: []CandidateResult{
		{Name: "base", T2: rowsAt(9, 9)(4096, 32768)},
		{Name: "steep", T2: deep}, // promoted by an earlier run: has a deep row
		{Name: "flat", T2: rowsAt(8, 8)(4096, 32768)},
	}}
	s := promoteSet(m, cfg, candPtrs(cfg), 32768, 1, 0.01)
	if s.How["steep"] != "measured" || s.Predicted["steep"] != 3 {
		t.Errorf("a measured deep row is used as is: %v %v", s.How, s.Predicted)
	}
	// steep is far behind, yet resuming must not strand it half-measured
	found := false
	for _, n := range s.Promoted {
		found = found || n == "steep"
	}
	if !found {
		t.Errorf("an already-deep candidate must stay promoted: %v", s.Promoted)
	}
	// a single shallow row cannot be extrapolated: it counts as flat
	m2 := &RunManifest{Candidates: []CandidateResult{{Name: "base", T2: rowsAt(7)(4096)}}}
	if s2 := promoteSet(m2, cfg, candPtrs(cfg), 32768, 1, 0.1); s2.How["base"] != "flat" || s2.Predicted["base"] != 7 {
		t.Errorf("flat: %v %v", s2.How, s2.Predicted)
	}
	// nothing wants to go deep: nothing to decide
	cfgShallow, _ := parseConfigString("model = /m.gguf\n[tier2]\ndepths = 4096, 8192\n[a]\nthreads = 1\n")
	if s3 := promoteSet(&RunManifest{}, cfgShallow, candPtrs(cfgShallow), 32768, 3, 0.1); len(s3.Promoted) != 0 || len(s3.Predicted) != 0 {
		t.Errorf("no deep depths configured: %+v", s3)
	}
}

// ---- end to end against the fake llama -----------------------------------

func screenFixture(t *testing.T, tier2Depths string) *runFixture {
	t.Helper()
	f := newRunFixture(t)
	t.Setenv("FAKE_TG_BY_THREADS", "1") // tg = threads: base 8, mid 4, low 2 - flat in depth
	writeFile(t, f.cfgPath, []byte(fmt.Sprintf(`
model = %s
[tier1]
depths = 1000
pp = 64
gen = 8
repeats = 1
[tier2]
depths = %s
gen = 8
repeats = 1
warmup = true
[base]
threads = 8
[mid]
threads = 4
[low]
threads = 2
`, f.model, tier2Depths)))
	return f
}

func (f *runFixture) result(name string) *CandidateResult {
	f.t.Helper()
	m, err := loadRun(f.dir)
	if err != nil {
		f.t.Fatal(err)
	}
	cr := m.result(name)
	if cr == nil {
		f.t.Fatalf("no result for %s", name)
	}
	return cr
}

func depthsOf(cr *CandidateResult) []int {
	var out []int
	for _, r := range cr.T2 {
		out = append(out, r.Depth)
	}
	return out
}

func TestRunScreeningMeasuresFinalistsDeepAndOthersShallow(t *testing.T) {
	f := screenFixture(t, "1024, 2048, 4096")
	out, err := f.run("-screen", "2048", "-promote", "1")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	// pass 1: three servers (one per candidate, depths 1024+2048); pass 2: one more, for base only
	if f.count("serve") != 4 {
		t.Errorf("servers started = %d, want 3 (screen) + 1 (deepen the finalist)", f.count("serve"))
	}
	if f.count("bench") != 3 {
		t.Errorf("tier 1 ran %d times, want once per candidate (the deepening pass must not repeat it)", f.count("bench"))
	}
	if got := depthsOf(f.result("base")); !reflect.DeepEqual(got, []int{1024, 2048, 4096}) {
		t.Errorf("base (the best) depths = %v", got)
	}
	for _, n := range []string{"mid", "low"} {
		cr := f.result(n)
		if got := depthsOf(cr); !reflect.DeepEqual(got, []int{1024, 2048}) {
			t.Errorf("%s depths = %v, want the shallow ones only", n, got)
		}
		if !strings.Contains(cr.ScreenNote, "not measured beyond depth 2048") || !strings.Contains(cr.ScreenNote, "at depth 4096") {
			t.Errorf("%s note = %q", n, cr.ScreenNote)
		}
	}
	if f.result("base").ScreenNote != "" {
		t.Error("the finalist carries no screening note")
	}
	for _, want := range []string{"== screening at depth 2048: predicted tg at depth 4096", "goes deeper", "stays shallow"} {
		if !strings.Contains(out, want) {
			t.Errorf("run output lacks %q:\n%s", want, out)
		}
	}
	m, _ := loadRun(f.dir)
	if md := m.markdown(); !strings.Contains(md, "- mid: not measured beyond depth 2048") {
		t.Errorf("results.md should explain the empty deep cells:\n%s", md)
	}

	// resuming changes nothing: the same finalists, everything already measured
	if _, err := f.run("-screen", "2048", "-promote", "1"); err != nil {
		t.Fatal(err)
	}
	if f.count("serve") != 4 {
		t.Errorf("a resume started %d servers in total, want still 4", f.count("serve"))
	}
}

func TestRunWithoutScreeningIsUnchanged(t *testing.T) {
	f := screenFixture(t, "1024, 2048, 4096")
	if _, err := f.run(); err != nil {
		t.Fatal(err)
	}
	if f.count("serve") != 3 {
		t.Errorf("servers = %d", f.count("serve"))
	}
	for _, n := range []string{"base", "mid", "low"} {
		if got := depthsOf(f.result(n)); !reflect.DeepEqual(got, []int{1024, 2048, 4096}) {
			t.Errorf("%s depths = %v", n, got)
		}
	}
}

func TestRunScreeningThenAFlagChangeDropsTheNote(t *testing.T) {
	f := screenFixture(t, "1024, 2048, 4096")
	if _, err := f.run("-screen", "2048", "-promote", "1"); err != nil {
		t.Fatal(err)
	}
	if f.result("mid").ScreenNote == "" {
		t.Fatal("setup: mid should be screened out")
	}
	// the config changes mid's flags: its rows and its note describe the old flags
	writeFile(t, f.cfgPath, []byte(strings.Replace(mustRead(t, f.cfgPath), "threads = 4", "threads = 9", 1)))
	if _, err := f.run("-screen", "2048", "-promote", "1"); err != nil {
		t.Fatal(err)
	}
	cr := f.result("mid")
	// now mid (9) is the best: promoted, measured deep, and no stale note
	if cr.ScreenNote != "" || !reflect.DeepEqual(depthsOf(cr), []int{1024, 2048, 4096}) {
		t.Errorf("mid after its flags changed: note %q depths %v", cr.ScreenNote, depthsOf(cr))
	}
}

func TestRunRejectsBadScreeningFlags(t *testing.T) {
	f := screenFixture(t, "1024, 2048")
	for _, args := range [][]string{{"-screen", "-5"}, {"-screen", "1024", "-promote", "0"}, {"-screen", "1024", "-promote-margin", "1"}} {
		if _, err := f.run(args...); err == nil {
			t.Errorf("%v should be rejected", args)
		}
	}
	if f.count("serve") != 0 {
		t.Error("nothing may run with bad flags")
	}
}

func TestEmitHintsAtDeeperDataAfterScreening(t *testing.T) {
	f := screenFixture(t, "1024, 2048, 4096")
	if _, err := f.run("-screen", "2048", "-promote", "1"); err != nil {
		t.Fatal(err)
	}
	var out, errOut bytes.Buffer
	if err := runEmit([]string{"-run", f.dir}, &out, &errOut); err != nil {
		t.Fatal(err)
	}
	// the default ranks at the deepest depth everyone has (2048) and says there is more
	if !strings.Contains(errOut.String(), "ranked 3 candidate(s) by tg at depth 2048") ||
		!strings.Contains(errOut.String(), "rank those with -depth 4096") {
		t.Errorf("stderr:\n%s", errOut.String())
	}
	out.Reset()
	errOut.Reset()
	if err := runEmit([]string{"-run", f.dir, "-depth", "4096"}, &out, &errOut); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(errOut.String(), "ranked 1 candidate(s) by tg at depth 4096") || !strings.Contains(errOut.String(), "no row at that depth: low, mid") {
		t.Errorf("stderr:\n%s", errOut.String())
	}
	if strings.Contains(errOut.String(), "note: some candidates were measured") {
		t.Error("no hint is needed when ranking at the deepest depth")
	}
}

// ---- the real Inkling-2 validation run (HX 370, tier 2, screen depth 16384) ----

func inklingScreenSetup(t *testing.T) (*Config, []*Candidate, *RunManifest) {
	t.Helper()
	cfg, err := parseConfigString(`
model = /m.gguf
[tier2]
depths = 4096, 16384, 65536
[baseline]
threads = 12
[baseline-nospec]
threads = 11
[threads-24]
threads = 24
[spec-ngram]
threads = 10
`)
	if err != nil {
		t.Fatal(err)
	}
	m := &RunManifest{Candidates: []CandidateResult{
		{Name: "baseline", T2: rowsAt(15.287, 14.888)(4096, 16384)},
		{Name: "baseline-nospec", T2: rowsAt(11.767, 10.198)(4096, 16384)},
		{Name: "threads-24", T2: rowsAt(11.236, 10.206)(4096, 16384)},
		{Name: "spec-ngram", T2: rowsAt(12.907, 12.569)(4096, 16384)},
	}}
	return cfg, candPtrs(cfg), m
}

func TestScreeningCheckReportsAMissAndFlagsWhoMayLead(t *testing.T) {
	cfg, cands, m := inklingScreenSetup(t)
	r := promoteSet(m, cfg, cands, 16384, 1, 0.05)
	if !reflect.DeepEqual(r.Promoted, []string{"baseline"}) {
		t.Fatalf("promoted = %v", r.Promoted)
	}
	if p := r.Predicted["baseline"]; p < 13.4 || p > 13.6 {
		t.Fatalf("baseline predicted %.2f, the run printed 13.48", p)
	}
	// the leader is then measured at 65536: 9.343 t/s, 31% under its prediction
	m.result("baseline").T2 = append(m.result("baseline").T2, rowsAt(9.343)(65536)...)
	lines := checkScreening(m, r, 16384)
	if len(lines) != 1 || !strings.Contains(lines[0], "baseline") || !strings.Contains(lines[0], "measured 9.34") || !strings.Contains(lines[0], "(-31%)") {
		t.Errorf("check lines = %q", lines)
	}
	// spec-ngram was predicted at 11.38, above what the leader really did:
	// it may lead, and the note says so instead of quoting the leader's prediction
	ng := m.result("spec-ngram").ScreenNote
	if !strings.Contains(ng, "the best, baseline, measured 9.34") || !strings.Contains(ng, "predicted above that, so it may lead") {
		t.Errorf("spec-ngram note = %q", ng)
	}
	// the other two were predicted below the measured leader: no such flag
	for _, n := range []string{"baseline-nospec", "threads-24"} {
		note := m.result(n).ScreenNote
		if !strings.Contains(note, "measured 9.34") || strings.Contains(note, "may lead") {
			t.Errorf("%s note = %q", n, note)
		}
	}
	if note := m.result("baseline").ScreenNote; note != "" {
		t.Errorf("the leader has no screening note: %q", note)
	}
}

func TestScreeningCheckWithNothingMeasuredDeepChangesNothing(t *testing.T) {
	cfg, cands, m := inklingScreenSetup(t)
	r := promoteSet(m, cfg, cands, 16384, 1, 0.05)
	m.result("spec-ngram").ScreenNote = "set by promoteSet"
	if lines := checkScreening(m, r, 16384); len(lines) != 0 {
		t.Errorf("lines = %q", lines)
	}
	if m.result("spec-ngram").ScreenNote != "set by promoteSet" {
		t.Error("with no deep measurement the notes must be left as they are")
	}
}

func TestScreenWarningWhenTheFitHasTooFewPoints(t *testing.T) {
	cfg, cands, _ := inklingScreenSetup(t) // depths 4096, 16384, 65536
	w := screenWarning(cfg, cands, 16384)  // two points to fit
	if !strings.Contains(w, "-screen 16384 leaves 2 depth(s) of baseline") || !strings.Contains(w, "44%") {
		t.Errorf("warning = %q", w)
	}
	cfg4, _ := parseConfigString("model = /m.gguf\n[tier2]\ndepths = 4096, 8192, 16384, 65536\n[a]\nthreads = 1\n")
	if w := screenWarning(cfg4, candPtrs(cfg4), 16384); w != "" {
		t.Errorf("three points are enough: %q", w)
	}
	// nothing deeper than the screen depth: nothing is being extrapolated
	if w := screenWarning(cfg, cands, 65536); w != "" {
		t.Errorf("a screen depth covering everything needs no warning: %q", w)
	}
}

// ---- n-gram speculation is not extrapolated (Inkling-2, warm-up on, screen 16384) ----

// The measured rows of the run in which the fit was exact for the two plain
// candidates (7.36 and 7.37 predicted, 7.44 and 7.37 measured at 65536) and
// 148% low for the n-gram one (3.80 predicted, 9.43 measured): its acceptance
// went 0.59, 0.02, 0.15, 0.60 across the depths, so there is no curve.
func ngramScreenSetup(t *testing.T) (*Config, []*Candidate, *RunManifest) {
	t.Helper()
	// the n-gram candidate is not first: being first would promote it anyway
	cfg, err := parseConfigString(`
model = /m.gguf
[tier2]
depths = 1024, 4096, 8192, 16384, 65536
[baseline-nospec]
spec-type = none
[threads-24]
spec-type = none
threads = 24
[baseline]
spec-type = ngram-mod
`)
	if err != nil {
		t.Fatal(err)
	}
	m := &RunManifest{Candidates: []CandidateResult{
		{Name: "baseline-nospec", T2: rowsAt(11.586, 11.215, 10.858, 10.183)(1024, 4096, 8192, 16384)},
		{Name: "threads-24", T2: rowsAt(11.281, 10.903, 10.199)(4096, 8192, 16384)},
		{Name: "baseline", T2: rowsAt(11.710, 12.970, 9.083, 8.190)(1024, 4096, 8192, 16384)},
	}}
	return cfg, candPtrs(cfg), m
}

func TestScreeningNeverLeavesAnNgramCandidateShallowOnAFit(t *testing.T) {
	cfg, cands, m := ngramScreenSetup(t)
	r := promoteSet(m, cfg, cands, 16384, 1, 0.05)

	// the plain ones are ranked by their (accurate) fits; one slot goes to the best
	for name, want := range map[string]float64{"baseline-nospec": 7.36, "threads-24": 7.37} {
		if p := r.Predicted[name]; p < want-0.15 || p > want+0.15 {
			t.Errorf("%s predicted %.2f, the run printed %.2f", name, p, want)
		}
	}
	// the n-gram one is not ranked at all ...
	if _, ranked := r.Predicted["baseline"]; ranked {
		t.Errorf("baseline was ranked on a fit: %v", r.Predicted)
	}
	if r.Always["baseline"] == "" {
		t.Errorf("baseline has no reason for going deeper: %v", r.Always)
	}
	// ... and goes deeper anyway; before this, its 3.80 left it shallow
	// whenever it was not the config's first candidate, and it was the winner
	promoted := map[string]bool{}
	for _, n := range r.Promoted {
		promoted[n] = true
	}
	if !promoted["baseline"] {
		t.Errorf("the n-gram candidate was left shallow: promoted %v", r.Promoted)
	}
	// it does not use up -promote 1: the best plain candidate still goes
	// (baseline-nospec is the config's first, so both plain ones go)
	if !promoted["threads-24"] || !promoted["baseline-nospec"] || len(r.Promoted) != 3 {
		t.Errorf("promoted = %v", r.Promoted)
	}
}

func TestScreeningWithOnlyNgramCandidatesStillDeepens(t *testing.T) {
	cfg, err := parseConfigString("model = /m.gguf\n[tier2]\ndepths = 4096, 16384, 65536\n[a]\nspec-type = ngram-mod\n[b]\nspec-type = ngram-mod\nthreads = 8\n")
	if err != nil {
		t.Fatal(err)
	}
	m := &RunManifest{Candidates: []CandidateResult{
		{Name: "a", T2: rowsAt(12, 9)(4096, 16384)}, {Name: "b", T2: rowsAt(11, 12)(4096, 16384)},
	}}
	r := promoteSet(m, cfg, candPtrs(cfg), 16384, 1, 0.05)
	if len(r.Predicted) != 0 || !reflect.DeepEqual(r.Promoted, []string{"a", "b"}) {
		t.Errorf("promoted %v, predicted %v", r.Promoted, r.Predicted)
	}
	// one that never loaded has nothing to deepen
	m.Candidates[1].T2 = nil
	m.Candidates[1].T2Skip = "server failed to load"
	if r := promoteSet(m, cfg, candPtrs(cfg), 16384, 1, 0.05); !reflect.DeepEqual(r.Promoted, []string{"a"}) {
		t.Errorf("a failed load was promoted: %v", r.Promoted)
	}
}

func TestHistoryDependent(t *testing.T) {
	for _, tc := range []struct {
		spec string
		mtp  *bool
		want bool
	}{
		{"ngram-mod", nil, true},
		{"ngram-simple", nil, true},
		{"none", nil, false},
		{"draft-mtp", nil, false},
		{"", nil, false},
		{"auto", ptr(false), true}, // no draft model: auto means ngram
		{"auto", ptr(true), false}, // MTP model: auto means the draft model
	} {
		src := "model = /m.gguf\n[x]\n"
		if tc.spec != "" {
			src += "spec-type = " + tc.spec + "\n"
		}
		cfg, err := parseConfigString(src)
		if err != nil {
			t.Fatal(err)
		}
		m := &RunManifest{}
		if tc.mtp != nil {
			m.ModelInfo = &ggufModel{MTP: *tc.mtp}
		}
		if got := historyDependent(m, cfg, &cfg.Candidates[0]); got != tc.want {
			t.Errorf("spec-type %q (mtp %v): %v, want %v", tc.spec, tc.mtp, got, tc.want)
		}
	}
}

func ptr(b bool) *bool { return &b }

// withClock stamps every row of a candidate with a shader clock, except the
// ones in odd, which get that clock instead.
func withClock(rows []DepthResult, mhz int, odd map[int]int) []DepthResult {
	for i := range rows {
		rows[i].GPUMHz = mhz
		if m, ok := odd[rows[i].Depth]; ok {
			rows[i].GPUMHz = m
		}
	}
	return rows
}

// A row measured in another power state (the firmware's boost allowance, or a
// throttle) is not on the candidate's line.  Fitting through it tilts the
// line and the prediction at 262k with it; the check that flags such rows for
// the report has to keep them out of the ranking too.
func TestScreeningLeavesOutRowsMeasuredAtAnOffClock(t *testing.T) {
	cfg := screenConfig(t)
	depths := []int{4096, 8192, 16384, 32768}
	build := func(oddMHz int) *RunManifest {
		return &RunManifest{Candidates: []CandidateResult{
			{Name: "base", T2: withClock(rowsAt(10, 10, 10, 10)(depths...), 2000, nil)},
			// one fast row, as if measured while the boost allowance was left
			{Name: "steep", T2: withClock(rowsAt(10, 14, 10, 10)(depths...), 2000, map[int]int{8192: oddMHz})},
			{Name: "flat", T2: withClock(rowsAt(10, 10, 10, 10)(depths...), 2000, nil)},
		}}
	}

	s := promoteSet(build(2800), cfg, candPtrs(cfg), 32768, 3, 0.10)
	if got := s.LeftOut["steep"]; !reflect.DeepEqual(got, []int{8192}) {
		t.Errorf("left out = %v, want [8192]", s.LeftOut)
	}
	if got := s.Predicted["steep"]; relErr(got, 10) > 0.01 {
		t.Errorf("predicted %.2f at 262144, want 10 (the line through the other three rows)", got)
	}
	if len(s.LeftOut["base"]) != 0 || len(s.LeftOut["flat"]) != 0 {
		t.Errorf("rows at the common clock were left out: %v", s.LeftOut)
	}

	// the control: the same numbers at a normal clock are a normal row, and the
	// fit goes through it (so this test would notice if the exclusion were
	// applied to everything)
	s = promoteSet(build(2000), cfg, candPtrs(cfg), 32768, 3, 0.10)
	if len(s.LeftOut) != 0 {
		t.Errorf("nothing was off the clock, yet left out %v", s.LeftOut)
	}
	if got := s.Predicted["steep"]; relErr(got, 10) < 0.03 {
		t.Errorf("predicted %.2f: the row at the normal clock should have tilted the fit", got)
	}
}

// With too few other rows there is nothing to fit without the odd one, and
// a fit through all of them is better than none.
func TestScreeningKeepsOffClockRowsWhenTheyAreAllItHas(t *testing.T) {
	cfg := screenConfig(t)
	depths := []int{4096, 32768}
	m := &RunManifest{Candidates: []CandidateResult{
		{Name: "base", T2: withClock(rowsAt(10, 10)(depths...), 2000, nil)},
		{Name: "steep", T2: withClock(rowsAt(14, 10)(depths...), 2000, map[int]int{4096: 2800})},
		{Name: "flat", T2: withClock(rowsAt(10, 10)(depths...), 2000, nil)},
	}}
	s := promoteSet(m, cfg, candPtrs(cfg), 32768, 3, 0.10)
	if len(s.LeftOut) != 0 {
		t.Errorf("left out %v with only two rows to fit", s.LeftOut)
	}
	if _, ok := s.Predicted["steep"]; !ok {
		t.Error("steep has two rows and should still be predicted")
	}
}
