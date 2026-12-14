package main

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const emitConfig = `
hf = org/m:q4
ctx-size = 4096
jinja = true

[baseline]
threads = 12
flash-attn = true

[fast]
inherit = baseline
threads = 16

[shallow]
inherit = baseline
threads = 24

[ubatch-512]
inherit = baseline
ubatch-size = 512
tier2 = no

[ghost]
inherit = baseline
threads = 99
`

func emitFixture(t *testing.T) (*RunManifest, *Config) {
	t.Helper()
	cfg, err := parseConfigString(emitConfig)
	if err != nil {
		t.Fatal(err)
	}
	m := &RunManifest{
		Model: "org/m:q4", ConfigText: emitConfig,
		Candidates: []CandidateResult{
			// measured at 4k and 64k
			{Name: "baseline", T2: []DepthResult{row(4096, 100, 30), row(65536, 50, 10)}},
			{Name: "fast", T2: []DepthResult{row(4096, 100, 28), row(65536, 50, 12)}},
			// only ever measured shallow: tg at 4k is high but says nothing about 64k
			{Name: "shallow", T2: []DepthResult{row(4096, 100, 99)}},
			// tier-1 only, with absurdly good numbers (a different layer, shallow)
			{Name: "ubatch-512", T1: []DepthResult{row(1024, 500, 200)}},
			// "ghost" never ran: it has no result at all
		},
	}
	return m, cfg
}

func TestRankRunNeverMixesDepthsOrPhases(t *testing.T) {
	m, cfg := emitFixture(t)

	// default: tier 2, and the deepest depth *every* candidate has - which is
	// 4096 because "shallow" stops there; ubatch-512 (tier 1) is not compared
	rk, err := rankRun(m, cfg, "", 0, "tg", "")
	if err != nil {
		t.Fatal(err)
	}
	if rk.Phase != "t2" || rk.Depth != 4096 || rk.Winner.Cand.Name != "shallow" || rk.Ranked != 3 {
		t.Errorf("default: %+v winner %s", rk, rk.Winner.Cand.Name)
	}

	// an explicit deep depth only ranks the candidates that measured it, and
	// says who was left out - "shallow" must not win on its 4k number
	rk, err = rankRun(m, cfg, "", 65536, "tg", "")
	if err != nil {
		t.Fatal(err)
	}
	if rk.Winner.Cand.Name != "fast" || rk.Depth != 65536 || rk.Ranked != 2 ||
		!reflect.DeepEqual(rk.Excluded, []string{"shallow"}) {
		t.Errorf("deep: %+v winner %s", rk, rk.Winner.Cand.Name)
	}
	// the winner carries its resolved flags (parent + own)
	if f := rk.Winner.Flags; f["threads"] != "16" || f["flash-attn"] != "true" || f["ctx-size"] != "4096" {
		t.Errorf("winner flags = %v", f)
	}

	// by pp, same depth
	rk, err = rankRun(m, cfg, "", 65536, "pp", "")
	if err != nil || rk.Winner.Value != 50 {
		t.Errorf("pp: %+v %v", rk, err)
	}
}

func TestRankRunTierOneOnRequest(t *testing.T) {
	m, cfg := emitFixture(t)
	rk, err := rankRun(m, cfg, "t1", 0, "tg", "")
	if err != nil {
		t.Fatal(err)
	}
	if rk.Phase != "t1" || rk.Winner.Cand.Name != "ubatch-512" || rk.Depth != 1024 {
		t.Errorf("t1: %+v", rk)
	}
	// with no tier-2 rows anywhere, the default falls back to tier 1
	m.Candidates = m.Candidates[3:]
	if rk, err = rankRun(m, cfg, "", 0, "tg", ""); err != nil || rk.Phase != "t1" {
		t.Errorf("fallback: %+v %v", rk, err)
	}
}

func TestRankRunSkipsCandidatesTheRunNeverReached(t *testing.T) {
	// regression: a config candidate with no result in the manifest used to
	// be a nil dereference (interrupted run, -only, -phases)
	m, cfg := emitFixture(t)
	if m.result("ghost") != nil {
		t.Fatal("fixture should not contain ghost")
	}
	if _, err := rankRun(m, cfg, "", 0, "tg", ""); err != nil {
		t.Fatal(err)
	}
	if _, err := rankRun(m, cfg, "", 0, "tg", "ghost"); err == nil ||
		!strings.Contains(err.Error(), `"ghost" has no t2 results`) {
		t.Errorf("forcing an unrun candidate: %v", err)
	}
	empty := &RunManifest{ConfigText: emitConfig}
	if _, err := rankRun(empty, cfg, "", 0, "tg", ""); err == nil {
		t.Error("a run with no results must be an error, not a panic")
	}
}

func TestRankRunForcedCandidateAndErrors(t *testing.T) {
	m, cfg := emitFixture(t)
	rk, err := rankRun(m, cfg, "", 0, "tg", "baseline")
	if err != nil || rk.Winner.Cand.Name != "baseline" || rk.Depth != 65536 {
		t.Errorf("forced baseline: %+v %v", rk, err)
	}
	if _, err := rankRun(m, cfg, "", 0, "nope", ""); err == nil {
		t.Error("bad metric")
	}
	if _, err := rankRun(m, cfg, "t3", 0, "tg", ""); err == nil {
		t.Error("bad phase")
	}
	if _, err := rankRun(m, cfg, "", 8192, "tg", ""); err == nil || !strings.Contains(err.Error(), "depth 8192") {
		t.Errorf("a depth nobody measured: %v", err)
	}
	// no depth in common
	m.Candidates = []CandidateResult{
		{Name: "baseline", T2: []DepthResult{row(4096, 1, 1)}},
		{Name: "fast", T2: []DepthResult{row(8192, 1, 1)}},
	}
	if _, err := rankRun(m, cfg, "", 0, "tg", ""); err == nil || !strings.Contains(err.Error(), "share no measured depth") {
		t.Errorf("no common depth: %v", err)
	}
	// failed (zero) rows never compete
	m.Candidates = []CandidateResult{
		{Name: "baseline", T2: []DepthResult{row(4096, 5, 5)}},
		{Name: "fast", T2: []DepthResult{row(4096, 100, 0)}},
	}
	if rk, err = rankRun(m, cfg, "", 0, "tg", ""); err != nil || rk.Winner.Cand.Name != "baseline" || rk.Ranked != 1 {
		t.Errorf("zero rows: %+v %v", rk, err)
	}
}

func TestRunEmitOutput(t *testing.T) {
	m, _ := emitFixture(t)
	dir := t.TempDir()
	if err := writeRun(dir, m); err != nil {
		t.Fatal(err)
	}
	var out, errOut bytes.Buffer
	if err := runEmit([]string{"-run", dir, "-depth", "65536"}, &out, &errOut); err != nil {
		t.Fatal(err)
	}
	want := "[org/m:q4]\nhf = org/m:q4\nctx-size = 4096\njinja = true\nthreads = 16\nflash-attn = true\n"
	if out.String() != want {
		t.Errorf("stdout:\n%s\nwant:\n%s", out.String(), want)
	}
	for _, want := range []string{"ranked 2 candidate(s) by tg at depth 65536 (tier2)", "no row at that depth: shallow", "winner by tg: fast"} {
		if !strings.Contains(errOut.String(), want) {
			t.Errorf("stderr lacks %q:\n%s", want, errOut.String())
		}
	}

	out.Reset()
	if err := runEmit([]string{"-run", dir, "-candidate", "baseline", "-section", "mine"}, &out, &errOut); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out.String(), "[mine]\n") || !strings.Contains(out.String(), "threads = 12\n") {
		t.Errorf("forced candidate: %s", out.String())
	}

	if err := runEmit(nil, &out, &errOut); err == nil {
		t.Error("-run is required")
	}
	if err := runEmit([]string{"-run", filepath.Join(dir, "missing")}, &out, &errOut); !os.IsNotExist(unwrapPathErr(err)) {
		t.Errorf("missing run dir: %v", err)
	}
}

func unwrapPathErr(err error) error {
	if pe, ok := err.(*os.PathError); ok {
		return pe.Err
	}
	return err
}

func TestChainFlagKeys(t *testing.T) {
	cfg, err := parseConfigString(emitConfig)
	if err != nil {
		t.Fatal(err)
	}
	var fast *Candidate
	for i := range cfg.Candidates {
		if cfg.Candidates[i].Name == "fast" {
			fast = &cfg.Candidates[i]
		}
	}
	if got := chainFlagKeys(cfg, fast); !reflect.DeepEqual(got, []string{"threads", "flash-attn"}) {
		t.Errorf("parents first, no duplicates: %v", got)
	}
}

// A candidate that inherits from a speculating baseline and turns speculation
// off used to emit the baseline's speculator tuning too: keys that configure
// nothing, and that read as if the block still speculated.
func TestEmitDropsSpeculatorTuningWhenSpeculationIsOff(t *testing.T) {
	const cfgText = `
hf = org/m:q4
ctx-size = 4096

[baseline]
threads = 12
spec-type = ngram-mod
spec-ngram-mod-n-min = 48
spec-ngram-mod-n-max = 64

[baseline-nospec]
inherit = baseline
spec-type = none

[spec-ngram]
inherit = baseline-nospec
spec-type = ngram-mod
spec-ngram-mod-n-min = 32
`
	m := &RunManifest{Model: "org/m:q4", ConfigText: cfgText, Candidates: []CandidateResult{
		{Name: "baseline", T2: []DepthResult{row(4096, 100, 8)}},
		{Name: "baseline-nospec", T2: []DepthResult{row(4096, 100, 10)}},
		{Name: "spec-ngram", T2: []DepthResult{row(4096, 100, 9)}},
	}}
	dir := t.TempDir()
	if err := writeRun(dir, m); err != nil {
		t.Fatal(err)
	}
	emit := func(args ...string) string {
		t.Helper()
		var out, errOut bytes.Buffer
		if err := runEmit(append([]string{"-run", dir}, args...), &out, &errOut); err != nil {
			t.Fatal(err)
		}
		return out.String()
	}

	got := emit()
	if want := "[org/m:q4]\nhf = org/m:q4\nctx-size = 4096\nthreads = 12\nspec-type = none\n"; got != want {
		t.Errorf("speculation off:\n%s\nwant:\n%s", got, want)
	}
	// speculation on keeps what it was tuned with, the candidate's own value first
	got = emit("-candidate", "spec-ngram")
	if !strings.Contains(got, "spec-type = ngram-mod\n") || !strings.Contains(got, "spec-ngram-mod-n-min = 32\n") ||
		!strings.Contains(got, "spec-ngram-mod-n-max = 64\n") {
		t.Errorf("speculation on lost its tuning:\n%s", got)
	}
	// the model survives a renamed section
	if got = emit("-section", "mine"); !strings.HasPrefix(got, "[mine]\nhf = org/m:q4\n") {
		t.Errorf("renamed section:\n%s", got)
	}

	// a local file is a model =, not an hf =
	m.Model = "/models/m.gguf"
	m.ConfigText = strings.Replace(cfgText, "hf = org/m:q4", "model = /models/m.gguf", 1)
	if err := writeRun(dir, m); err != nil {
		t.Fatal(err)
	}
	if got = emit("-section", "mine"); !strings.HasPrefix(got, "[mine]\nmodel = /models/m.gguf\n") || strings.Contains(got, "hf =") {
		t.Errorf("local model:\n%s", got)
	}
}

func TestSpecKeyUnused(t *testing.T) {
	for _, tc := range []struct {
		key, spec string
		unused    bool
	}{
		{"spec-draft-n-max", "none", true},
		{"spec-ngram-mod-n-min", "none", true},
		{"spec-draft-n-max", "ngram-mod", true}, // the MTP tuning a swapped-in n-gram candidate inherited
		{"spec-ngram-mod-n-max", "draft-mtp", true},
		{"spec-draft-n-max", "draft-mtp", false},
		{"spec-draft-n-max", "draft-mtp,ngram-mod", false},
		{"spec-ngram-mod-n-max", "draft-mtp,ngram-mod", false},
		{"spec-ngram-map-k-size-n", "ngram-map-k4v", false},
		{"spec-ngram-simple-size-n", "ngram-mod", true},
		{"spec-type", "none", false},
		{"spec-something-new", "none", false}, // not known, so kept
		{"threads", "none", false},
		{"spec-draft-n-max", "", false},
		{"spec-draft-n-max", "auto", false},
	} {
		if got := specKeyUnused(tc.key, tc.spec); got != tc.unused {
			t.Errorf("specKeyUnused(%q, %q) = %v, want %v", tc.key, tc.spec, got, tc.unused)
		}
	}
}
