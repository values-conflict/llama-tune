package main

import (
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
)

func row(depth int, pp, tg float64) DepthResult {
	return DepthResult{Depth: depth, PP: pp, TG: tg, At: "2026-01-01T00:00:00Z"}
}

func TestMissingDepths(t *testing.T) {
	have := []DepthResult{row(1024, 10, 5), row(2048, 10, 0) /* failed */, row(4096, 0, 5) /* failed */}
	got := missingDepths([]int{1024, 2048, 4096, 8192}, have)
	if !reflect.DeepEqual(got, []int{2048, 4096, 8192}) {
		t.Errorf("missing = %v", got)
	}
	if got := missingDepths(nil, have); got != nil {
		t.Errorf("nothing wanted, got %v", got)
	}
}

func TestMergePhase(t *testing.T) {
	old := []DepthResult{row(4096, 1, 1), row(1024, 2, 2)}
	fresh := []DepthResult{row(4096, 9, 9), row(8192, 3, 3)}
	got := mergePhase(old, fresh)
	want := []DepthResult{row(1024, 2, 2), row(4096, 9, 9), row(8192, 3, 3)}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("merge = %+v, want %+v", got, want)
	}
	if len(old) != 2 || old[0].PP != 1 {
		t.Error("merge must not modify its inputs")
	}
}

func TestAggregateRepeats(t *testing.T) {
	a := DepthResult{Depth: 4096, PromptN: 100, PP: 100, TG: 10, DraftN: 10, DraftAcc: 5, At: "t1"}
	b := DepthResult{Depth: 4096, PromptN: 102, PP: 200, TG: 20, DraftN: 30, DraftAcc: 25, At: "t2"}
	got := aggregateRepeats([]DepthResult{a, b})
	if got.PP != 150 || got.TG != 15 || got.Repeats != 2 || got.PromptN != 101 {
		t.Errorf("mean wrong: %+v", got)
	}
	// pooled, not averaged-of-ratios: 30 accepted of 40 drafted
	if got.DraftN != 40 || got.DraftAcc != 30 || got.acceptRate() != 0.75 {
		t.Errorf("draft counts should pool: %+v", got)
	}
	if got.At != "t2" || got.Depth != 4096 {
		t.Errorf("stamp/depth: %+v", got)
	}

	// a failed repeat is left out of the mean, not averaged in as zero
	bad := DepthResult{Depth: 4096, PP: 100, TG: 0}
	got = aggregateRepeats([]DepthResult{a, bad})
	if got.TG != 10 || got.PP != 100 || got.Repeats != 0 {
		t.Errorf("with one failed repeat: %+v", got)
	}
	// all failed: a row that resume will treat as missing
	if got = aggregateRepeats([]DepthResult{bad, bad}); rowValid(got) {
		t.Errorf("all-failed aggregate must be invalid: %+v", got)
	}
	if got = aggregateRepeats(nil); rowValid(got) {
		t.Errorf("empty aggregate must be invalid: %+v", got)
	}
	// a single repeat stays a plain row
	if got = aggregateRepeats([]DepthResult{a}); got.Repeats != 0 || got.TG != 10 {
		t.Errorf("single: %+v", got)
	}
}

func TestClearSatisfiedErrors(t *testing.T) {
	mk := func() *CandidateResult {
		return &CandidateResult{Errors: []string{"tier1: boom", "tier2: bang", "skipped: x"}}
	}
	cr := mk()
	clearSatisfiedErrors(cr, "tier1", []int{1024}, []DepthResult{row(1024, 1, 1)})
	if !reflect.DeepEqual(cr.Errors, []string{"tier2: bang", "skipped: x"}) {
		t.Errorf("satisfied: %v", cr.Errors)
	}
	cr = mk()
	clearSatisfiedErrors(cr, "tier1", []int{1024, 2048}, []DepthResult{row(1024, 1, 1)})
	if len(cr.Errors) != 3 {
		t.Errorf("a depth is still missing, errors must stay: %v", cr.Errors)
	}
}

func TestPhaseKey(t *testing.T) {
	flags := map[string]string{"threads": "4", "flash-attn": "true", "ctx-size": "4096"}
	k := phaseKey("t1", flags, 64, 8, 1)
	for i := 0; i < 20; i++ {
		if phaseKey("t1", flags, 64, 8, 1) != k {
			t.Fatal("the key must not depend on map iteration order")
		}
	}
	other := map[string]string{"threads": "5", "flash-attn": "true", "ctx-size": "4096"}
	if phaseKey("t1", other, 64, 8, 1) == k {
		t.Error("a changed flag must change the key")
	}
	if phaseKey("t1", flags, 64, 8, 2) == k {
		t.Error("a changed workload must change the key")
	}
	if phaseKey("t2", flags, 64, 8, 1) == k {
		t.Error("the phase is part of the key")
	}
}

func TestDropStale(t *testing.T) {
	mk := func() *CandidateResult {
		return &CandidateResult{
			T1: []DepthResult{row(1, 1, 1)}, T2: []DepthResult{row(2, 2, 2)}, T2Skip: "server failed to load",
			T1Key: "old1", T2Key: "old2",
			Errors: []string{"tier1: a", "tier2: b", "skipped: c"},
		}
	}
	// matching keys: nothing changes
	cr := mk()
	if msgs := cr.dropStale("old1", "old2"); len(msgs) != 0 || len(cr.T1) != 1 || len(cr.T2) != 1 || cr.T2Skip == "" {
		t.Errorf("matching keys: %v %+v", msgs, cr)
	}
	// changed T2 key: tier 2 (rows, skip marker, errors) goes, tier 1 stays
	cr = mk()
	msgs := cr.dropStale("old1", "new2")
	if len(msgs) != 1 || !strings.HasPrefix(msgs[0], "tier2:") {
		t.Errorf("msgs = %v", msgs)
	}
	if len(cr.T1) != 1 || cr.T2 != nil || cr.T2Skip != "" || cr.T2Key != "" {
		t.Errorf("tier2 should be reset, tier1 kept: %+v", cr)
	}
	if !reflect.DeepEqual(cr.Errors, []string{"tier1: a", "skipped: c"}) {
		t.Errorf("errors = %v", cr.Errors)
	}
	// results written before keys existed are trusted
	legacy := &CandidateResult{T1: []DepthResult{row(1, 1, 1)}, T2: []DepthResult{row(2, 2, 2)}}
	if msgs := legacy.dropStale("a", "b"); len(msgs) != 0 || len(legacy.T1) != 1 || len(legacy.T2) != 1 {
		t.Errorf("legacy rows must be kept: %v %+v", msgs, legacy)
	}
}

func TestWriteRunRoundTripAndAtomic(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "run")
	m := &RunManifest{
		Tool: "t", Model: "org/m:q4", ConfigText: "x",
		Candidates: []CandidateResult{{
			Name: "base", T1Key: "k1",
			T1: []DepthResult{row(1024, 100, 10)},
			T2: []DepthResult{{Depth: 4096, PP: 1, TG: 2, Repeats: 2, DraftN: 4, DraftAcc: 3}},
		}},
	}
	if err := writeRun(dir, m); err != nil {
		t.Fatal(err)
	}
	if err := writeRun(dir, m); err != nil { // overwrite
		t.Fatal(err)
	}
	got, err := loadRun(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, m) {
		t.Errorf("round trip:\n got %+v\nwant %+v", got, m)
	}
	entries, _ := os.ReadDir(dir)
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	if !reflect.DeepEqual(names, []string{"results.md", "results.tsv", "run.json"}) {
		t.Errorf("only the three result files may remain (no temp files): %v", names)
	}
	if st, _ := os.Stat(filepath.Join(dir, "run.json")); st.Mode().Perm() != 0644 {
		t.Errorf("run.json mode = %v, want 0644", st.Mode().Perm())
	}
}

func TestLoadRunDistinguishesMissingFromCorrupt(t *testing.T) {
	dir := t.TempDir()
	if _, err := loadRun(dir); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing run.json: %v, want ErrNotExist", err)
	}
	os.WriteFile(filepath.Join(dir, "run.json"), []byte(`{"model": "x", "candid`), 0644)
	_, err := loadRun(dir)
	if err == nil || errors.Is(err, os.ErrNotExist) || !strings.Contains(err.Error(), "not valid run JSON") {
		t.Errorf("corrupt run.json: %v", err)
	}
}

func TestTSVAndMarkdown(t *testing.T) {
	m := &RunManifest{
		Model: "org/m:q4", Time: "now", Build: "42 (abc)",
		Candidates: []CandidateResult{
			{Name: "base", T1: []DepthResult{row(1000, 100, 10.3)},
				T2: []DepthResult{{Depth: 4000, PromptN: 3900, PP: 50, TG: 5, DraftN: 4, DraftAcc: 3, GPUMHz: 2400, GPUTempC: 61}}},
			{Name: "broken", T2Skip: "server failed to load", Errors: []string{"tier2: boom"}},
		},
	}
	tsv := m.tsv()
	for _, want := range []string{
		"phase\tcandidate\tdepth",
		"phase\tcandidate\tdepth\tprompt_n\tpp_tps\ttg_tps\tdraft_acc\tgpu_mhz\tgpu_temp_c\n",
		"tier1\tbase\t1000\t0\t100.000\t10.300\t\t\t\n", // no clock recorded: empty columns
		"tier2\tbase\t4000\t3900\t50.000\t5.000\t0.750\t2400\t61\n",
	} {
		if !strings.Contains(tsv, want) {
			t.Errorf("tsv lacks %q:\n%s", want, tsv)
		}
	}
	md := m.markdown()
	for _, want := range []string{
		"| candidate | 1k tg | 4k tg |", // depth labels
		"| base | 10.3 (100) | - |",     // tier 1: no 4k
		"| base | - | 5.0 (50), acc 0.75 |",
		"- broken: server failed to load",
		"- broken: tier2: boom",
	} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown lacks %q:\n%s", want, md)
		}
	}
	if depthLabel(1500) != "1500" || depthLabel(2000) != "2k" {
		t.Error("depthLabel")
	}
	if pct(0, 5) != 0 || pct(10, 15) != 50 {
		t.Error("pct")
	}
}

// clocksRun builds a manifest whose tier-2 rows carry the given clocks:
// candidate name -> depth -> MHz.
func clocksRun(rows map[string]map[int]int, order ...string) *RunManifest {
	m := &RunManifest{}
	for _, name := range order {
		cr := CandidateResult{Name: name}
		var depths []int
		for d := range rows[name] {
			depths = append(depths, d)
		}
		sort.Ints(depths)
		for _, d := range depths {
			cr.T2 = append(cr.T2, DepthResult{Depth: d, PP: 100, TG: 10, GPUMHz: rows[name][d]})
		}
		m.Candidates = append(m.Candidates, cr)
	}
	return m
}

// the clocks of the Inkling sweep that scored one config 18% apart: the first
// candidate ran on a cool GPU, everything after at the sustained limit.
func TestClockOutliersFlagTheBoostedRows(t *testing.T) {
	m := clocksRun(map[string]map[int]int{
		"baseline":   {4096: 2313, 16384: 2410, 65536: 1807},
		"spec-ngram": {4096: 1646, 16384: 1733, 65536: 1802},
		"threads-24": {4096: 1690, 16384: 1700},
	}, "baseline", "spec-ngram", "threads-24")
	by := clockOutliers(m)
	// 65536 has two clocks only: no norm to compare against, nothing said
	want := []clockOutlier{{4096, 2313, 1690}, {16384, 2410, 1733}}
	if len(by) != 1 || !reflect.DeepEqual(by["baseline"], want) {
		t.Fatalf("outliers = %+v", by)
	}
	note := clockNote(by["baseline"])
	for _, w := range []string{depthLabel(4096) + ", " + depthLabel(16384), "2313-2410 MHz", "+37% to +39%", "same depth", "may not compare"} {
		if !strings.Contains(note, w) {
			t.Errorf("note %q lacks %q", note, w)
		}
	}
	w := clockWarning(m)
	for _, s := range []string{"2 tier-2 row(s)", "baseline", "same depth", "-gpu-warm"} {
		if !strings.Contains(w, s) {
			t.Errorf("warning %q lacks %q", w, s)
		}
	}
	// the note sits under the tier-2 table and nowhere else
	md := m.markdown()
	tier2 := md[strings.Index(md, "## tier2"):]
	if !strings.Contains(tier2, "- baseline: "+depthLabel(4096)+", "+depthLabel(16384)+" measured at 2313-2410 MHz") || strings.Contains(md[:strings.Index(md, "## tier2")], "MHz") {
		t.Errorf("markdown:\n%s", md)
	}
}

// the run with the warm-up on, every candidate at the sustained limit.  The
// clock creeps up with depth (1627 MHz at 1k, 1862 at 65k) for all of them;
// compared against the median of the whole run (1662 MHz) the 65k rows were
// +12% and raised a warning.  Compared at their own depth they agree to 3%.
func TestClockOutliersAcceptTheSustainedClockCreepingUpWithDepth(t *testing.T) {
	m := clocksRun(map[string]map[int]int{
		"baseline":        {1024: 1638, 4096: 1627, 8192: 1662, 16384: 1712, 65536: 1801},
		"baseline-nospec": {1024: 1631, 4096: 1653, 8192: 1661, 16384: 1709, 65536: 1856},
		"threads-24":      {4096: 1652, 8192: 1662, 16384: 1694, 32768: 1776, 65536: 1862},
	}, "baseline", "baseline-nospec", "threads-24")
	if by := clockOutliers(m); len(by) != 0 {
		t.Errorf("flagged %+v", by)
	}
	if w := clockWarning(m); w != "" {
		t.Errorf("warning = %q", w)
	}
	if strings.Contains(m.markdown(), "power state") {
		t.Error("a clean run grew a clock note")
	}
	// the sweep with -gpu-warm on, one depth: 1639, 1631, 1628 MHz
	m = clocksRun(map[string]map[int]int{
		"baseline": {4096: 1639}, "ub256": {4096: 1631}, "threads-8": {4096: 1628},
	}, "baseline", "ub256", "threads-8")
	if by := clockOutliers(m); len(by) != 0 {
		t.Errorf("flagged %+v", by)
	}
	// nothing recorded (another vendor, or an old run.json): nothing to say
	if by := clockOutliers(clocksRun(map[string]map[int]int{"a": {4096: 0}, "b": {4096: 0}, "c": {4096: 0}}, "a", "b", "c")); by != nil {
		t.Errorf("flagged rows without a clock: %+v", by)
	}
}

func TestClockOutliersNeedPeersAndCatchThrottlingToo(t *testing.T) {
	// two candidates are not a norm: which of them is the odd one out?
	if by := clockOutliers(clocksRun(map[string]map[int]int{"a": {4096: 2500}, "b": {4096: 1800}}, "a", "b")); by != nil {
		t.Errorf("two peers: %+v", by)
	}
	// a candidate that ran into a throttle is as incomparable as one that got a boost
	m := clocksRun(map[string]map[int]int{"a": {4096: 1800}, "b": {4096: 1810}, "slow": {4096: 1300}}, "a", "b", "slow")
	if by := clockOutliers(m); len(by["slow"]) != 1 || by["slow"][0].Median != 1800 {
		t.Errorf("a throttled row was not flagged: %+v", by)
	}
}

// Tier-1 rows carry a clock too, and are held to the same check against the
// other candidates' tier-1 rows (never against tier 2: llama-bench and the
// server load the GPU differently).  The note sits under the tier-1 table.
func TestClockOutliersCoverTier1OnItsOwn(t *testing.T) {
	m := clocksRun(map[string]map[int]int{
		"a": {4096: 2400, 16384: 2400},
		"b": {4096: 1700, 16384: 1700},
		"c": {4096: 1710, 16384: 1710},
	}, "a", "b", "c")
	for i := range m.Candidates {
		m.Candidates[i].T1, m.Candidates[i].T2 = m.Candidates[i].T2, nil
	}
	if by := clockOutliers(m); len(by) != 0 {
		t.Errorf("tier-2 check read tier-1 rows: %+v", by)
	}
	w := clockWarning(m)
	if !strings.Contains(w, "2 tier-1 row(s) (a)") || strings.Contains(w, "tier-2") || !strings.Contains(w, "under the tier-1 table") {
		t.Errorf("warning = %q", w)
	}
	md := m.markdown()
	i := strings.Index(md, "## tier1")
	if i < 0 || !strings.Contains(md[i:], "- a: ") || !strings.Contains(md[i:], "2400 MHz") {
		t.Errorf("no tier-1 note:\n%s", md)
	}

	// the same clocks split over the two tiers are nobody's outliers: each
	// tier has only its own rows to compare with
	mixed := clocksRun(map[string]map[int]int{"a": {4096: 2400}, "b": {4096: 1700}, "c": {4096: 1710}}, "a", "b", "c")
	mixed.Candidates[0].T1, mixed.Candidates[0].T2 = mixed.Candidates[0].T2, nil
	if w := clockWarning(mixed); w != "" {
		t.Errorf("warning = %q", w)
	}
}
