package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// DepthResult is one measurement at a given context depth.
type DepthResult struct {
	Depth    int     `json:"depth"`                // requested context depth
	PromptN  int     `json:"prompt_n"`             // actual prompt tokens processed
	PP       float64 `json:"pp_tps"`               // prompt processing t/s
	TG       float64 `json:"tg_tps"`               // generation t/s
	DraftN   int     `json:"draft_n"`              // speculative tokens drafted (0 = no spec)
	DraftAcc int     `json:"draft_accepted"`       // speculative tokens accepted
	Repeats  int     `json:"repeats,omitempty"`    // >1: pp/tg are the mean of this many requests
	GPUMHz   int     `json:"gpu_mhz,omitempty"`    // shader clock when the request finished (amdgpu; absent elsewhere)
	GPUTempC int     `json:"gpu_temp_c,omitempty"` // edge temperature then
	At       string  `json:"measured_at"`          // RFC3339; rows resumed from a prior run keep the old stamp
}

func (d DepthResult) acceptRate() float64 {
	if d.DraftN == 0 {
		return -1
	}
	return float64(d.DraftAcc) / float64(d.DraftN)
}

type CandidateResult struct {
	Name   string        `json:"name"`
	T1     []DepthResult `json:"tier1,omitempty"`
	T2     []DepthResult `json:"tier2,omitempty"`
	T1Skip string        `json:"tier1_skip,omitempty"`
	T2Skip string        `json:"tier2_skip,omitempty"`
	Errors []string      `json:"errors,omitempty"`
	// T1Key/T2Key fingerprint the flags and workload the phase's rows were
	// measured under; resume drops rows whose fingerprint no longer matches
	// (runs written before this existed have none and are trusted).
	T1Key string `json:"tier1_key,omitempty"`
	T2Key string `json:"tier2_key,omitempty"`
	// ScreenNote says why a candidate was not measured at the deepest depths
	// (-screen): what it was predicted to reach there, and the best's.
	ScreenNote string `json:"screen_note,omitempty"`
}

type RunManifest struct {
	Tool       string            `json:"tool"`
	Time       string            `json:"time"`
	Hostname   string            `json:"hostname,omitempty"`
	Model      string            `json:"model"` // hf ref or path from config
	ModelPath  string            `json:"model_path,omitempty"`
	Build      string            `json:"build,omitempty"` // llama.cpp "build: N (commit)"
	GPUInfo    string            `json:"gpu_info,omitempty"`
	Hardware   *Hardware         `json:"hardware,omitempty"`
	Backends   string            `json:"backends,omitempty"`
	ConfigFile string            `json:"config_file"`
	ConfigText string            `json:"config_text"`
	LlamaBin   string            `json:"llama_bin"`
	ModelInfo  *ggufModel        `json:"model_info,omitempty"`
	Candidates []CandidateResult `json:"candidates"`
}

func (m *RunManifest) result(name string) *CandidateResult {
	for i := range m.Candidates {
		if m.Candidates[i].Name == name {
			return &m.Candidates[i]
		}
	}
	return nil
}

// writeFileAtomic replaces path with data via a temp file in the same
// directory plus rename, so a kill mid-write leaves the previous complete
// file instead of a truncated one.
func writeFileAtomic(path string, data []byte, perm os.FileMode) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	name := tmp.Name()
	fail := func(err error) error {
		tmp.Close()
		os.Remove(name)
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		return fail(err)
	}
	if err := tmp.Sync(); err != nil {
		return fail(err)
	}
	if err := tmp.Close(); err != nil {
		os.Remove(name)
		return err
	}
	if err := os.Chmod(name, perm); err != nil {
		os.Remove(name)
		return err
	}
	if err := os.Rename(name, path); err != nil {
		os.Remove(name)
		return err
	}
	return nil
}

func writeRun(dir string, m *RunManifest) error {
	if err := os.MkdirAll(dir, 0755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	if err := writeFileAtomic(filepath.Join(dir, "run.json"), data, 0644); err != nil {
		return err
	}
	if err := writeFileAtomic(filepath.Join(dir, "results.tsv"), []byte(m.tsv()), 0644); err != nil {
		return err
	}
	return writeFileAtomic(filepath.Join(dir, "results.md"), []byte(m.markdown()), 0644)
}

// loadRun reads dir/run.json. A missing file is an error satisfying
// errors.Is(err, fs.ErrNotExist); a file that exists but does not parse is
// a different, louder error - callers must not mistake it for "no run yet".
func loadRun(dir string) (*RunManifest, error) {
	path := filepath.Join(dir, "run.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m RunManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("%s is not valid run JSON: %w", path, err)
	}
	return &m, nil
}

// replaceCandidate upserts cr into the manifest by name.
func replaceCandidate(m *RunManifest, cr *CandidateResult) {
	for i := range m.Candidates {
		if m.Candidates[i].Name == cr.Name {
			m.Candidates[i] = *cr
			return
		}
	}
	m.Candidates = append(m.Candidates, *cr)
}

// rowValid reports whether a measured row is a real result. With ignore_eos a
// successful measurement always yields pp>0 and tg>0; a zero in either is a
// failed depth (EOS bail, server hiccup) that must be re-measured, not kept.
func rowValid(d DepthResult) bool {
	return d.PP > 0 && d.TG > 0
}

// missingDepths returns the wanted depths that have no valid measured row yet.
func missingDepths(want []int, have []DepthResult) []int {
	seen := map[int]bool{}
	for _, d := range have {
		if rowValid(d) {
			seen[d.Depth] = true
		}
	}
	var out []int
	for _, d := range want {
		if !seen[d] {
			out = append(out, d)
		}
	}
	return out
}

// mergePhase appends fresh rows onto old ones; fresh wins per depth.
func mergePhase(old, fresh []DepthResult) []DepthResult {
	byDepth := map[int]DepthResult{}
	var order []int
	for _, d := range append(append([]DepthResult{}, old...), fresh...) {
		if _, ok := byDepth[d.Depth]; !ok {
			order = append(order, d.Depth)
		}
		byDepth[d.Depth] = d
	}
	sort.Ints(order)
	out := make([]DepthResult, 0, len(order))
	for _, d := range order {
		out = append(out, byDepth[d])
	}
	return out
}

// clearSatisfiedErrors drops a phase's old errors once every wanted depth
// has a valid row (a re-measured timeout should stop haunting notes).
func clearSatisfiedErrors(cr *CandidateResult, prefix string, want []int, have []DepthResult) {
	seen := map[int]bool{}
	for _, d := range have {
		if rowValid(d) {
			seen[d.Depth] = true
		}
	}
	for _, d := range want {
		if !seen[d] {
			return
		}
	}
	cr.Errors = withoutPrefix(cr.Errors, prefix+":")
}

// withoutPrefix drops the strings that start with prefix.
func withoutPrefix(in []string, prefix string) []string {
	var out []string
	for _, e := range in {
		if !strings.HasPrefix(e, prefix) {
			out = append(out, e)
		}
	}
	return out
}

// phaseKey fingerprints everything besides the depths that determines what
// a phase measures: the resolved flags (sorted) and the workload settings.
func phaseKey(phase string, flags map[string]string, workload ...any) string {
	h := sha256.New()
	fmt.Fprintf(h, "%s\n", phase)
	for _, k := range sortedKeys(flags) {
		fmt.Fprintf(h, "%s=%s\n", k, flags[k])
	}
	fmt.Fprint(h, workload...)
	return hex.EncodeToString(h.Sum(nil))[:16]
}

// dropStale discards a phase's rows, skip marker and errors when they were
// measured under a different fingerprint than the one now configured, and
// returns a message per dropped phase. Without this, editing a candidate's
// flags and resuming would silently attribute the old numbers to the new
// flags. A phase with no recorded fingerprint (older run.json) is trusted.
func (cr *CandidateResult) dropStale(t1Key, t2Key string) []string {
	var msgs []string
	if cr.T1Key != "" && cr.T1Key != t1Key {
		cr.T1, cr.T1Skip, cr.T1Key = nil, "", ""
		cr.Errors = withoutPrefix(cr.Errors, "tier1:")
		msgs = append(msgs, "tier1: flags or workload changed since it was measured, re-measuring")
	}
	if cr.T2Key != "" && cr.T2Key != t2Key {
		cr.T2, cr.T2Skip, cr.T2Key, cr.ScreenNote = nil, "", "", ""
		cr.Errors = withoutPrefix(cr.Errors, "tier2:")
		msgs = append(msgs, "tier2: flags or workload changed since it was measured, re-measuring")
	}
	return msgs
}

func dedupStrings(in []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, s := range in {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

// cmdReport re-renders results.md/tsv from a run's run.json (e.g. after an
// interrupted run) and prints the summary.
func cmdReport(args []string) error {
	fs := flag.NewFlagSet("report", flag.ExitOnError)
	dir := fs.String("dir", "", "run directory (required)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *dir == "" {
		return fmt.Errorf("-dir is required")
	}
	m, err := loadRun(*dir)
	if err != nil {
		return err
	}
	if err := writeRun(*dir, m); err != nil {
		return err
	}
	fmt.Println(m.markdown())
	return nil
}

func f3(v float64) string {
	return fmt.Sprintf("%.3f", v)
}

func depthLabel(d int) string {
	if d >= 1000 && d%1000 == 0 {
		return fmt.Sprintf("%dk", d/1000)
	}
	return fmt.Sprintf("%d", d)
}

func (m *RunManifest) tsv() string {
	var b strings.Builder
	b.WriteString("phase\tcandidate\tdepth\tprompt_n\tpp_tps\ttg_tps\tdraft_acc\tgpu_mhz\tgpu_temp_c\n")
	for _, c := range m.Candidates {
		for _, phase := range []struct {
			name string
			rs   []DepthResult
		}{{"tier1", c.T1}, {"tier2", c.T2}} {
			for _, d := range phase.rs {
				acc := ""
				if d.acceptRate() >= 0 {
					acc = fmt.Sprintf("%.3f", d.acceptRate())
				}
				b.WriteString(fmt.Sprintf("%s\t%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\n",
					phase.name, c.Name, d.Depth, d.PromptN, f3(d.PP), f3(d.TG), acc, blankZero(d.GPUMHz), blankZero(d.GPUTempC)))
			}
		}
	}
	return b.String()
}

func (m *RunManifest) markdown() string {
	var b strings.Builder
	b.WriteString("# llama-tune run\n\n")
	b.WriteString(fmt.Sprintf("- model: `%s`\n", m.Model))
	if m.ModelPath != "" {
		b.WriteString(fmt.Sprintf("- model path: `%s`\n", m.ModelPath))
	}
	if m.Build != "" {
		b.WriteString(fmt.Sprintf("- build: %s\n", m.Build))
	}
	if m.GPUInfo != "" {
		b.WriteString(fmt.Sprintf("- gpu: %s\n", m.GPUInfo))
	}
	for _, l := range m.Hardware.Lines() {
		b.WriteString("- " + l + "\n")
	}
	if m.ModelInfo != nil {
		mi := m.ModelInfo
		b.WriteString(fmt.Sprintf("- arch: %s, %d layers, embd %d, trained ctx %d, ftype %s\n",
			mi.Arch, mi.BlockCount, mi.NEmbd, mi.NContext, mi.FileType))
		if mi.MTP {
			b.WriteString("- MTP: yes (draft-mtp capable)\n")
		} else {
			b.WriteString("- MTP: no\n")
		}
	}
	b.WriteString(fmt.Sprintf("- time: %s\n\n", m.Time))

	depths := []int{}
	seen := map[int]bool{}
	for _, c := range m.Candidates {
		for _, d := range append(append([]DepthResult{}, c.T1...), c.T2...) {
			if !seen[d.Depth] {
				seen[d.Depth] = true
				depths = append(depths, d.Depth)
			}
		}
	}
	sort.Ints(depths)
	clockRows := clockOutliers(m)
	clockRows1 := phaseClockOutliers(m, func(c *CandidateResult) []DepthResult { return c.T1 })

	for _, ph := range []struct {
		name string
		pick func(*CandidateResult) []DepthResult
	}{
		{"tier1 (llama-bench)", func(c *CandidateResult) []DepthResult { return c.T1 }},
		{"tier2 (live server)", func(c *CandidateResult) []DepthResult { return c.T2 }},
	} {
		b.WriteString(fmt.Sprintf("## %s\n\n", ph.name))
		var head []string
		head = append(head, "candidate")
		for _, d := range depths {
			head = append(head, depthLabel(d)+" tg")
		}
		b.WriteString("| " + strings.Join(head, " | ") + " |\n")
		var sep []string
		for range head {
			sep = append(sep, "---")
		}
		b.WriteString("|" + strings.Join(sep, "|") + "|\n")
		for _, c := range m.Candidates {
			var row []string
			row = append(row, c.Name)
			byDepth := map[int]DepthResult{}
			for _, d := range ph.pick(&c) {
				byDepth[d.Depth] = d
			}
			for _, d := range depths {
				if r, ok := byDepth[d]; !ok {
					row = append(row, "-")
				} else {
					cell := fmt.Sprintf("%.1f (%.0f)", r.TG, r.PP)
					if r.acceptRate() >= 0 {
						cell += fmt.Sprintf(", acc %.2f", r.acceptRate())
					}
					row = append(row, cell)
				}
			}
			b.WriteString("| " + strings.Join(row, " | ") + " |\n")
		}
		b.WriteString("\n")
		// skips and errors
		var notes []string
		for _, c := range m.Candidates {
			if c.T1Skip != "" && ph.name == "tier1 (llama-bench)" {
				notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, c.T1Skip))
			}
			if c.T2Skip != "" && ph.name == "tier2 (live server)" {
				notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, c.T2Skip))
			}
			if c.ScreenNote != "" && ph.name == "tier2 (live server)" {
				notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, c.ScreenNote))
			}
			if rows := clockRows[c.Name]; len(rows) > 0 && ph.name == "tier2 (live server)" {
				notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, clockNote(rows)))
			}
			if rows := clockRows1[c.Name]; len(rows) > 0 && ph.name == "tier1 (llama-bench)" {
				notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, clockNote(rows)))
			}
			// each error appears only in the section of the phase that made it
			for _, e := range c.Errors {
				switch {
				case strings.HasPrefix(e, "tier1:") && ph.name == "tier1 (llama-bench)":
					notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, e))
				case strings.HasPrefix(e, "tier2:") && ph.name == "tier2 (live server)":
					notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, e))
				case !strings.Contains(e, "tier") && ph.name == "tier2 (live server)":
					notes = append(notes, fmt.Sprintf("- %s: %s", c.Name, e))
				}
			}
		}
		if len(notes) > 0 {
			b.WriteString("notes:\n")
			b.WriteString(strings.Join(notes, "\n") + "\n\n")
		}
	}
	b.WriteString("(each cell: tg t/s (pp t/s), acc = draft acceptance rate)\n")
	return b.String()
}

// blankZero renders an int, or nothing for 0 (a value that was not recorded).
func blankZero(n int) string {
	if n == 0 {
		return ""
	}
	return strconv.Itoa(n)
}

// A row measured at a shader clock far from the other candidates' at the same
// depth was measured in a different power state (the firmware's boost
// allowance, see the README and warm.go), so its tg is not comparable with
// theirs.  -gpu-warm is what keeps this list empty; it is the check that says
// whether it did.  The comparison is per depth because the sustained clock
// itself creeps up with depth (1627 MHz at 1k to 1862 at 65k on Inkling-2,
// the same for every candidate), which a median over the whole run would
// have flagged as a boost.
const clockTolerance = 0.10

// minClockPeers is how many candidates must have a clock at a depth before
// there is a norm to compare against.
const minClockPeers = 3

// clockOutlier is one tier-2 row measured at a clock outside the tolerance,
// with the median of the candidates measured at its depth.
type clockOutlier struct {
	Depth, MHz, Median int
}

// clockOutliers returns, per candidate, its rows more than clockTolerance
// away from the median clock of every candidate at the same depth.  A depth
// with fewer than minClockPeers clocks has no norm and says nothing.
func clockOutliers(m *RunManifest) map[string][]clockOutlier {
	return phaseClockOutliers(m, func(c *CandidateResult) []DepthResult { return c.T2 })
}

// phaseClockOutliers is clockOutliers for one phase's rows: tier 1 and tier 2
// are compared only with themselves, since llama-bench and the server load
// the GPU differently and settle at different clocks.
func phaseClockOutliers(m *RunManifest, pick func(*CandidateResult) []DepthResult) map[string][]clockOutlier {
	byDepth := map[int][]int{}
	for i := range m.Candidates {
		for _, d := range pick(&m.Candidates[i]) {
			if d.GPUMHz > 0 {
				byDepth[d.Depth] = append(byDepth[d.Depth], d.GPUMHz)
			}
		}
	}
	median := map[int]int{}
	for depth, mhz := range byDepth {
		if len(mhz) < minClockPeers {
			continue
		}
		sort.Ints(mhz)
		med := mhz[len(mhz)/2]
		if len(mhz)%2 == 0 {
			med = (mhz[len(mhz)/2-1] + mhz[len(mhz)/2]) / 2
		}
		median[depth] = med
	}
	var out map[string][]clockOutlier
	for i := range m.Candidates {
		c := &m.Candidates[i]
		for _, d := range pick(c) {
			med, ok := median[d.Depth]
			if !ok || d.GPUMHz == 0 {
				continue
			}
			if off := float64(d.GPUMHz-med) / float64(med); off > clockTolerance || off < -clockTolerance {
				if out == nil {
					out = map[string][]clockOutlier{}
				}
				out[c.Name] = append(out[c.Name], clockOutlier{d.Depth, d.GPUMHz, med})
			}
		}
	}
	return out
}

// clockNote describes one candidate's outlier rows.
func clockNote(rows []clockOutlier) string {
	var depths []string
	lo, hi := rows[0], rows[0]
	pct := func(r clockOutlier) float64 { return 100 * float64(r.MHz-r.Median) / float64(r.Median) }
	for _, r := range rows {
		depths = append(depths, depthLabel(r.Depth))
		if r.MHz < lo.MHz {
			lo = r
		}
		if r.MHz > hi.MHz {
			hi = r
		}
	}
	mhz, off := fmt.Sprintf("%d MHz", lo.MHz), fmt.Sprintf("%+.0f%%", pct(lo))
	if hi.MHz != lo.MHz {
		mhz = fmt.Sprintf("%d-%d MHz", lo.MHz, hi.MHz)
		off = fmt.Sprintf("%+.0f%% to %+.0f%%", pct(lo), pct(hi))
	}
	return fmt.Sprintf("%s measured at %s, %s from the other candidates at the same depth: a different power state (a firmware boost, or a throttle; see -gpu-warm), so its tg may not compare with theirs",
		strings.Join(depths, ", "), mhz, off)
}

// clockWarning is the one-line version for the end of a run (one per phase
// that has outliers), or "".
func clockWarning(m *RunManifest) string {
	var lines []string
	if w := phaseClockWarning(m, "tier-1", func(c *CandidateResult) []DepthResult { return c.T1 }); w != "" {
		lines = append(lines, w)
	}
	if w := phaseClockWarning(m, "tier-2", func(c *CandidateResult) []DepthResult { return c.T2 }); w != "" {
		lines = append(lines, w)
	}
	return strings.Join(lines, "\n")
}

func phaseClockWarning(m *RunManifest, phase string, pick func(*CandidateResult) []DepthResult) string {
	by := phaseClockOutliers(m, pick)
	if len(by) == 0 {
		return ""
	}
	rows := 0
	var names []string
	for _, c := range m.Candidates {
		if r := by[c.Name]; len(r) > 0 {
			rows += len(r)
			names = append(names, c.Name)
		}
	}
	return fmt.Sprintf("warning: %d %s row(s) (%s) were measured at a shader clock more than %.0f%% from the other candidates at the same depth, so their tg may not compare with the rest; see the notes under the %s table, and the README on the GPU's power budget (-gpu-warm)",
		rows, phase, strings.Join(names, ", "), 100*clockTolerance, phase)
}
