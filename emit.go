package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
)

// rankEntry is one candidate that took part in a ranking.
type rankEntry struct {
	Cand  *Candidate
	Flags map[string]string
	Row   DepthResult
	Value float64 // the ranked metric
}

// ranking is the outcome of rankRun.
type ranking struct {
	Winner   *rankEntry
	Phase    string   // "t1" or "t2": the only phase whose numbers were compared
	Depth    int      // the one depth every ranked candidate was compared at
	Ranked   int      // how many candidates took part
	Excluded []string // candidates with rows in the phase but none at Depth
	Deepest  int      // the deepest depth any candidate measured in the phase
}

func phaseRows(cr *CandidateResult, phase string) []DepthResult {
	rows := cr.T2
	if phase == "t1" {
		rows = cr.T1
	}
	var out []DepthResult
	for _, r := range rows {
		if rowValid(r) {
			out = append(out, r)
		}
	}
	return out
}

// rankRun picks the best candidate of a run by metric ("tg" or "pp").
//
// Numbers are only ever compared like for like: within one phase (tier-1
// llama-bench and tier-2 server numbers measure different things, and tg
// falls off with depth, so a candidate that was only measured at shallow
// depth would beat everything measured deep) and at one depth. With
// depth == 0 that depth is the deepest one every candidate with results in
// the phase has measured; with an explicit depth, candidates lacking a row
// at exactly that depth are excluded and reported. phase == "" means tier 2
// when any candidate has tier-2 rows, else tier 1. only != "" restricts the
// ranking to that one candidate (-candidate).
//
// Candidates of the config that the run never reached have no result and
// are skipped, as are candidates with no valid rows.
func rankRun(m *RunManifest, cfg *Config, phase string, depth int, metric, only string) (*ranking, error) {
	if metric != "tg" && metric != "pp" {
		return nil, fmt.Errorf("-metric must be tg or pp, not %q", metric)
	}
	if phase != "" && phase != "t1" && phase != "t2" {
		return nil, fmt.Errorf("-phase must be t1 or t2, not %q", phase)
	}
	if phase == "" {
		phase = "t1"
		for i := range cfg.Candidates {
			if cr := m.result(cfg.Candidates[i].Name); cr != nil && len(phaseRows(cr, "t2")) > 0 {
				phase = "t2"
				break
			}
		}
	}

	type cell struct {
		cand  *Candidate
		byDep map[int]DepthResult
	}
	var cells []cell
	for i := range cfg.Candidates {
		cand := &cfg.Candidates[i]
		if only != "" && cand.Name != only {
			continue
		}
		cr := m.result(cand.Name)
		if cr == nil {
			continue // in the config, never run (interrupted, -only, -phases)
		}
		rows := phaseRows(cr, phase)
		if len(rows) == 0 {
			continue
		}
		c := cell{cand, map[int]DepthResult{}}
		for _, r := range rows {
			c.byDep[r.Depth] = r
		}
		cells = append(cells, c)
	}
	if len(cells) == 0 {
		if only != "" {
			return nil, fmt.Errorf("candidate %q has no %s results in this run", only, phase)
		}
		return nil, fmt.Errorf("no candidates with %s results in this run", phase)
	}

	out := &ranking{Phase: phase}
	for _, c := range cells {
		for d := range c.byDep {
			if d > out.Deepest {
				out.Deepest = d
			}
		}
	}
	if depth <= 0 {
		// deepest depth shared by every candidate
		for d := range cells[0].byDep {
			shared := true
			for _, c := range cells[1:] {
				if _, ok := c.byDep[d]; !ok {
					shared = false
					break
				}
			}
			if shared && d > depth {
				depth = d
			}
		}
		if depth <= 0 {
			return nil, fmt.Errorf("the %s candidates share no measured depth; pass -depth to rank the ones that have it", phase)
		}
	}
	out.Depth = depth

	for _, c := range cells {
		row, ok := c.byDep[depth]
		if !ok {
			out.Excluded = append(out.Excluded, c.cand.Name)
			continue
		}
		v := row.TG
		if metric == "pp" {
			v = row.PP
		}
		out.Ranked++
		if out.Winner == nil || v > out.Winner.Value {
			flags := cfg.resolved(c.cand, 0)
			out.Winner = &rankEntry{Cand: c.cand, Flags: flags, Row: row, Value: v}
		}
	}
	if out.Winner == nil {
		return nil, fmt.Errorf("no %s candidate has a row at depth %d", phase, depth)
	}
	return out, nil
}

// cmdEmit prints the winning candidate of a run as a models.ini section in
// the router's config format, ready to paste.
func cmdEmit(args []string) error {
	err := runEmit(args, os.Stdout, os.Stderr)
	if errors.Is(err, flag.ErrHelp) {
		return nil // usage was printed
	}
	return err
}

func runEmit(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("emit", flag.ContinueOnError)
	fs.SetOutput(stderr)
	run := fs.String("run", "", "run directory (required)")
	depth := fs.Int("depth", 0, "context depth to rank at (default: the deepest depth every candidate measured)")
	metric := fs.String("metric", "tg", "tg or pp")
	phase := fs.String("phase", "", "t1 or t2: which phase's numbers to rank (default: t2 when present)")
	candName := fs.String("candidate", "", "force a candidate instead of picking the winner")
	section := fs.String("section", "", "section name (default: the model ref)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *run == "" {
		return fmt.Errorf("-run is required")
	}
	m, err := loadRun(*run)
	if err != nil {
		return err
	}
	cfg, err := parseConfigString(m.ConfigText)
	if err != nil {
		return err
	}

	rk, err := rankRun(m, cfg, *phase, *depth, *metric, *candName)
	if err != nil {
		return err
	}
	best := rk.Winner
	resolveAutoSpec(best.Flags, m.ModelInfo != nil && m.ModelInfo.MTP)

	name := *section
	if name == "" {
		name = m.Model
	}
	fmt.Fprintf(stdout, "[%s]\n", name)
	seen := map[string]bool{}
	printKey := func(k, v string) {
		if seen[k] {
			return
		}
		seen[k] = true
		fmt.Fprintf(stdout, "%s = %s\n", k, v)
	}
	// The section name is only a name (-section renames it), so say which model
	// the block is for, the way the router's own examples do.
	model := cfg.Model
	if model == "" {
		model = m.Model
	}
	if isHFRef(model) {
		printKey("hf", model)
	} else if model != "" {
		printKey("model", model)
	}
	// A speculator's tuning only configures it when its type is in spec-type: a
	// candidate that turned speculation off, or swapped one speculator for
	// another, inherits keys from the baseline that configure nothing and read
	// as if they did.
	emitKey := func(k string) {
		if specKeyUnused(k, best.Flags["spec-type"]) {
			return
		}
		printKey(k, best.Flags[k])
	}
	for _, k := range cfg.DefaultKeys {
		emitKey(k)
	}
	// keys from the inherit chain (parents first), skipping defaults
	for _, k := range chainFlagKeys(cfg, best.Cand) {
		if _, ok := cfg.Defaults[k]; !ok {
			emitKey(k)
		}
	}

	// say what was compared, so a surprising winner can be second-guessed
	phaseName := map[string]string{"t1": "tier1", "t2": "tier2"}[rk.Phase]
	fmt.Fprintf(stderr, "\nranked %d candidate(s) by %s at depth %d (%s)", rk.Ranked, *metric, rk.Depth, phaseName)
	if len(rk.Excluded) > 0 {
		sort.Strings(rk.Excluded)
		fmt.Fprintf(stderr, "; no row at that depth: %s", strings.Join(rk.Excluded, ", "))
	}
	if rk.Deepest > rk.Depth {
		// typical after `run -screen`: only the finalists were measured deep
		fmt.Fprintf(stderr, "\nnote: some candidates were measured down to depth %d; rank those with -depth %d", rk.Deepest, rk.Deepest)
	}
	// rank by -metric, but show both axes: the pp/tg winner can differ
	fmt.Fprintf(stderr, "\nwinner by %s: %s (tg %.2f, pp %.1f t/s at depth %d, from %s)\n",
		*metric, best.Cand.Name, best.Row.TG, best.Row.PP, rk.Depth, *run)
	return nil
}

// chainFlagKeys returns the candidate's flags (parents first) in order.
func chainFlagKeys(cfg *Config, cand *Candidate) []string {
	seen := map[string]bool{}
	var out []string
	var walk func(c *Candidate, d int)
	walk = func(c *Candidate, d int) {
		if d > 8 {
			return
		}
		if c.Inherit != "" {
			for i := range cfg.Candidates {
				if cfg.Candidates[i].Name == c.Inherit {
					walk(&cfg.Candidates[i], d+1)
					break
				}
			}
		}
		for _, k := range c.FlagKeys {
			if !seen[k] {
				seen[k] = true
				out = append(out, k)
			}
		}
	}
	walk(cand, 0)
	return out
}

// specKeyUnused reports whether a speculator's tuning flag configures nothing
// under specType (the comma-separated --spec-type).  Only the tuning of a
// speculator that is known and absent counts; every other key, and every
// spec-type this does not recognise, is kept.
func specKeyUnused(key, specType string) bool {
	if specType == "" || specType == "auto" {
		return false // not settled: leave the config as written
	}
	var types []string
	for _, t := range strings.Split(specType, ",") {
		types = append(types, strings.TrimSpace(t))
	}
	has := func(match func(string) bool) bool {
		for _, t := range types {
			if match(t) {
				return true
			}
		}
		return false
	}
	switch {
	case strings.HasPrefix(key, "spec-draft-"):
		return !has(func(t string) bool { return strings.HasPrefix(t, "draft") })
	case strings.HasPrefix(key, "spec-ngram-mod-"):
		return !has(func(t string) bool { return t == "ngram-mod" })
	case strings.HasPrefix(key, "spec-ngram-simple-"):
		return !has(func(t string) bool { return t == "ngram-simple" })
	case strings.HasPrefix(key, "spec-ngram-map-"):
		return !has(func(t string) bool { return strings.HasPrefix(t, "ngram-map") })
	}
	return false
}
