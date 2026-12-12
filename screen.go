package main

import (
	"fmt"
	"sort"
	"strings"
)

// Screening exists because the cost of a tier-2 sweep is almost all prefill
// at the deepest depths: on Qwen3.8-27B one candidate takes 4.7 h, of which
// the 262144 depth alone is 3.0 h (64%) and the top two depths 86%. Most
// candidates are one-knob variants that a shallow measurement can already
// rank, so every candidate is measured up to -screen depth, and only the
// ones predicted to lead at the deepest depth are taken further.
//
// The prediction rests on a measured regularity: attention cost is linear in
// context, so time per token (1/rate) is a line in depth. On Qwen, 1/tg over
// seven depths from 4k to 262k fits within 1.5% everywhere; a line through the
// four depths up to 32k predicts 65k within 0.7%, 131k within 0.3% and 262k
// within 2.6% (slightly optimistic: attention gets a little worse than linear).

// depthFit is time per token as a line in depth: 1/rate = A + B*depth.
type depthFit struct{ A, B float64 }

// fitDepth least-squares fits 1/rate against depth. Rows with a zero rate
// (failed measurements) are ignored. The slope is clamped at zero: a rate
// that rises with depth is noise, and a candidate must never be predicted to
// get faster deeper. Needs at least two distinct depths.
func fitDepth(depths []int, rates []float64) (depthFit, bool) {
	var n, sx, sy, sxx, sxy float64
	distinct := map[int]bool{}
	for i, d := range depths {
		if rates[i] <= 0 {
			continue
		}
		x, y := float64(d), 1/rates[i]
		n++
		sx, sy, sxx, sxy = sx+x, sy+y, sxx+x*x, sxy+x*y
		distinct[d] = true
	}
	if len(distinct) < 2 {
		return depthFit{}, false
	}
	den := n*sxx - sx*sx
	if den == 0 {
		return depthFit{}, false
	}
	b := (n*sxy - sx*sy) / den
	a := (sy - b*sx) / n
	if b < 0 {
		b, a = 0, sy/n
	}
	return depthFit{A: a, B: b}, true
}

// Rate predicts the rate (tokens/s) at a depth; 0 when the line is not
// meaningful there.
func (f depthFit) Rate(depth int) float64 {
	t := f.A + f.B*float64(depth)
	if t <= 0 {
		return 0
	}
	return 1 / t
}

// effectiveT2Depths is the tier-2 depth list a candidate is configured for.
func effectiveT2Depths(cfg *Config, c *Candidate) []int {
	if len(c.DepthOverride) > 0 {
		return c.DepthOverride
	}
	return cfg.T2.Depths
}

// depthsUpTo keeps the depths <= limit (limit <= 0 keeps all).
func depthsUpTo(depths []int, limit int) []int {
	if limit <= 0 {
		return depths
	}
	var out []int
	for _, d := range depths {
		if d <= limit {
			out = append(out, d)
		}
	}
	return out
}

// predictTG returns a candidate's tg at the target depth and how it got it:
// "measured" when it has a valid row there, "fitted" from a line through its
// rows, or "flat" from a single row (no slope to extrapolate).  off holds the
// depths whose row was measured at an off clock (see clockOutliers).
func predictTG(cr *CandidateResult, target int, off map[int]bool) (v float64, how string, ok bool) {
	var depths, keptDepths []int
	var rates, keptRates []float64
	for _, r := range cr.T2 {
		if !rowValid(r) {
			continue
		}
		if r.Depth == target {
			return r.TG, "measured", true
		}
		depths, rates = append(depths, r.Depth), append(rates, r.TG)
		if !off[r.Depth] {
			keptDepths, keptRates = append(keptDepths, r.Depth), append(keptRates, r.TG)
		}
	}
	// a row measured in another power state is not on this candidate's line, so
	// it is left out of the fit, unless that leaves too little to fit
	if len(keptDepths) >= 2 {
		depths, rates = keptDepths, keptRates
	}
	if f, ok := fitDepth(depths, rates); ok {
		if v := f.Rate(target); v > 0 {
			return v, "fitted", true
		}
		return 0, "", false
	}
	if len(rates) > 0 {
		return rates[len(rates)-1], "flat", true
	}
	return 0, "", false
}

// leftOut is the depths predictTG left out of the fit of cr: the off-clock rows,
// when there were enough others to fit without them.
func leftOut(cr *CandidateResult, off map[int]bool) []int {
	var kept, dropped []int
	seen := map[int]bool{}
	for _, r := range cr.T2 {
		if !rowValid(r) || seen[r.Depth] {
			continue
		}
		seen[r.Depth] = true
		if off[r.Depth] {
			dropped = append(dropped, r.Depth)
		} else {
			kept = append(kept, r.Depth)
		}
	}
	if len(kept) < 2 {
		return nil
	}
	return dropped
}

// screening is the outcome of promoteSet.
type screening struct {
	Target    int                // the deepest depth any candidate is configured for
	Promoted  []string           // taken beyond the screen depth, in config order
	Predicted map[string]float64 // tg at Target for every candidate that had data
	How       map[string]string  // measured / fitted / flat
	Notes     map[string]string  // why each screened-out candidate stays shallow
	Always    map[string]string  // candidates taken deeper without a prediction, and why
	LeftOut   map[string][]int   // depths left out of a candidate's fit: measured at an off clock
}

// promoteSet decides which of cands go beyond the screen depth. Candidates
// are ranked by predicted tg at the deepest configured depth; those within
// margin of the best are promoted, at most maxN of them. Also promoted: the
// config's first candidate (the reference everything is compared with) and
// any candidate that already has rows beyond the screen depth (an earlier
// run promoted it; resuming must not strand it half-measured). Candidates
// with no valid data (a failed load) are never promoted.  Candidates using
// n-gram speculation are always promoted and never ranked (historyDependent).
func promoteSet(m *RunManifest, cfg *Config, cands []*Candidate, screen, maxN int, margin float64) screening {
	s := screening{Predicted: map[string]float64{}, How: map[string]string{}, Notes: map[string]string{}, Always: map[string]string{}, LeftOut: map[string][]int{}}
	offClock := clockOutliers(m)
	var deep []*Candidate
	for _, c := range cands {
		wants := effectiveT2Depths(cfg, c)
		for _, d := range wants {
			if d > s.Target {
				s.Target = d
			}
		}
		if len(depthsUpTo(wants, screen)) < len(wants) {
			deep = append(deep, c)
		}
	}
	type scored struct {
		c *Candidate
		v float64
	}
	var ranked []scored
	for _, c := range deep {
		cr := m.result(c.Name)
		if cr == nil || cr.T2Skip != "" {
			continue
		}
		if historyDependent(m, cfg, c) {
			// not a function of depth, so a line through its shallow rows says
			// nothing about its deep rate (see historyDependent); with no
			// valid row at all (a failed load) it is not promoted either
			for _, r := range cr.T2 {
				if rowValid(r) {
					s.Always[c.Name] = "speculative acceptance depends on request history, so its tg is not extrapolated"
					break
				}
			}
			continue
		}
		off := map[int]bool{}
		for _, o := range offClock[c.Name] {
			off[o.Depth] = true
		}
		if v, how, ok := predictTG(cr, s.Target, off); ok {
			if how == "fitted" {
				if l := leftOut(cr, off); len(l) > 0 {
					s.LeftOut[c.Name] = l
				}
			}
			s.Predicted[c.Name], s.How[c.Name] = v, how
			ranked = append(ranked, scored{c, v})
		}
	}
	sort.SliceStable(ranked, func(i, j int) bool { return ranked[i].v > ranked[j].v })

	promoted := map[string]bool{}
	if len(ranked) > 0 {
		best := ranked[0].v
		for _, r := range ranked {
			if len(promoted) < maxN && r.v >= best*(1-margin) {
				promoted[r.c.Name] = true
			}
		}
		for _, c := range deep {
			if _, has := s.Predicted[c.Name]; has && len(cfg.Candidates) > 0 && c.Name == cfg.Candidates[0].Name {
				promoted[c.Name] = true
			}
		}
		for _, c := range deep {
			if cr := m.result(c.Name); cr != nil {
				for _, r := range cr.T2 {
					if r.Depth > screen && rowValid(r) {
						promoted[c.Name] = true
					}
				}
			}
		}
		for _, r := range ranked {
			if !promoted[r.c.Name] {
				s.Notes[r.c.Name] = fmt.Sprintf("not measured beyond depth %d: predicted tg %.2f t/s at depth %d (%s) vs %.2f for the best",
					screen, r.v, s.Target, s.How[r.c.Name], best)
			}
		}
	}
	// added after the ranked ones are chosen, so they do not use up -promote:
	// nothing ranks them, and leaving one out could drop the real leader
	for name := range s.Always {
		promoted[name] = true
	}
	for _, c := range deep {
		if promoted[c.Name] {
			s.Promoted = append(s.Promoted, c.Name)
		}
	}
	return s
}

// historyDependent reports whether the candidate's tg is not a smooth
// function of depth, so extrapolating it is meaningless.  That is n-gram
// speculation.  With the first prompt (one sentence repeated) the cause was
// ngram-mod's table of tokens shared across requests: the same 8k prompt
// drafted 35 tokens (12 accepted) on a fresh server, 53 (1 accepted) after an
// earlier request, and 58 (all accepted, 3.6x the speed) the second time it
// was sent.  On Inkling-2 the fit predicted 3.80 t/s at 65k for a candidate
// that then measured 9.43, with acceptance 0.59, 0.02, 0.15, 0.60 across the
// shallow depths.  The generated prompt (promptgen.go) removed that leak, but
// not the dependence on content: how much of the file the model reproduces
// depends on which functions it writes (four 4k files accepted 16%, 38%, 18%
// and 24%), so it still is not a curve in depth.  Model-based speculation
// (draft-mtp) does not have this problem.
func historyDependent(m *RunManifest, cfg *Config, c *Candidate) bool {
	f := cfg.resolved(c, 0)
	if f == nil {
		return false
	}
	st := f["spec-type"]
	if st == "auto" {
		// auto is the draft model where there is one, ngram otherwise
		st = "ngram-mod"
		if m.ModelInfo != nil && m.ModelInfo.MTP {
			st = "draft-mtp"
		}
	}
	return strings.Contains(st, "ngram")
}

// measuredTG is a candidate's valid tier-2 tg at exactly this depth.
func measuredTG(cr *CandidateResult, depth int) (float64, bool) {
	if cr == nil {
		return 0, false
	}
	for _, r := range cr.T2 {
		if r.Depth == depth && rowValid(r) {
			return r.TG, true
		}
	}
	return 0, false
}

// checkScreening runs after the promoted candidates were measured at the
// target depth. It returns one line per promoted candidate comparing what was
// predicted with what was measured (the prediction is a fit extrapolated far
// past its data, and on Inkling-2 a two-point fit was 44% optimistic), and
// rewrites the notes of the candidates that stayed shallow so they quote what
// the leader really measured, not what was predicted for it. A candidate that
// was predicted above that measured value is called out: its prediction may
// be wrong, but nothing measured says so.
func checkScreening(m *RunManifest, r screening, screen int) []string {
	var lines []string
	best, bestName := 0.0, ""
	for _, name := range r.Promoted {
		got, ok := measuredTG(m.result(name), r.Target)
		pred, had := r.Predicted[name]
		if !ok {
			continue
		}
		if had && r.How[name] != "measured" {
			lines = append(lines, fmt.Sprintf("%-24s predicted %.2f, measured %.2f t/s (%+.0f%%)", name, pred, got, 100*(got-pred)/pred))
		}
		if got > best {
			best, bestName = got, name
		}
	}
	if bestName == "" {
		return lines
	}
	for name := range r.Notes {
		cr := m.result(name)
		if cr == nil {
			continue
		}
		pred := r.Predicted[name]
		note := fmt.Sprintf("not measured beyond depth %d: predicted tg %.2f t/s at depth %d (%s); the best, %s, measured %.2f",
			screen, pred, r.Target, r.How[name], bestName, best)
		if pred > best {
			note += " - predicted above that, so it may lead: raise -promote or re-run with it in -only to measure it"
		}
		cr.ScreenNote = note
		r.Notes[name] = note
	}
	return lines
}

// screenWarning says so when -screen leaves too few depths for the fit: the
// line through two points had a slope smaller than the clock-state noise
// between runs (~2% per 100 MHz on Inkling-2), and extrapolating it 4x was
// 44% off. The fit was validated on Qwen with four depths up to 32k.
func screenWarning(cfg *Config, cands []*Candidate, screen int) string {
	for _, c := range cands {
		wants := effectiveT2Depths(cfg, c)
		if len(depthsUpTo(wants, screen)) < len(wants) && len(depthsUpTo(wants, screen)) < 3 {
			return fmt.Sprintf("warning: -screen %d leaves %d depth(s) of %s to fit its tg curve; predictions from fewer than 3 points can be far off (2 points were 44%% optimistic on Inkling-2); use a deeper -screen or more shallow depths",
				screen, len(depthsUpTo(wants, screen)), c.Name)
		}
	}
	return ""
}
