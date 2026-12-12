package main

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"
)

// Why a sweep warms the GPU before measuring: on an APU the firmware gives a
// load a boost allowance, then drops to a lower sustained power limit.  On
// the HX 370 that is 45 W for 2-4 minutes, then 28 W, and the clock follows
// it (2400-2640 MHz, then 1630-1880), which moves tg and pp by ~15% on the
// same config.  The allowance earns itself back while the GPU idles, about a
// second of boost per second of idle (30 s idle -> ~45 s of boost, 120 s ->
// ~100 s), and a candidate restart is an idle gap, so a single warm-up at the
// start of the sweep is not enough: every server start and every llama bench
// start is warmed, and the measurements that follow all run in the sustained
// state, which is also what a long prefill or an agent session really gets.
//
// The warm-up runs real load and watches the package power.  Its end is
// "power has dropped from its peak and stopped moving", or, once an earlier
// warm-up has shown where this machine settles, "power is steady at that
// level".  Hardware with no boost never drops, so a first warm-up runs to its
// cap and tells every later one where to stop.

// warmWindow is how long power must hold steady to count as settled.
var warmWindow = 30 * time.Second

// warmMin is the least a warm-up runs: the window plus time for the load to
// actually reach the GPU (a llama bench loads the model first).
var warmMin = 45 * time.Second

// warmAuto is the cap when -gpu-warm is auto.  The longest warm-up seen took
// 4m26s (a ~3.5 minute boost plus the model load); a boost that outlasted the
// cap would be mistaken for the sustained level and learned as such, so the
// cap has to leave generous room.  It costs nothing when the drop is seen.
const warmAuto = 8 * time.Minute

// settler decides from successive power readings (watts, one per gpuPoll)
// whether the GPU has left its boost and settled.
type settler struct {
	win     []float64
	all     []float64 // every reading, for working out the peak and the boost afterwards
	n       int
	peak    float64
	learned float64 // where an earlier warm-up settled, 0 when unknown
}

func newSettler(learned float64) *settler {
	n := int(warmWindow / gpuPoll)
	if n < 3 {
		n = 3
	}
	return &settler{n: n, learned: learned}
}

// add takes one reading and reports whether the GPU has settled.
func (s *settler) add(w float64) bool {
	if w > s.peak {
		s.peak = w
	}
	s.all = append(s.all, w)
	s.win = append(s.win, w)
	if len(s.win) > s.n {
		s.win = s.win[1:]
	}
	if len(s.win) < s.n {
		return false
	}
	lo, hi, sum := s.win[0], s.win[0], 0.0
	for _, v := range s.win {
		sum += v
		if v < lo {
			lo = v
		}
		if v > hi {
			hi = v
		}
	}
	mean := sum / float64(len(s.win))
	if hi-lo > 0.10*mean {
		return false // still moving
	}
	if s.learned > 0 {
		d := mean - s.learned
		if d < 0 {
			d = -d
		}
		return d <= 0.12*s.learned
	}
	return mean <= 0.8*s.peak // steady and well below where it peaked
}

// level is the power the window is holding, 0 until it is full.
func (s *settler) level() float64 {
	if len(s.win) < s.n {
		return 0
	}
	sum := 0.0
	for _, v := range s.win {
		sum += v
	}
	return sum / float64(len(s.win))
}

// tenthW rounds to 0.1 W: a budget is kept in files people read.
func tenthW(w float64) float64 { return math.Round(w*10) / 10 }

// peakAndBoost reads a whole power trace after the fact: the peak, and how long
// the power stayed up near it (from first within 10% of it to first below 80%
// of it).  Zero boost means the power never fell.
func peakAndBoost(ws []float64, poll time.Duration) (peak float64, boost time.Duration) {
	for _, w := range ws {
		if w > peak {
			peak = w
		}
	}
	start := -1
	for i, w := range ws {
		if w >= 0.9*peak {
			start = i
			break
		}
	}
	if start < 0 {
		return peak, 0
	}
	for i := start; i < len(ws); i++ {
		if ws[i] < 0.8*peak {
			return peak, time.Duration(i-start) * poll
		}
	}
	return peak, 0
}

// gpuWarm is a sweep's warm-up policy and what it has learned so far.  A nil
// *gpuWarm is a no-op, so callers need no checks.
type gpuWarm struct {
	Max     time.Duration // cap per warm-up
	learned float64       // sustained power seen by an earlier warm-up (W)

	// what is known about the machine's power budget (see hardware.go):
	fromState  *PowerBudget // loaded from the state file at the start
	stateLevel bool         // learned is still the state file's number, not one measured this run
	Observed   *PowerBudget // measured this run, only when the power was seen falling from a peak
	Stale      bool         // the state file's level was wrong: the power never settled at it
}

// budget is the power budget to record for the run: what was measured, else
// what the state file said (unless it proved wrong), else prev.
func (w *gpuWarm) budget(prev *PowerBudget) *PowerBudget {
	switch {
	case w == nil:
		return prev
	case w.Observed != nil:
		b := *w.Observed
		return &b
	case w.fromState != nil && !w.Stale:
		b := *w.fromState
		b.From = "state file"
		return &b
	}
	return prev
}

// useState seeds the warm-up with the sustained level an earlier process
// measured on this machine, so it can stop at that level instead of waiting
// to see a drop.
func (w *gpuWarm) useState(p *PowerBudget) {
	if w == nil || w.Max <= 0 || p == nil || p.SustainedW <= 0 {
		return
	}
	w.learned, w.stateLevel, w.fromState = p.SustainedW, true, p
}

// parseWarm reads -gpu-warm: "auto" (on where the GPU reports power, off
// elsewhere), "off"/"0", or a cap such as 5m.
func parseWarm(s string) (time.Duration, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "auto":
		if readGPU().PowerW > 0 {
			return warmAuto, nil
		}
		return 0, nil
	case "off", "0", "none":
		return 0, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil || d < 0 {
		return 0, fmt.Errorf("-gpu-warm: want auto, off, or a cap like 5m: %q", s)
	}
	return d, nil
}

// run puts load on the GPU until its power settles (or the cap, or ctx is
// done), then stops the load.  load runs until its stop context is
// cancelled; returning early (an error) ends the warm-up and the sweep goes
// on without it, since the measurement that follows will report a real
// problem better than the warm-up would.
func (w *gpuWarm) run(ctx context.Context, name string, load func(stop context.Context) error) {
	if w == nil || w.Max <= 0 || readGPU().PowerW == 0 {
		return // off, or this hardware does not say what it draws
	}
	stop, cancel := context.WithCancel(ctx)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- load(stop) }()

	usedState := w.stateLevel
	s := newSettler(w.learned)
	start := time.Now()
	tick := time.NewTicker(gpuPoll)
	defer tick.Stop()
	why := ""
	var loadErr error
loop:
	for {
		select {
		case <-ctx.Done():
			why = "interrupted"
			break loop
		case err := <-done:
			loadErr, why = err, "load ended"
			done = nil
			break loop
		case <-tick.C:
			g := readGPU()
			if g.PowerW == 0 {
				continue
			}
			settled := s.add(g.PowerW)
			if time.Since(start) < warmMin {
				continue
			}
			if settled {
				why = "settled"
				break loop
			}
			if time.Since(start) >= w.Max {
				why = "capped"
				break loop
			}
		}
	}
	cancel()
	if done != nil {
		<-done
	}
	took := time.Since(start).Round(time.Second)
	switch why {
	case "settled":
		w.learned = s.level()
		w.stateLevel = false
		// only a trace that fell from a peak says anything about the boost; one
		// that was already flat at the level an earlier run found adds nothing
		if peak, boost := peakAndBoost(s.all, gpuPoll); boost > 0 && w.learned <= 0.8*peak {
			w.Observed = &PowerBudget{PeakW: tenthW(peak), SustainedW: tenthW(w.learned), BoostSeconds: int(boost.Round(time.Second) / time.Second),
				Seen: time.Now().UTC().Format(time.RFC3339), From: "measured"}
		}
		fmt.Printf("  [%s] GPU warm-up: peak %.0f W, settled at %.0f W after %s\n", name, s.peak, w.learned, took)
	case "capped":
		// no drop in the time allowed: no boost here, or a longer one than
		// the cap.  Remember where it sat so later warm-ups stop quickly.
		if l := s.level(); l > 0 {
			w.learned = l
		}
		if usedState {
			// the level on file never showed up: the machine's budget has changed
			w.Stale = true
			fmt.Printf("  [%s] GPU warm-up: the sustained level on file (%.0f W) was not reached; discarding it\n", name, w.fromState.SustainedW)
		}
		w.stateLevel = false
		fmt.Printf("  [%s] GPU warm-up: still at %.0f W after %s (peak %.0f W), no drop seen; stopping there\n",
			name, s.level(), took, s.peak)
	case "load ended":
		if loadErr != nil {
			fmt.Printf("  [%s] GPU warm-up: load failed after %s (%v); continuing without it\n", name, took, loadErr)
		}
	}
}
