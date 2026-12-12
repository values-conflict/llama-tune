package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// State kept between runs, one entry per machine (Hardware.Key).  What a run
// learns about its machine's power budget is worth keeping: the GPU warm-up
// can only tell the sustained level from a boost plateau by watching power
// fall, so a sweep started on a machine that is already at the sustained level
// (the one before it just ended) would wait out the whole 8 minute cap.
// Knowing where this machine settles last time lets it stop in under a minute.
//
// It is a cache, never an input to a result: every failure to read or write
// it is a note and the sweep carries on as if it were empty.

// stateDir is where the file lives; "" turns persistence off.  A variable so
// tests never touch the developer's home.
var stateDir = defaultStateDir

// defaultStateDir is $LLAMA_TUNE_STATE, else <user cache dir>/llama-tune.
func defaultStateDir() string {
	if d := os.Getenv("LLAMA_TUNE_STATE"); d != "" {
		return d
	}
	c, err := os.UserCacheDir()
	if err != nil {
		return ""
	}
	return filepath.Join(c, "llama-tune")
}

const stateVersion = 1

// machineState is what is known about one machine.
type machineState struct {
	Hardware *Hardware    `json:"hardware"`
	Power    *PowerBudget `json:"power_budget,omitempty"`
	Updated  string       `json:"updated"`
}

type stateFile struct {
	Version  int                      `json:"version"`
	Machines map[string]*machineState `json:"machines"`
}

func statePath() string {
	d := stateDir()
	if d == "" {
		return ""
	}
	return filepath.Join(d, "state.json")
}

// loadState reads the file; a missing one is empty, a damaged one is an error
// (with an empty state) so the caller can say so instead of silently starting over.
func loadState() (*stateFile, error) {
	sf := &stateFile{Version: stateVersion, Machines: map[string]*machineState{}}
	p := statePath()
	if p == "" {
		return sf, nil
	}
	b, err := os.ReadFile(p)
	if errors.Is(err, os.ErrNotExist) {
		return sf, nil
	}
	if err != nil {
		return sf, err
	}
	var got stateFile
	if err := json.Unmarshal(b, &got); err != nil {
		return sf, fmt.Errorf("%s: %w", p, err)
	}
	if got.Version != stateVersion {
		return sf, fmt.Errorf("%s: version %d, this build reads %d", p, got.Version, stateVersion)
	}
	if got.Machines != nil {
		sf.Machines = got.Machines
	}
	return sf, nil
}

// readMachine returns what is stored for a machine, nil when nothing is.
func readMachine(key string) *machineState {
	if key == "" {
		return nil
	}
	sf, _ := loadState()
	return sf.Machines[key]
}

// updateMachine changes one machine's entry and writes the file back.  It
// reads the file again first, so two sweeps on different machines sharing a
// cache directory do not erase each other's entries.
func updateMachine(hw *Hardware, fn func(*machineState)) error {
	key := hw.Key()
	p := statePath()
	if key == "" || p == "" {
		return nil
	}
	sf, err := loadState()
	if err != nil {
		// only a cache, so it is replaced, but not without saying so
		fmt.Printf("note: replacing the unreadable state file: %v\n", err)
	}
	ms := sf.Machines[key]
	if ms == nil {
		ms = &machineState{}
		sf.Machines[key] = ms
	}
	// the hardware entry never carries a budget of its own: ms.Power is it
	hwCopy := *hw
	hwCopy.Power = nil
	ms.Hardware = &hwCopy
	fn(ms)
	ms.Updated = time.Now().UTC().Format(time.RFC3339)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(sf, "", "  ")
	if err != nil {
		return err
	}
	return writeFileAtomic(p, append(b, '\n'), 0o644)
}
