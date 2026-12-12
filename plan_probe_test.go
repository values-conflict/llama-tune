package main

import (
	"strings"
	"testing"
)

func TestCmdPlanPicksUbatchAndCtxFromLoadProbes(t *testing.T) {
	// weights 16000 MiB in a 20000 MiB budget leaves 4000 MiB for kv + compute.
	// The fake's compute buffer is ~0.0976 MiB per ctx token at ubatch 512, so
	// ctx 65536 cannot be held by any probed ubatch (256 gets to ~64.9k).
	t.Setenv("FAKE_BUFFERS", "1")
	out, err := planOutput(t, "-mem", "20000", "-ctx", "65536")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"# load probes (real loads, kv q4_0, flash-attn on): weights 16000 MiB",
		"#   ubatch 512   compute 200 + 0.0976*ctx",
		"ubatch 1024: 17408", "ubatch 512: 34816", "ubatch 256: 64512", // the frontier
		"# baseline: no ubatch holds ctx 65536 here; ubatch 512 holds 34816",
		"ctx-size = 34816",  // cut to what the default ubatch holds
		"ubatch-size = 512", // not the old hardcoded 1024
	} {
		if !strings.Contains(out, want) {
			t.Errorf("plan output lacks %q\n%s", want, out)
		}
	}
	if strings.Contains(out, "ubatch-size = 1024\n") {
		t.Error("the baseline must not keep the hardcoded ubatch 1024")
	}

	// the tier-1 ladder is the probed sizes other than the baseline's, and a size
	// whose llama-bench context does not fit is reported instead of emitted
	// (Inkling-2's ubatch 2048 was OOM-killed mid-bench)
	if !strings.Contains(out, "[ubatch-256]") {
		t.Errorf("ubatch 256 fits at the tier-1 depths and belongs in the ladder:\n%s", out)
	}
	if strings.Contains(out, "[ubatch-1024]") || !strings.Contains(out, "# ubatch 1024: needs ~") {
		t.Errorf("ubatch 1024 needs more than the budget at tier-1 depths and must be skipped:\n%s", out)
	}
	if strings.Contains(out, "[ubatch-2048]") {
		t.Error("an unprobed ubatch size must not be offered")
	}
	// a bigger kv type that does not fit at that ctx is skipped using the real model
	if !strings.Contains(out, "# kv q8_0: needs") {
		t.Errorf("q8_0 kv should not fit at that ctx:\n%s", out)
	}
	if _, err := parseConfigString(out); err != nil {
		t.Errorf("the plan must still be a valid config: %v", err)
	}
}

func TestCmdPlanKeepsTheTargetCtxWhenSomeUbatchHoldsIt(t *testing.T) {
	t.Setenv("FAKE_BUFFERS", "1")
	out, err := planOutput(t, "-mem", "20000") // the test model's trained ctx is 8192
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"ctx-size = 8192", "ubatch-size = 1024", "ubatch 1024 is the largest that holds the full ctx 8192", "[ubatch-256]", "[ubatch-512]"} {
		if !strings.Contains(out, want) {
			t.Errorf("plan output lacks %q\n%s", want, out)
		}
	}
}

func TestCmdPlanNoLoadProbeLoadsNothing(t *testing.T) {
	t.Setenv("FAKE_BUFFERS", "1")
	bin, log := fakeBin(t)
	model := newTestModel(t)
	var err error
	out := captureStdout(t, func() {
		err = cmdPlan([]string{"-hf", model, "-llama-bin", bin, "-os-reserve", "0", "-margin", "0", "-no-load-probe"})
	})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(fakeLogLines(t, log, "serve ")); n != 0 {
		t.Errorf("-no-load-probe started %d servers", n)
	}
	if strings.Contains(out, "# load probes") || !strings.Contains(out, "ubatch-size = 1024") || !strings.Contains(out, "[ubatch-2048]") {
		t.Errorf("without probes the old behavior applies:\n%s", out)
	}
}

func TestCmdPlanFallsBackWhenProbesFailOrCannotBeRead(t *testing.T) {
	// llama refuses every probe load: say so, and use the fit-params projection
	t.Setenv("FAKE_BUFFERS", "1")
	t.Setenv("FAKE_MEM_LIMIT", "10000")
	out, err := planOutput(t, "-mem", "20000")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "# load probe: ubatch 256 at ctx 2048 did not load") || !strings.Contains(out, "ubatch-size = 1024") {
		t.Errorf("failed probes:\n%s", out)
	}

	// the server comes up but its log has no buffer sizes: also a fallback, not a model of zeros
	t.Setenv("FAKE_BUFFERS", "")
	t.Setenv("FAKE_MEM_LIMIT", "")
	out, err = planOutput(t, "-mem", "20000")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "no buffer sizes") || !strings.Contains(out, "ubatch-size = 1024") || strings.Contains(out, "# load probes (real loads") {
		t.Errorf("unreadable logs:\n%s", out)
	}
}

func TestCmdPlanRejectsABadProbeList(t *testing.T) {
	if _, err := planOutput(t, "-probe-ubs", "256,lots"); err == nil || !strings.Contains(err.Error(), "-probe-ubs") {
		t.Errorf("err = %v", err)
	}
}
