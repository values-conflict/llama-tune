package main

import (
	"reflect"
	"strings"
	"testing"
)

const sampleConfig = `
hf = org/model:q4   # which model
ctx-size = 4096
jinja = true

[tier1]
depths = 1024, 2048
pp = 512
repeats = 3

[tier2]
depths = 4096
repeats = 2
warmup = false

[a]
threads = 4
flash-attn = true

[b]
inherit = a
threads = 8
tier1 = no
depths = 1, 2
`

func TestParseConfigBasics(t *testing.T) {
	cfg, err := parseConfigString(sampleConfig)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Model != "org/model:q4" {
		t.Errorf("model = %q", cfg.Model)
	}
	if !reflect.DeepEqual(cfg.DefaultKeys, []string{"ctx-size", "jinja"}) || cfg.Defaults["ctx-size"] != "4096" {
		t.Errorf("defaults = %v %v", cfg.DefaultKeys, cfg.Defaults)
	}
	if !reflect.DeepEqual(cfg.T1.Depths, []int{1024, 2048}) || cfg.T1.PP != 512 || cfg.T1.Repeats != 3 {
		t.Errorf("tier1 = %+v", cfg.T1)
	}
	if !reflect.DeepEqual(cfg.T2.Depths, []int{4096}) || cfg.T2.Repeats != 2 || cfg.T2.Warmup {
		t.Errorf("tier2 = %+v", cfg.T2)
	}
	if len(cfg.Candidates) != 2 {
		t.Fatalf("candidates = %d", len(cfg.Candidates))
	}
	b := cfg.Candidates[1]
	if b.Name != "b" || b.Inherit != "a" || !b.NoTier1 || b.NoTier2 || !reflect.DeepEqual(b.DepthOverride, []int{1, 2}) {
		t.Errorf("candidate b = %+v", b)
	}
	if cfg.ConfigText != sampleConfig {
		t.Error("ConfigText should hold the raw file")
	}
}

func TestResolvedInheritance(t *testing.T) {
	cfg, err := parseConfigString(sampleConfig)
	if err != nil {
		t.Fatal(err)
	}
	got := cfg.resolved(&cfg.Candidates[1], 0)
	want := map[string]string{"ctx-size": "4096", "jinja": "true", "threads": "8", "flash-attn": "true"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("resolved(b) = %v, want %v", got, want)
	}
	// the parent is untouched
	if cfg.Candidates[0].Flags["threads"] != "4" {
		t.Error("resolving a child must not mutate its parent")
	}
}

func TestParseConfigErrors(t *testing.T) {
	cases := []struct{ name, cfg, want string }{
		{"no model", "[a]\nthreads = 1\n", "no model"},
		{"no candidates", "hf = a/b\n", "no candidate"},
		{"unknown inherit", "hf = a/b\n[a]\ninherit = nope\n", `inherit = nope: no such candidate`},
		{"typo does not pass", "hf = a/b\n[baseline]\nthreads = 1\n[x]\ninherit = baselne\n", "baselne"},
		{"duplicate", "hf = a/b\n[a]\nthreads = 1\n[a]\nthreads = 2\n", "duplicate candidate section [a]"},
		{"self cycle", "hf = a/b\n[a]\ninherit = a\n", "cycle"},
		{"two-step cycle", "hf = a/b\n[a]\ninherit = b\n[b]\ninherit = a\n", "cycle"},
		{"zero repeats", "hf = a/b\n[tier2]\nrepeats = 0\n[a]\nthreads = 1\n", "repeats"},
		{"bad int", "hf = a/b\n[tier1]\npp = lots\n[a]\nthreads = 1\n", "line 3"},
		{"no equals", "hf = a/b\njust words\n[a]\nthreads = 1\n", "line 2"},
		{"unknown tier key", "hf = a/b\n[tier1]\nbogus = 1\n[a]\nthreads = 1\n", "unknown tier1 key"},
	}
	for _, c := range cases {
		_, err := parseConfigString(c.cfg)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err = %v, want it to mention %q", c.name, err, c.want)
		}
	}
}

func TestParseConfigAcceptsValidInheritChain(t *testing.T) {
	_, err := parseConfigString("hf = a/b\n[a]\nthreads = 1\n[b]\ninherit = a\n[c]\ninherit = b\n")
	if err != nil {
		t.Fatal(err)
	}
}

func TestServerArgs(t *testing.T) {
	flags := map[string]string{
		"hf":          "org/m", // consumed by the caller
		"pin-cpus":    "0-3",   // consumed by the harness
		"jinja":       "true",  // known switch
		"kv-unified":  "off",   // known switch, any bool spelling
		"mlock":       "true",  // unknown flag, literal true: a switch
		"mmap":        "false", // unknown flag, literal false: --no-
		"cache-reuse": "0",     // 0/1 stay values on unknown flags
		"flash-attn":  "true",  // valued flag: on/off
		"threads":     "4",
	}
	want := []string{
		"--cache-reuse", "0",
		"--flash-attn", "on",
		"--jinja",
		"--no-kv-unified",
		"--mlock",
		"--no-mmap",
		"--threads", "4",
	}
	for i := 0; i < 20; i++ { // map iteration order is random: output must not be
		if got := serverArgs(flags); !reflect.DeepEqual(got, want) {
			t.Fatalf("serverArgs = %v, want %v", got, want)
		}
	}
}

func TestBoolArg(t *testing.T) {
	cases := []struct {
		k, v         string
		on, isSwitch bool
	}{
		{"jinja", "yes", true, true},
		{"jinja", "0", false, true},
		{"jinja", "maybe", false, false},
		{"mlock", "TRUE", true, true},
		{"mlock", "false", false, true},
		{"mlock", "1", false, false},
		{"threads", "on", false, false},
	}
	for _, c := range cases {
		on, ok := boolArg(c.k, c.v)
		if on != c.on || ok != c.isSwitch {
			t.Errorf("boolArg(%q, %q) = %v, %v; want %v, %v", c.k, c.v, on, ok, c.on, c.isSwitch)
		}
	}
}

func TestBenchArgs(t *testing.T) {
	flags := map[string]string{
		"threads":          "4",
		"flash-attn":       "true",
		"cache-type-k":     "q4_0",
		"n-gpu-layers":     "all",
		"mlock":            "true",
		"spec-type":        "none",
		"spec-draft-n-max": "2", // inert while spec-type is none
		"ctx-size":         "4096",
		"jinja":            "true",
	}
	t1 := Tier1{Depths: []int{1024, 2048}, PP: 512, Gen: 32, Repeats: 2}
	want := []string{
		"-ctk", "q4_0", "-fa", "on", "-ngl", "9999", "-t", "4",
		"-p", "512", "-n", "32", "-d", "1024,2048", "-r", "2", "-o", "json", "--progress",
	}
	for i := 0; i < 20; i++ {
		args, unmapped := benchArgs(flags, t1)
		if !reflect.DeepEqual(args, want) {
			t.Fatalf("benchArgs = %v, want %v", args, want)
		}
		if !reflect.DeepEqual(unmapped, []string{"mlock"}) {
			t.Fatalf("unmapped = %v, want [mlock]", unmapped)
		}
	}
}

func TestPinCPUs(t *testing.T) {
	cases := []struct {
		in   string
		want []int
	}{
		{"", nil},
		{"0-3,8", []int{0, 1, 2, 3, 8}},
		{" 2 , 4-5 ", []int{2, 4, 5}},
		{"3-1", nil},
		{"x", nil},
		{"1-y", nil},
	}
	for _, c := range cases {
		if got := pinCPUs(map[string]string{"pin-cpus": c.in}); !reflect.DeepEqual(got, c.want) {
			t.Errorf("pinCPUs(%q) = %v, want %v", c.in, got, c.want)
		}
	}
	if pinCPUs(map[string]string{}) != nil {
		t.Error("no pin-cpus key must mean no pinning")
	}
}

func TestIndexInlineComment(t *testing.T) {
	cases := map[string]int{
		"a = b":                -1,
		"a = b # c":            6,
		"a = b ; c":            6,
		"a = b#c":              -1, // needs whitespace before it
		"url = http://h/#frag": -1,
		"# whole line":         -1, // handled by the caller
	}
	for in, want := range cases {
		if got := indexInlineComment(in); got != want {
			t.Errorf("indexInlineComment(%q) = %d, want %d", in, got, want)
		}
	}
}

func TestParseIntList(t *testing.T) {
	got, err := parseIntList(" 1, 2 ,,3 ")
	if err != nil || !reflect.DeepEqual(got, []int{1, 2, 3}) {
		t.Errorf("got %v, %v", got, err)
	}
	if _, err := parseIntList("1, two"); err == nil {
		t.Error("expected an error for a non-integer")
	}
}

func TestInfeasible(t *testing.T) {
	if infeasible(map[string]string{"flash-attn": "false", "cache-type-k": "q4_0"}) == "" {
		t.Error("quantized kv without flash-attn must be infeasible")
	}
	for _, flags := range []map[string]string{
		{"flash-attn": "false", "cache-type-k": "f16", "cache-type-v": "bf16"},
		{"flash-attn": "true", "cache-type-k": "q4_0"},
		{"cache-type-k": "q4_0"}, // flash-attn unset: auto
	} {
		if r := infeasible(flags); r != "" {
			t.Errorf("infeasible(%v) = %q, want feasible", flags, r)
		}
	}
}

func TestResolveAutoSpec(t *testing.T) {
	f := map[string]string{"spec-type": "auto"}
	resolveAutoSpec(f, true)
	if f["spec-type"] != "draft-mtp" || f["spec-draft-n-max"] != "3" {
		t.Errorf("mtp: %v", f)
	}
	f = map[string]string{"spec-type": "auto", "spec-draft-n-max": "2"}
	resolveAutoSpec(f, true)
	if f["spec-draft-n-max"] != "2" {
		t.Errorf("an explicit n-max must be kept: %v", f)
	}
	f = map[string]string{"spec-type": "auto"}
	resolveAutoSpec(f, false)
	if f["spec-type"] != "ngram-mod" || f["spec-ngram-mod-n-match"] != "24" {
		t.Errorf("no mtp: %v", f)
	}
	f = map[string]string{"spec-type": "none"}
	resolveAutoSpec(f, true)
	if f["spec-type"] != "none" {
		t.Errorf("only auto is expanded: %v", f)
	}
}

func TestParsePhases(t *testing.T) {
	for in, want := range map[string][2]bool{"t1,t2": {true, true}, "t1": {true, false}, " t2 ": {false, true}} {
		a, b, err := parsePhases(in)
		if err != nil || a != want[0] || b != want[1] {
			t.Errorf("parsePhases(%q) = %v %v %v", in, a, b, err)
		}
	}
	if _, _, err := parsePhases("t1,t3"); err == nil {
		t.Error("an unknown phase must be rejected")
	}
}
