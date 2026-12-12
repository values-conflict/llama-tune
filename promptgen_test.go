package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestPromptIsTheSameBytesEveryTime(t *testing.T) {
	a := makePrompt(taskContinue, 4096, 0, 2.3)
	if b := makePrompt(taskContinue, 4096, 0, 2.3); a != b {
		t.Error("the same depth and repeat produced different text")
	}
	// pinned, so a change to the generator is a deliberate one (and bumps
	// promptVersion: rows measured with other text are not comparable)
	if !strings.HasPrefix(a, "// sample 4096-1\n// file: ") {
		t.Errorf("prefix: %.60q", a)
	}
	var r promptRNG
	r.s = 1
	if got := r.next(); got != 0x910a2dec89025cc1 {
		t.Errorf("splitmix64 stream moved: %#x", got)
	}
}

func TestPromptDiffersPerDepthAndRepeatButNotPerLadderIndex(t *testing.T) {
	seen := map[string]string{}
	for _, depth := range []int{1024, 4096, 16384} {
		for rep := 0; rep < 3; rep++ {
			p := makePrompt(taskContinue, depth, rep, 2.3)
			id := fmt.Sprintf("%d/%d", depth, rep)
			if prev, dup := seen[p]; dup {
				t.Errorf("prompt %s repeats %s", id, prev)
			}
			seen[p] = id
		}
	}
	// the seed has nothing to say about a candidate or where the depth sits
	// in its list, so two candidates measuring one depth send the same bytes
	if promptSeed(4096, 0) != promptSeed(4096, 0) || promptSeed(4096, 0) == promptSeed(4096, 1) || promptSeed(4096, 0) == promptSeed(8192, 0) {
		t.Error("seed is not a function of exactly (depth, repeat)")
	}
	// warm-up prompts count from warmRepeat, which no measured repeat reaches
	if promptSeed(1024, warmRepeat) == promptSeed(1024, 0) {
		t.Error("a warm-up prompt can equal a measured one")
	}
}

// the point of the generator: what one request leaves in ngram-mod's table
// must not help the next.  The table is keyed by 24 tokens (about 55
// characters of this text), so two requests share nothing that long except
// the fixed import block.
func TestPromptsShareNoLongTextWithEachOther(t *testing.T) {
	const window = 120
	grams := func(p string) map[string]bool {
		m := map[string]bool{}
		for i := 0; i+window <= len(p); i += 7 {
			m[p[i:i+window]] = true
		}
		return m
	}
	a := makePrompt(taskContinue, 8192, 0, 2.3)
	b := makePrompt(taskContinue, 8192, 1, 2.3)
	c := makePrompt(taskContinue, 4096, 0, 2.3)
	shared := func(x, y string) string {
		gy := grams(y)
		for i := 0; i+window <= len(x); i++ {
			if gy[x[i:i+window]] {
				return x[i : i+window]
			}
		}
		return ""
	}
	// a window of every offset in one against every 7th in the other: any
	// shared run of 120+ characters contains one of the sampled windows
	for _, pair := range [][2]string{{a, b}, {a, c}, {b, c}} {
		if s := shared(pair[0], pair[1]); s != "" {
			t.Errorf("two prompts share %d characters: %q", window, s)
		}
	}
	// ... while the file does repeat itself inside, the way code does
	for _, p := range []string{a, b} {
		if n := strings.Count(p, "\n\tif err != nil {\n"); n < 10 {
			t.Errorf("only %d repeated error checks in a file of %d bytes", n, len(p))
		}
	}
}

func TestPromptTasks(t *testing.T) {
	cont := makePrompt(taskContinue, 2048, 0, 2.3)
	cp := makePrompt(taskCopy, 2048, 0, 2.3)
	if strings.Contains(cont, "verbatim") {
		t.Error("the continue task asks to copy")
	}
	if !strings.Contains(cp, "the same file again, verbatim") {
		t.Error("the copy task does not ask for the file again")
	}
	head := cp[:strings.Index(cp, "package")]
	if !strings.HasSuffix(cp, head) && !strings.Contains(cp[len(cp)-len(head)-200:], "// file:") {
		t.Errorf("the copy task does not end on the top of the file: %q", cp[len(cp)-120:])
	}
	// the file is the same; only what follows it differs
	doc := cont
	if !strings.HasPrefix(cp, doc) {
		t.Error("the tasks do not share the same file")
	}
	if !validTask("") || !validTask(taskCopy) || !validTask(taskContinue) || validTask("prose") {
		t.Error("validTask")
	}
}

func TestPromptSizerLandsOnTheDepthWhateverTheTokenizer(t *testing.T) {
	for _, charsPerToken := range []int{2, 3, 5} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/tokenize" {
				http.NotFound(w, r)
				return
			}
			var req struct{ Content string }
			json.NewDecoder(r.Body).Decode(&req)
			fmt.Fprintf(w, `{"tokens":[%s0]}`, strings.Repeat("1,", len(req.Content)/charsPerToken-1))
		}))
		ps := newPromptSizer(context.Background(), srv.URL, taskContinue)
		if ps.ratio < float64(charsPerToken)*0.9 || ps.ratio > float64(charsPerToken)*1.1 {
			t.Errorf("%d chars/token: calibrated ratio %.2f", charsPerToken, ps.ratio)
		}
		for _, depth := range []int{1024, 16384} {
			p := ps.prompt(context.Background(), depth, 0)
			n := len(p) / charsPerToken
			if n < depth*98/100 || n > depth*102/100 {
				t.Errorf("%d chars/token, depth %d: prompt is %d tokens", charsPerToken, depth, n)
			}
		}
		srv.Close()
	}
}

func TestPromptSizerWithoutATokenizerFallsBackToTheGuess(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	ps := newPromptSizer(context.Background(), srv.URL, taskContinue)
	if ps.ratio != charsPerTokenGuess {
		t.Errorf("ratio = %v", ps.ratio)
	}
	p := ps.prompt(context.Background(), 4096, 0)
	if n := float64(len(p)) / charsPerTokenGuess; n < 4096*0.97 || n > 4096*1.03 {
		t.Errorf("guessed prompt is %.0f tokens for depth 4096", n)
	}
}

func TestTaskConfig(t *testing.T) {
	cfg, err := parseConfigString("model = /m.gguf\n[tier2]\ndepths = 1024\ntask = copy\n[baseline]\n")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.T2.task() != taskCopy {
		t.Errorf("task = %q", cfg.T2.task())
	}
	if (Workload{}).task() != taskContinue {
		t.Error("the default task is not continue")
	}
	if _, err := parseConfigString("model = /m.gguf\n[tier2]\ntask = prose\n[baseline]\n"); err == nil || !strings.Contains(err.Error(), "task") {
		t.Errorf("a bad task was accepted: %v", err)
	}
}
