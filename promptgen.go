package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// The tier-2 prompt has three jobs that pull against each other: it must be
// generic (no corpus to ship, nothing that depends on the model), it must be
// repeatable (the same bytes for every candidate and every re-run), and it
// must behave like real work, because n-gram speculation is only as good as
// the overlap between what the model writes and what is already in context.
//
// The first prompt was one sentence repeated.  Every request then put the
// same n-grams into ngram-mod's table, which is shared by all requests and
// never cleared, so a request's acceptance depended on the requests before
// it: one 8k prompt drafted 35 tokens (12 accepted) on a fresh server, 53 (1
// accepted) after a 1k request, and 58 (all accepted, 3.6x the speed) when
// sent a second time.
//
// This generator writes a Go-looking source file from a fixed seed.  It has
// the structure of real code (a handful of function shapes, repeated within
// the file) but the identifiers are made from syllables drawn from a stream
// seeded by (depth, repeat), so no two requests share an n-gram of any length
// that matters and history cannot leak between them.  Measured on Inkling-2:
// the same ladder run forward and reversed drafts and accepts exactly the
// same tokens at every depth, and a request on a fresh server matches the
// same request in the middle of a ladder.
//
// What it does not make smooth is acceptance as a function of depth: it
// depends on which functions the model happens to write.  Four different 4k
// files accepted 16%, 38%, 18% and 24%.  So a single request is a noisy
// sample of "continuing code", fair for ranking candidates against each other
// (they all get the same bytes) but not something to extrapolate from, which
// is why screening still takes n-gram candidates deeper (historyDependent).

// promptVersion is part of the tier-2 fingerprint: rows measured with another
// generator are not comparable and are measured again on resume.
const promptVersion = 2

// Tasks the prompt can end with.  The default continues the file, which is
// what an agent does most of the time; copy asks for the file again, the best
// case for n-gram speculation.
const (
	taskContinue = "continue"
	taskCopy     = "copy"
)

func validTask(s string) bool { return s == "" || s == taskContinue || s == taskCopy }

// charsPerTokenGuess is used until the server's tokenizer says otherwise.
// Invented identifiers tokenize at about 2.3 characters per token (ordinary
// English is about 4.6).
const charsPerTokenGuess = 2.3

// splitmix64 is a fixed, documented stream; math/rand makes no promise that
// its output stays the same between Go versions, and a benchmark's prompts
// must.
type promptRNG struct{ s uint64 }

func (r *promptRNG) next() uint64 {
	r.s += 0x9e3779b97f4a7c15
	z := r.s
	z = (z ^ z>>30) * 0xbf58476d1ce4e5b9
	z = (z ^ z>>27) * 0x94d049bb133111eb
	return z ^ z>>31
}

func (r *promptRNG) intn(n int) int         { return int(r.next() % uint64(n)) }
func (r *promptRNG) pick(s []string) string { return s[r.intn(len(s))] }

var (
	syllOnsets = []string{"b", "c", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "st", "tr", "br", "cl", "pr", "sh"}
	syllVowels = []string{"a", "e", "i", "o", "u", "a", "e", "o", "ai", "ou", "ea"}
	syllCodas  = []string{"", "", "", "n", "r", "s", "l", "x", "th", "m", "t"}
)

func (r *promptRNG) word() string {
	var b strings.Builder
	for i, n := 0, 2+r.intn(2); i < n; i++ {
		b.WriteString(r.pick(syllOnsets) + r.pick(syllVowels))
		if i == n-1 {
			b.WriteString(r.pick(syllCodas))
		}
	}
	return b.String()
}

func capitalize(s string) string    { return strings.ToUpper(s[:1]) + s[1:] }
func (r *promptRNG) camel() string  { return r.word() + capitalize(r.word()) }
func (r *promptRNG) pascal() string { return capitalize(r.word()) + capitalize(r.word()) }

// genDoc draws its identifiers from pools, so names recur inside one file the
// way they do in real code, and never across files.
type genDoc struct {
	r                          *promptRNG
	types, names, fields, vars []string
}

func newGenDoc(seed uint64) *genDoc {
	d := &genDoc{r: &promptRNG{seed*0x2545f4914f6cdd1d + 1}}
	for i := 0; i < 6; i++ {
		d.types = append(d.types, d.r.pascal())
	}
	for i := 0; i < 40; i++ {
		d.names = append(d.names, d.r.pascal())
	}
	for i := 0; i < 12; i++ {
		d.fields = append(d.fields, d.r.camel())
	}
	for i := 0; i < 16; i++ {
		d.vars = append(d.vars, d.r.word())
	}
	return d
}

// header is the top of the file: what the copy task asks the model to repeat.
func (d *genDoc) header(tag string) string {
	file := d.r.word() + ".go"
	return fmt.Sprintf("// %s\n// file: %s\npackage %s\n\nimport (\n\t\"context\"\n\t\"errors\"\n\t\"fmt\"\n\t\"log\"\n\t\"sync\"\n)\n\n", tag, file, d.r.word())
}

func (d *genDoc) fn() string {
	r := d.r
	t, n := r.pick(d.types), r.pick(d.names)
	a, b, f, g := r.pick(d.vars), r.pick(d.vars), r.pick(d.fields), r.pick(d.fields)
	msg := r.word() + " " + r.word()
	switch r.intn(5) {
	case 0:
		return fmt.Sprintf("// %s %s the %s of a %s and reports why it could not.\nfunc (s *%s) %s(ctx context.Context, %s *%s) (*%s, error) {\n\tif %s == nil {\n\t\treturn nil, fmt.Errorf(\"%s: missing %s\")\n\t}\n\t%s, err := s.%s.%s(ctx, %s)\n\tif err != nil {\n\t\treturn nil, fmt.Errorf(\"%s: %%w\", err)\n\t}\n\ts.%s++\n\treturn %s, nil\n}\n",
			n, r.word(), r.word(), r.word(), t, n, a, r.pick(d.types), r.pick(d.types), a, n, msg, b, f, r.pick(d.names), a, n, g, b)
	case 1:
		return fmt.Sprintf("func (s *%s) %s(%s string) bool {\n\ts.mu.Lock()\n\tdefer s.mu.Unlock()\n\tfor _, %s := range s.%s {\n\t\tif %s.%s == %s {\n\t\t\ts.%s = %s\n\t\t\treturn true\n\t\t}\n\t}\n\treturn false\n}\n",
			t, n, a, b, f, b, g, a, g, b)
	case 2:
		return fmt.Sprintf("// %s holds the %s state for one %s.\ntype %s struct {\n\t%s string\n\t%s int\n\t%s []%s\n\t%s map[string]%s\n}\n",
			n, r.word(), r.word(), n, f, g, r.pick(d.fields), r.pick(d.types), r.pick(d.fields), r.pick(d.types))
	case 3:
		return fmt.Sprintf("func %s(%s, %s int) (int, error) {\n\tswitch {\n\tcase %s < 0:\n\t\treturn 0, errors.New(\"%s: %s is negative\")\n\tcase %s > %d:\n\t\treturn 0, errors.New(\"%s: %s is too large\")\n\t}\n\treturn %s*%d + %s, nil\n}\n",
			n, a, b, a, n, a, b, 100+r.intn(900), n, b, a, 2+r.intn(30), b)
	default:
		return fmt.Sprintf("func (s *%s) %s() error {\n\tfor i := 0; i < %d; i++ {\n\t\tif err := s.%s.%s(i); err != nil {\n\t\t\treturn fmt.Errorf(\"%s %%d: %%w\", i, err)\n\t\t}\n\t}\n\tlog.Printf(\"%s: %s done\")\n\treturn nil\n}\n",
			t, n, 2+r.intn(14), f, r.pick(d.names), r.word(), n, r.word())
	}
}

// promptSeed is the stream a prompt is drawn from.  It depends on the depth
// and the repeat only, never on where the depth sits in a candidate's list or
// on the candidate, so every candidate gets byte-identical text at a depth.
// Warm-up requests count their repeat up from warmRepeat, which no measured
// repeat reaches.
func promptSeed(depth, repeat int) uint64 {
	return uint64(depth)*1000003 + uint64(repeat)*7919 + 1
}

const warmRepeat = 1000

// genPrompt builds the text for a request whose context should be about
// chars characters.  The file is cut at a line boundary; the task goes after
// it and is not counted.
func genPrompt(task string, seed uint64, chars int, tag string) string {
	d := newGenDoc(seed)
	head := d.header(tag)
	var body strings.Builder
	body.WriteString(head)
	for body.Len() < chars {
		body.WriteString(d.fn() + "\n")
	}
	doc := body.String()
	if len(doc) > chars && chars > len(head) {
		if cut := strings.LastIndexByte(doc[:chars], '\n'); cut > len(head) {
			doc = doc[:cut+1]
		}
	}
	if task == taskCopy {
		return doc + "// ===== the same file again, verbatim, from the top =====\n" + head
	}
	return doc // the model carries on: more functions in the same style
}

// makePrompt is the prompt for a depth, sized by a characters-per-token guess.
func makePrompt(task string, depth, repeat int, charsPerToken float64) string {
	chars := int(float64(depth) * charsPerToken)
	if chars < 1 {
		chars = 1
	}
	return genPrompt(task, promptSeed(depth, repeat), chars, fmt.Sprintf("sample %d-%d", depth, repeat+1))
}

// promptSizer sizes prompts by the server's own tokenizer, so a depth means
// that many tokens whatever the model's vocabulary does to invented
// identifiers.  Without /tokenize it falls back to a fixed ratio and the
// depth is only approximate; the row records the true prompt_n either way.
type promptSizer struct {
	url, task string
	ratio     float64 // characters per token
}

func newPromptSizer(ctx context.Context, url, task string) *promptSizer {
	p := &promptSizer{url: url, task: task, ratio: charsPerTokenGuess}
	// a fixed sample, so the ratio is the same on every start
	sample := genPrompt(task, promptSeed(0, warmRepeat-1), 24000, "sample 0-0")
	if n, err := tokenCount(ctx, url, sample); err == nil && n > 0 {
		p.ratio = float64(len(sample)) / float64(n)
	}
	return p
}

// prompt returns the text for a depth and repeat, resized until the
// tokenizer counts within 2% of depth (twice at most).
func (p *promptSizer) prompt(ctx context.Context, depth, repeat int) string {
	chars := float64(depth) * p.ratio
	text := genPrompt(p.task, promptSeed(depth, repeat), max(int(chars), 1), fmt.Sprintf("sample %d-%d", depth, repeat+1))
	for i := 0; i < 2; i++ {
		n, err := tokenCount(ctx, p.url, text)
		if err != nil || n <= 0 || abs(n-depth)*50 <= depth {
			break
		}
		chars *= float64(depth) / float64(n)
		text = genPrompt(p.task, promptSeed(depth, repeat), max(int(chars), 1), fmt.Sprintf("sample %d-%d", depth, repeat+1))
	}
	return text
}

func abs(n int) int {
	if n < 0 {
		return -n
	}
	return n
}

// tokenCount asks the server how many tokens text is.
func tokenCount(ctx context.Context, url, text string) (int, error) {
	body, _ := json.Marshal(map[string]any{"content": text})
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "POST", url+"/tokenize", bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return 0, fmt.Errorf("tokenize: http %d", resp.StatusCode)
	}
	var out struct {
		Tokens []json.RawMessage `json:"tokens"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return 0, err
	}
	return len(out.Tokens), nil
}
