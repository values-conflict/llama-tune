package main

import (
	"io"
	"os"
	"regexp"
	"strconv"
	"sync"
	"time"
)

// A tier-2 row records the shader clock as its request finished, which is
// what lets the report say a row was measured in a different power state (the
// firmware's boost allowance, see warm.go).  A tier-1 row deserves the same,
// but llama-bench is one process that prints its numbers at the very end: the
// only way to know the clock at the end of each test is to watch its progress
// log (--progress, one "benchmark k/M: starting" line per test) and read the
// GPU while it runs.  The tests run in the order of the -d list, a pp test
// then a tg test at each depth, so test k ending is test k+1 starting.

// benchPoll is how often the log and the GPU are read; a package var so tests
// need not wait seconds.
var benchPoll = time.Second

var benchStartRe = regexp.MustCompile(`benchmark (\d+)/(\d+): starting`)

// benchClocks dates llama-bench's tests by the GPU's state as each ended.
type benchClocks struct {
	path   string
	stopCh chan struct{}
	done   chan struct{}

	mu    sync.Mutex
	ends  map[int]gpuSample // test number (from 1) -> the GPU as it ended
	total int               // how many tests the bench said it would run

	off     int64
	pending string
	prev    gpuSample
}

// startBenchClocks watches the bench log at path until stop.
func startBenchClocks(path string) *benchClocks {
	b := &benchClocks{path: path, stopCh: make(chan struct{}), done: make(chan struct{}), ends: map[int]gpuSample{}}
	go func() {
		defer close(b.done)
		t := time.NewTicker(benchPoll)
		defer t.Stop()
		for {
			select {
			case <-b.stopCh:
				return
			case <-t.C:
				b.tick()
			}
		}
	}()
	return b
}

// tick reads what the log gained, then the GPU.  The markers come first on
// purpose: a test's end is dated by the reading taken the tick before its
// successor's marker appeared, which is still the end of that test, not
// the start of the next one's prefill.
func (b *benchClocks) tick() {
	b.consume()
	if s := readGPU(); s.MHz != 0 {
		b.prev = s
	}
}

func (b *benchClocks) consume() {
	f, err := os.Open(b.path)
	if err != nil {
		return
	}
	defer f.Close()
	if _, err := f.Seek(b.off, io.SeekStart); err != nil {
		return
	}
	buf, _ := io.ReadAll(f)
	b.off += int64(len(buf))
	text := b.pending + string(buf)
	// a marker cut by the end of the read is finished by the next one
	end := len(text)
	for end > 0 && text[end-1] != '\n' {
		end--
	}
	b.pending = text[end:]
	for _, m := range benchStartRe.FindAllStringSubmatch(text[:end], -1) {
		k, _ := strconv.Atoi(m[1])
		total, _ := strconv.Atoi(m[2])
		b.mu.Lock()
		b.total = total
		if k > 1 && b.prev.MHz > 0 {
			b.ends[k-1] = b.prev
		}
		b.mu.Unlock()
	}
}

// stop ends the watching once the bench has exited and returns the GPU's
// state at the end of each test it saw.  The last test has no successor, so it
// is dated by the last reading taken while the bench ran.
func (b *benchClocks) stop() map[int]gpuSample {
	close(b.stopCh)
	<-b.done
	b.consume()
	b.mu.Lock()
	defer b.mu.Unlock()
	if _, ok := b.ends[b.total]; b.total > 0 && !ok && b.prev.MHz > 0 {
		b.ends[b.total] = b.prev
	}
	return b.ends
}

// testsPerDepth is how many llama-bench tests one depth costs: a pp test and
// a tg test, unless one of them is off.
func testsPerDepth(t1 Tier1) int {
	n := 0
	if t1.PP > 0 {
		n++
	}
	if t1.Gen > 0 {
		n++
	}
	return n
}

// clockAtDepth is the GPU as the last test at the depth (position i in the -d
// list) ended: the tg test, whose clock is the one tg was measured at.
func clockAtDepth(ends map[int]gpuSample, t1 Tier1, i int) (gpuSample, bool) {
	per := testsPerDepth(t1)
	if per == 0 {
		return gpuSample{}, false
	}
	s, ok := ends[(i+1)*per]
	return s, ok
}
