package main

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// fakeSys points the sysfs/procfs readers at a temp tree for one test.
func fakeSys(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	oldSys, oldMem := sysRoot, procMeminfo
	sysRoot, procMeminfo = root, filepath.Join(root, "meminfo")
	t.Cleanup(func() { sysRoot, procMeminfo = oldSys, oldMem })
	return root
}

func put(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		t.Fatal(err)
	}
}

// fakeCPUs lays out cpu0..cpu(n-1) where cpu i and i+n/2 are SMT siblings,
// with the given max frequencies (nil = no cpufreq).
func fakeCPUs(t *testing.T, root string, n int, freqs []int) {
	t.Helper()
	for i := 0; i < n; i++ {
		sib := fmt.Sprintf("%d,%d", i%(n/2), i%(n/2)+n/2)
		put(t, filepath.Join(root, "devices/system/cpu", fmt.Sprintf("cpu%d", i), "topology/thread_siblings_list"), sib+"\n")
		if freqs != nil {
			put(t, filepath.Join(root, "devices/system/cpu", fmt.Sprintf("cpu%d", i), "cpufreq/cpuinfo_max_freq"), fmt.Sprintf("%d\n", freqs[i]))
		}
	}
}

func TestProbeResourcesCgroupV2(t *testing.T) {
	root := fakeSys(t)
	put(t, procMeminfo, "MemTotal:       16384000 kB\nMemFree: 1 kB\n")
	put(t, filepath.Join(root, "fs/cgroup/cgroup.controllers"), "cpu memory\n")
	put(t, filepath.Join(root, "fs/cgroup/memory.max"), "8589934592\n") // 8 GiB
	put(t, filepath.Join(root, "fs/cgroup/cpu.max"), "200000 100000\n") // 2 cpus
	fakeCPUs(t, root, 4, nil)

	r, err := probeResourcesFor([]int{0, 1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	if r.CGroup != "v2" || r.MemTotalMiB != 16000 || r.MemLimitMiB != 8192 || r.MemAvailMiB != 8192 {
		t.Errorf("memory: %+v", r)
	}
	if r.LogicalCPUs != 4 || r.PhysicalCPUs != 2 || r.QuotaCPUs != 2 || r.EffectiveCPUs != 2 {
		t.Errorf("cpus: %+v", r)
	}
	if len(r.FastCPUs) != 0 {
		t.Errorf("homogeneous box has no fast cpus: %v", r.FastCPUs)
	}
	if s := r.String(); s == "" {
		t.Error("String")
	}
}

func TestProbeResourcesCgroupV1AndNone(t *testing.T) {
	root := fakeSys(t)
	put(t, procMeminfo, "MemTotal:       4096000 kB\n")
	put(t, filepath.Join(root, "fs/cgroup/memory/memory.limit_in_bytes"), "9223372036854771712\n") // unlimited
	put(t, filepath.Join(root, "fs/cgroup/cpu/cpu.cfs_quota_us"), "-1\n")
	put(t, filepath.Join(root, "fs/cgroup/cpu/cpu.cfs_period_us"), "100000\n")
	fakeCPUs(t, root, 2, nil)
	r, _ := probeResourcesFor([]int{0, 1})
	if r.CGroup != "v1" || r.MemLimitMiB != 0 || r.MemAvailMiB != 4000 || r.QuotaCPUs != 0 || r.EffectiveCPUs != 2 {
		t.Errorf("v1 unlimited: %+v", r)
	}

	put(t, filepath.Join(root, "fs/cgroup/memory/memory.limit_in_bytes"), "2147483648\n")
	put(t, filepath.Join(root, "fs/cgroup/cpu/cpu.cfs_quota_us"), "150000\n")
	r, _ = probeResourcesFor([]int{0, 1})
	if r.MemLimitMiB != 2048 || r.MemAvailMiB != 2048 || r.QuotaCPUs != 1.5 || r.EffectiveCPUs != 1 {
		t.Errorf("v1 limited: %+v", r)
	}

	os.RemoveAll(filepath.Join(root, "fs"))
	r, _ = probeResourcesFor([]int{0, 1})
	if r.CGroup != "none" || r.MemAvailMiB != 4000 {
		t.Errorf("no cgroup: %+v", r)
	}
}

func TestDetectFastCPUsIntelHybrid(t *testing.T) {
	root := fakeSys(t)
	put(t, filepath.Join(root, "devices/cpu_core/cpus"), "0-3\n")
	all := []int{0, 1, 2, 3, 4, 5, 6, 7}
	if got := detectFastCPUs(all); !reflect.DeepEqual(got, []int{0, 1, 2, 3}) {
		t.Errorf("P-cores = %v", got)
	}
	// a cpuset that excludes some P-cores: never pin outside it
	if got := detectFastCPUs([]int{2, 3, 4, 5}); !reflect.DeepEqual(got, []int{2, 3}) {
		t.Errorf("P-cores within the cpuset = %v", got)
	}
	// a cpuset of only E-cores, or only P-cores, is homogeneous
	if got := detectFastCPUs([]int{4, 5, 6, 7}); got != nil {
		t.Errorf("only E-cores allowed: %v", got)
	}
	if got := detectFastCPUs([]int{0, 1}); got != nil {
		t.Errorf("only P-cores allowed: %v", got)
	}
}

func TestDetectFastCPUsFrequencyTiers(t *testing.T) {
	root := fakeSys(t)
	fakeCPUs(t, root, 4, []int{5000000, 4800000, 3000000, 3000000})
	if got := detectFastCPUs([]int{0, 1, 2, 3}); !reflect.DeepEqual(got, []int{0, 1}) {
		t.Errorf("fast tier = %v", got)
	}
	// a cpuset like 8-11 would have read the wrong cpus before: here the
	// allowed ids are used as given
	if got := detectFastCPUs([]int{2, 3}); got != nil {
		t.Errorf("homogeneous slice of a hybrid chip: %v", got)
	}
	// missing cpufreq for any cpu: give up rather than guess
	os.Remove(filepath.Join(root, "devices/system/cpu/cpu3/cpufreq/cpuinfo_max_freq"))
	if got := detectFastCPUs([]int{0, 1, 2, 3}); got != nil {
		t.Errorf("incomplete cpufreq: %v", got)
	}
}

func TestDistinctPhysicalUsesAllowedIDs(t *testing.T) {
	root := fakeSys(t)
	fakeCPUs(t, root, 8, nil) // siblings: (0,4) (1,5) (2,6) (3,7)
	if n := distinctPhysical([]int{0, 1, 2, 3, 4, 5, 6, 7}); n != 4 {
		t.Errorf("8 threads = %d cores", n)
	}
	if n := distinctPhysical([]int{4, 5, 6, 7}); n != 4 {
		t.Errorf("an allowed set of only SMT siblings = %d cores", n)
	}
	if n := distinctPhysical([]int{99}); n != 1 { // unreadable topology: one core per cpu
		t.Errorf("unreadable topology = %d", n)
	}
}

func TestChooseAllowedCPUs(t *testing.T) {
	if got := chooseAllowedCPUs([]int{2, 3}, []int{0, 1, 2, 3}, 8); !reflect.DeepEqual(got, []int{2, 3}) {
		t.Errorf("affinity wins: %v", got)
	}
	if got := chooseAllowedCPUs(nil, []int{4, 5}, 8); !reflect.DeepEqual(got, []int{4, 5}) {
		t.Errorf("then the cpuset: %v", got)
	}
	if got := chooseAllowedCPUs(nil, nil, 3); !reflect.DeepEqual(got, []int{0, 1, 2}) {
		t.Errorf("then 0..n-1: %v", got)
	}
}

func TestCPUListParsing(t *testing.T) {
	if got := expandCPUList("0-2, 5,7-8,x,9-3,"); !reflect.DeepEqual(got, []int{0, 1, 2, 5, 7, 8}) {
		t.Errorf("expandCPUList = %v", got)
	}
	if countCPUList("0-7,12") != 9 || countCPUList("") != 0 {
		t.Error("countCPUList")
	}
	if got := intersectInts([]int{3, 1, 2, 9}, []int{1, 2, 3}); !reflect.DeepEqual(got, []int{3, 1, 2}) {
		t.Errorf("intersectInts = %v", got)
	}
	if got := cpuIDs(3); !reflect.DeepEqual(got, []int{0, 1, 2}) {
		t.Errorf("cpuIDs = %v", got)
	}
}

func TestCgroupFileParsers(t *testing.T) {
	dir := t.TempDir()
	write := func(name, content string) string {
		p := filepath.Join(dir, name)
		put(t, p, content)
		return p
	}
	if v, ok := readMemMax(write("a", "max\n")); !ok || v != 0 {
		t.Errorf("max: %v %v", v, ok)
	}
	if v, ok := readMemMax(write("b", "1073741824\n")); !ok || v != 1024 {
		t.Errorf("1GiB: %v %v", v, ok)
	}
	if _, ok := readMemMax(write("c", "junk\n")); ok {
		t.Error("junk should not parse")
	}
	if _, ok := readMemMax(filepath.Join(dir, "missing")); ok {
		t.Error("missing should not parse")
	}
	if q, ok := readCPUQuota(write("d", "max 100000\n")); !ok || q != 0 {
		t.Errorf("unlimited quota: %v %v", q, ok)
	}
	if q, ok := readCPUQuota(write("e", "250000 100000\n")); !ok || q != 2.5 {
		t.Errorf("2.5 cpus: %v %v", q, ok)
	}
	if _, ok := readCPUQuota(write("f", "1 0\n")); ok {
		t.Error("a zero period is invalid")
	}
	if got := readCPUList(write("g", " 0-3 \n")); got != "0-3" {
		t.Errorf("readCPUList = %q", got)
	}
}
