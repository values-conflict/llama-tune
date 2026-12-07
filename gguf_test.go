package main

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func scanBytes(t *testing.T, data []byte) (*ggufModel, error) {
	t.Helper()
	return scanGGUF(writeFile(t, filepath.Join(t.TempDir(), "m.gguf"), data))
}

func TestScanGGUFBasics(t *testing.T) {
	m, err := scanGGUF(newTestModel(t))
	if err != nil {
		t.Fatal(err)
	}
	if m.Arch != "llama" || m.BlockCount != 4 || m.NEmbd != 64 || m.NContext != 8192 ||
		m.NHeads != 8 || m.NKVHeads != 2 || m.FileType != "q4_0" || m.Version != 3 || m.NTensors != 8 {
		t.Errorf("model = %+v", m)
	}
	if m.NKVLayers != 4 || m.kvLayers() != 4 || m.kvHeads() != 2 || m.MTP || m.HasNextN {
		t.Errorf("derived = %+v", m)
	}
}

func TestScanGGUFKeyOrderDoesNotMatter(t *testing.T) {
	// the arch-prefixed keys come before general.architecture here
	kvs := []ggufKVSpec{
		kvU32("llama.block_count", 4),
		kvU32("llama.embedding_length", 64),
		kvU32("llama.attention.head_count", 8),
		kvStr("general.architecture", "llama"),
	}
	m, err := scanBytes(t, ggufBytes(kvs, nil))
	if err != nil {
		t.Fatal(err)
	}
	if m.Arch != "llama" || m.BlockCount != 4 || m.NEmbd != 64 || m.NHeads != 8 {
		t.Errorf("order-dependent parse: %+v", m)
	}
}

func TestScanGGUFPerLayerArraysAndHeadDims(t *testing.T) {
	kvs := []ggufKVSpec{
		kvStr("general.architecture", "weird"),
		kvU32("weird.block_count", 3),
		kvU32("weird.embedding_length", 96),
		kvArrU32("weird.attention.head_count", 12, 12, 6), // one value per layer
		kvArrU32("weird.attention.head_count_kv", 4, 4, 2),
		kvU32("weird.attention.key_length", 128),
		kvU32("weird.attention.value_length", 64),
		kvU32("weird.attention.sliding_window", 512),
		kvStr("tokenizer.ggml.model", "gpt2"), // parsed, never kept
	}
	m, err := scanBytes(t, ggufBytes(kvs, nil))
	if err != nil {
		t.Fatal(err)
	}
	if m.NHeads != 12 || m.NKVHeads != 4 || m.HeadDimK != 128 || m.HeadDimV != 64 || m.SlidingWin != 512 {
		t.Errorf("model = %+v", m)
	}
	// 3 layers x 4 kv heads x (128 + 64) elems x 2 bytes (f16)
	got, err := m.kvBytesPerToken("f16", "f16")
	if err != nil || got != 3*4*(128*2+64*2) {
		t.Errorf("kvBytesPerToken = %v, %v", got, err)
	}
}

func TestScanGGUFMTPAndKVLayers(t *testing.T) {
	kvs := append(testModelKVs(),
		kvU32("llama.nextn_predict_layers", 1),
		kvU32("llama.block_count", 4)) // later duplicate wins, same value
	tensors := []string{
		"blk.0.attn_qkv.weight", // fused: a linear-attention layer, no kv cache
		"blk.1.attn_k.weight", "blk.1.attn_v.weight",
		"blk.2.attn_qkv.weight",
		"blk.3.attn_k.weight", "blk.3.attn_v.weight",
		"blk.3.nextn.eh_proj.weight", // module on the last block
	}
	m, err := scanBytes(t, ggufBytes(kvs, tensors))
	if err != nil {
		t.Fatal(err)
	}
	if !m.MTP || !m.HasNextN || m.NextNLayer != 1 {
		t.Errorf("mtp: %+v", m)
	}
	if m.NKVLayers != 2 || m.kvLayers() != 2 {
		t.Errorf("only blocks with attn_k/attn_v carry kv: %d", m.NKVLayers)
	}

	// nextn tensors on some other block are not a complete module
	m, err = scanBytes(t, ggufBytes(testModelKVs(), []string{"blk.1.nextn.eh_proj.weight"}))
	if err != nil {
		t.Fatal(err)
	}
	if m.MTP || !m.HasNextN {
		t.Errorf("incomplete module: %+v", m)
	}
}

func TestScanGGUFRejectsCorruptFiles(t *testing.T) {
	good := ggufBytes(testModelKVs(), testModelTensors())

	var hugeString bytes.Buffer
	putU32(&hugeString, 0x46554747)
	putU32(&hugeString, 3)
	putU64(&hugeString, 0)
	putU64(&hugeString, 1)
	putU64(&hugeString, math.MaxUint64) // key length: would be a 16 EiB allocation

	var hugeArray bytes.Buffer
	putU32(&hugeArray, 0x46554747)
	putU32(&hugeArray, 3)
	putU64(&hugeArray, 0)
	putU64(&hugeArray, 1)
	putStr(&hugeArray, "k")
	putU32(&hugeArray, 9)
	putU32(&hugeArray, 4)
	putU64(&hugeArray, 1<<40) // a trillion elements in a few-dozen-byte file

	var deep bytes.Buffer
	putU32(&deep, 0x46554747)
	putU32(&deep, 3)
	putU64(&deep, 0)
	putU64(&deep, 1)
	putStr(&deep, "k")
	for i := 0; i < 5000; i++ { // arrays of arrays of arrays ...
		putU32(&deep, 9)
		putU32(&deep, 9)
		putU64(&deep, 1)
	}

	var manyDims bytes.Buffer
	putU32(&manyDims, 0x46554747)
	putU32(&manyDims, 3)
	putU64(&manyDims, 1)
	putU64(&manyDims, 0)
	putStr(&manyDims, "blk.0.attn_k.weight")
	putU32(&manyDims, 1<<30)

	cases := map[string][]byte{
		"empty":            {},
		"not gguf":         []byte("this is plainly not a gguf file at all"),
		"truncated header": good[:10],
		"truncated kvs":    good[:60],
		"truncated tensor": good[:len(good)-5],
		"huge string":      hugeString.Bytes(),
		"huge array":       hugeArray.Bytes(),
		"deeply nested":    deep.Bytes(),
		"absurd dims":      manyDims.Bytes(),
	}
	for name, data := range cases {
		if _, err := scanBytes(t, data); err == nil {
			t.Errorf("%s: expected an error", name)
		}
	}
	if _, err := scanGGUF(filepath.Join(t.TempDir(), "missing.gguf")); !os.IsNotExist(err) {
		t.Errorf("missing file: %v", err)
	}
}

func TestKVBytesPerElem(t *testing.T) {
	// ggml block layouts: bytes per block of 32 elements
	for typ, blockBytes := range map[string]float64{"q4_0": 18, "q4_1": 20, "q5_0": 22, "q5_1": 24, "q8_0": 34, "iq4_nl": 18} {
		got, err := kvBytesPerElem(typ)
		if err != nil || got != blockBytes/32 {
			t.Errorf("%s = %v, %v; want %v", typ, got, err, blockBytes/32)
		}
	}
	for typ, want := range map[string]float64{"f32": 4, "f16": 2, "bf16": 2} {
		if got, _ := kvBytesPerElem(typ); got != want {
			t.Errorf("%s = %v", typ, got)
		}
	}
	if _, err := kvBytesPerElem("q9_9"); err == nil {
		t.Error("an unknown type must be an error")
	}
}

func TestKVSizing(t *testing.T) {
	m, err := scanGGUF(newTestModel(t))
	if err != nil {
		t.Fatal(err)
	}
	// 4 layers x 2 kv heads x (8 + 8 dims) x 2 bytes = 256 bytes/token at f16
	if b, _ := m.kvBytesPerToken("f16", "f16"); b != 256 {
		t.Errorf("f16 bytes/token = %v", b)
	}
	if got := m.kvMiBFor(1<<20, "f16", "f16"); got != 256 {
		t.Errorf("1Mi tokens = %v MiB", got)
	}
	if got := m.kvMiBFor(100, "nope", "nope"); got != -1 {
		t.Errorf("unsupported type should be -1, got %v", got)
	}
	empty := &ggufModel{}
	if _, err := empty.kvBytesPerToken("f16", "f16"); err == nil {
		t.Error("no attention metadata must be an error")
	}
}

func TestGGMLTypeName(t *testing.T) {
	if ggmlTypeName(2) != "q4_0" || ggmlTypeName(999) != "type-999" {
		t.Error("ggmlTypeName")
	}
}

func TestIsHFRef(t *testing.T) {
	for ref, want := range map[string]bool{
		"unsloth/Some-27B-GGUF:Q4_K_XL": true,
		"org/repo":                      true,
		"/models/a.gguf":                false,
		"./a.gguf":                      false,
		"org/repo/file.gguf":            false,
		"a b/c":                         false,
		"C:\\models\\x":                 false,
		"~/models/x":                    false,
		"justaname":                     false,
		"a/b/c":                         false,
		"/abs/path":                     false,
	} {
		if got := isHFRef(ref); got != want {
			t.Errorf("isHFRef(%q) = %v, want %v", ref, got, want)
		}
	}
}

func TestPrintModelNotesSlidingWindowEstimate(t *testing.T) {
	m := &ggufModel{Path: "x", Arch: "gemma", BlockCount: 4, NEmbd: 64, NHeads: 8, NKVHeads: 2, SlidingWin: 1024}
	out := captureStdout(t, func() { printModel(m) })
	if !strings.Contains(out, "upper bound: sliding-window layers only keep 1024 tokens") {
		t.Errorf("no sliding-window caveat:\n%s", out)
	}
	m.SlidingWin = 0
	out = captureStdout(t, func() { printModel(m) })
	if strings.Contains(out, "upper bound") {
		t.Errorf("caveat printed for a full-attention model:\n%s", out)
	}
}
