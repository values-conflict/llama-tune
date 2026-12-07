package main

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
)

// ggufModel holds the model metadata the harness cares about.
type ggufModel struct {
	Path       string
	Version    int
	Arch       string
	BlockCount int64
	NEmbd      int64
	NContext   int64
	NHeads     int64 // attention_head_count
	NKVHeads   int64 // attention_kv_head_count (0 = MHA)
	HeadDimK   int64 // attention_key_length, 0 if absent
	HeadDimV   int64 // attention_value_length, 0 if absent
	SlidingWin int64 // attention_sliding_window, 0 if absent
	NExperts   int64 // expert_count, 0 if dense
	NExpertSel int64 // expert_used_count, experts active per token
	NKVLayers  int64 // blocks that materialize a kv cache (0 = unknown)
	FileType   string
	NTensors   int64
	HasNextN   bool  // contains any .nextn. tensor
	MTP        bool  // has blk.<block_count-1>.nextn.eh_proj.weight, i.e. draft-mtp capable
	NextNLayer int64 // nextn_predict_layers: how many blocks carry the MTP module
}

// kvBlockRe matches the kv tensors of a block. Fused qkv tensors do not
// count: hybrid architectures (qwen35) project their linear-attention
// layers through attn_qkv too, and only blocks with a k or v tensor carry
// a per-token kv cache.
var kvBlockRe = regexp.MustCompile(`^blk\.(\d+)\.(?:attn_k|attn_kv|attn_v)\.`)

const (
	ggufMaxArrayDepth = 8  // nested array types; real files use 1
	ggufMaxDims       = 16 // ggml itself stops at 4
)

// scanGGUF reads only the GGUF metadata section (kv pairs + tensor info),
// never the (multi-GB) tensor data that follows.
//
// The file is untrusted input (it may be a download): every length read
// from it is checked against the file size before anything is allocated,
// so a corrupt or hostile header is an error, not an OOM or a panic.
func scanGGUF(path string) (*ggufModel, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	fileSize := uint64(st.Size())

	r := bufio.NewReaderSize(f, 1<<20)
	m := &ggufModel{Path: path}

	var u32 = func() (uint32, error) {
		var b [4]byte
		if _, err := io.ReadFull(r, b[:]); err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint32(b[:]), nil
	}
	var u16 = func() (uint16, error) {
		var b [2]byte
		if _, err := io.ReadFull(r, b[:]); err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint16(b[:]), nil
	}
	var u64 = func() (uint64, error) {
		var b [8]byte
		if _, err := io.ReadFull(r, b[:]); err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint64(b[:]), nil
	}
	var readString = func() (string, error) {
		n, err := u64()
		if err != nil {
			return "", err
		}
		if n > fileSize {
			return "", fmt.Errorf("corrupt gguf: string of %d bytes in a %d byte file", n, fileSize)
		}
		buf := make([]byte, n)
		if _, err := io.ReadFull(r, buf); err != nil {
			return "", err
		}
		return strings.TrimSuffix(string(buf), "\x00"), nil
	}
	var readValue func(typ uint32, depth int) (any, error)
	readValue = func(typ uint32, depth int) (any, error) {
		switch typ {
		case 0:
			b, err := r.ReadByte()
			return int64(b), err
		case 1:
			b, err := r.ReadByte()
			return int64(int8(b)), err
		case 2:
			v, err := u16()
			return int64(v), err
		case 3:
			v, err := u16()
			return int64(int16(v)), err
		case 4:
			v, err := u32()
			return int64(v), err
		case 5:
			v, err := u32()
			return int64(int32(v)), err
		case 6:
			v, err := u32()
			return float64(math.Float32frombits(v)), err
		case 7:
			b, err := r.ReadByte()
			return b != 0, err
		case 8:
			return readString()
		case 9:
			if depth >= ggufMaxArrayDepth {
				return nil, fmt.Errorf("corrupt gguf: arrays nested deeper than %d", ggufMaxArrayDepth)
			}
			elem, err := u32()
			if err != nil {
				return nil, err
			}
			count, err := u64()
			if err != nil {
				return nil, err
			}
			// every element takes at least one byte on disk
			if count > fileSize {
				return nil, fmt.Errorf("corrupt gguf: array of %d elements in a %d byte file", count, fileSize)
			}
			arr := make([]any, count)
			for i := range arr {
				arr[i], err = readValue(elem, depth+1)
				if err != nil {
					return nil, err
				}
			}
			return arr, nil
		case 10:
			v, err := u64()
			return int64(v), err
		case 11:
			v, err := u64()
			return int64(v), err
		case 12:
			v, err := u64()
			return math.Float64frombits(v), err
		default:
			return nil, fmt.Errorf("unsupported gguf value type %d", typ)
		}
	}
	var asInt = func(v any) int64 {
		switch n := v.(type) {
		case int64:
			return n
		case float64:
			return int64(n)
		}
		return 0
	}
	// asScalar is asInt, but tolerates per-layer arrays: some architectures
	// (inkling2_loop) store e.g. attention.head_count as one value per layer.
	// The first element is the representative: a layer that differs is the
	// outlier, and the memory model uses one head count for all layers anyway.
	var asScalar = func(v any) int64 {
		if arr, ok := v.([]any); ok && len(arr) > 0 {
			return asInt(arr[0])
		}
		return asInt(v)
	}

	magic, err := u32()
	if err != nil {
		return nil, fmt.Errorf("read magic: %w", err)
	}
	if magic != 0x46554747 { // "GGUF"
		return nil, fmt.Errorf("not a gguf file: %s", path)
	}
	ver, err := u32()
	if err != nil {
		return nil, err
	}
	m.Version = int(ver)

	nTensors, err := u64()
	if err != nil {
		return nil, err
	}
	nKV, err := u64()
	if err != nil {
		return nil, err
	}

	// The arch-prefixed keys ("<arch>.block_count", ...) can only be
	// interpreted once general.architecture is known, and the format does
	// not promise it comes first - so collect, then look up. The tokenizer
	// tables are the only big values and are of no interest here.
	kvs := map[string]any{}
	for i := uint64(0); i < nKV; i++ {
		key, err := readString()
		if err != nil {
			return nil, fmt.Errorf("read kv key: %w", err)
		}
		typ, err := u32()
		if err != nil {
			return nil, err
		}
		val, err := readValue(typ, 0)
		if err != nil {
			return nil, fmt.Errorf("read kv value for %q: %w", key, err)
		}
		if !strings.HasPrefix(key, "tokenizer.") {
			kvs[key] = val
		}
	}
	if s, ok := kvs["general.architecture"].(string); ok {
		m.Arch = s
	}
	scalar := func(suffix string) int64 { return asScalar(kvs[m.Arch+suffix]) }
	m.BlockCount = scalar(".block_count")
	m.NEmbd = scalar(".embedding_length")
	m.NContext = scalar(".context_length")
	m.NHeads = scalar(".attention.head_count")
	m.NKVHeads = scalar(".attention.head_count_kv")
	m.HeadDimK = scalar(".attention.key_length")
	m.HeadDimV = scalar(".attention.value_length")
	if w := scalar(".attention.sliding_window"); w > 0 {
		m.SlidingWin = w
	}
	m.NExperts = scalar(".expert_count")
	m.NExpertSel = scalar(".expert_used_count")
	if v, ok := kvs["general.file_type"].(int64); ok {
		m.FileType = ggmlTypeName(v)
	}
	for key, val := range kvs {
		if strings.HasSuffix(key, ".nextn_predict_layers") {
			m.NextNLayer = asScalar(val)
		}
	}

	m.NTensors = int64(nTensors)
	kvBlocks := map[uint64]bool{}
	for i := uint64(0); i < nTensors; i++ {
		name, err := readString()
		if err != nil {
			return nil, fmt.Errorf("read tensor name: %w", err)
		}
		ndim, err := u32()
		if err != nil {
			return nil, err
		}
		if ndim > ggufMaxDims {
			return nil, fmt.Errorf("corrupt gguf: tensor %q has %d dimensions", name, ndim)
		}
		for j := uint32(0); j < ndim; j++ {
			if _, err := u64(); err != nil {
				return nil, err
			}
		}
		if _, err := u32(); err != nil { // tensor type
			return nil, err
		}
		if _, err := u64(); err != nil { // data offset (present in all versions)
			return nil, err
		}
		if strings.Contains(name, ".nextn.") {
			m.HasNextN = true
		}
		if sub := kvBlockRe.FindStringSubmatch(name); sub != nil {
			if b, err := strconv.ParseUint(sub[1], 10, 64); err == nil {
				kvBlocks[b] = true
			}
		}
		// same check common_speculative_types_from_gguf uses for draft-mtp
		if m.BlockCount > 0 && name == fmt.Sprintf("blk.%d.nextn.eh_proj.weight", m.BlockCount-1) {
			m.MTP = true
		}
	}
	m.NKVLayers = int64(len(kvBlocks))

	return m, nil
}

var ggmlTypes = map[int64]string{
	0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1",
	8: "q8_0", 9: "q8_1", 10: "q2_K", 11: "q3_K", 12: "q4_K", 13: "q5_K",
	14: "q6_K", 15: "q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
	19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
	29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
	40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
}

func ggmlTypeName(v int64) string {
	if n, ok := ggmlTypes[v]; ok {
		return n
	}
	return fmt.Sprintf("type-%d", v)
}

// kvLayers is the number of layers that materialize a kv cache. Hybrid
// models interleave linear-attention layers (ssm, gated delta, ...) that
// keep only constant-size state, so their per-token kv is a fraction of
// the whole block count; 0 from the tensor scan falls back to all blocks.
func (m *ggufModel) kvLayers() int64 {
	if m.NKVLayers > 0 {
		return m.NKVLayers
	}
	return m.BlockCount
}

// kvHeads is the per-layer kv head count (MHA falls back to the q head count).
func (m *ggufModel) kvHeads() int64 {
	if m.NKVHeads > 0 {
		return m.NKVHeads
	}
	return m.NHeads
}

// headDimK/headDimV are the K/V head dimensions: the explicit
// attention.key_length/value_length when the model states them (some
// architectures use a head dim that is not embd/heads), else the
// embd/heads fallback.
func (m *ggufModel) headDimK() int64 {
	if m.HeadDimK > 0 {
		return m.HeadDimK
	}
	return m.NEmbd / m.NHeads
}

func (m *ggufModel) headDimV() int64 {
	if m.HeadDimV > 0 {
		return m.HeadDimV
	}
	return m.NEmbd / m.NHeads
}

// kvBytesPerToken returns the KV cache size in bytes for one token at the
// given cache types ("f16", "q8_0", "q4_0"), K and V combined, all layers.
//
// This is an upper bound for sliding-window models: it charges every kv
// layer for the full context, while their windowed layers only keep
// SlidingWin tokens. `plan` is not affected (it takes sizes from fit-params
// probes); `scan` says so when it prints the estimate.
func (m *ggufModel) kvBytesPerToken(ck, cv string) (float64, error) {
	if m.kvHeads() <= 0 || m.NHeads <= 0 || m.NEmbd <= 0 {
		return 0, fmt.Errorf("model has no attention metadata to estimate KV size")
	}
	bK, err := kvBytesPerElem(ck)
	if err != nil {
		return 0, err
	}
	bV, err := kvBytesPerElem(cv)
	if err != nil {
		return 0, err
	}
	// bK covers the K cache, bV the V cache
	return float64(m.kvLayers()) * float64(m.kvHeads()) *
		(float64(m.headDimK())*bK + float64(m.headDimV())*bV), nil
}

// kvBytesPerElem returns KV-cache bytes per element (K or V) for a cache
// type, derived from the ggml quant block layout (weights + block scale,
// divided by elements per block). Must be float - integer division would
// collapse every quantized type to ~1.
func kvBytesPerElem(t string) (float64, error) {
	switch t {
	case "f32":
		return 4, nil
	case "f16", "bf16":
		return 2, nil
	case "q8_0": // d fp16 (2B) + qs[32] (32B) per 32
		return 34.0 / 32, nil
	case "q5_1": // dm fp16 (4B) + qh[4] (4B) + qs[16] (16B) per 32
		return 24.0 / 32, nil
	case "q5_0": // d fp16 (2B) + qh[4] (4B) + qs[16] (16B) per 32
		return 22.0 / 32, nil
	case "q4_1": // dm fp16 (4B) + qs[16] (16B) per 32
		return 20.0 / 32, nil
	case "q4_0", "iq4_nl": // d fp16 (2B) + qs[16] (16B) per 32: iq4_nl has the
		// same block layout (4.5 bits per weight), only a nonlinear codebook
		return 18.0 / 32, nil
	default:
		return 0, fmt.Errorf("unsupported cache type %q", t)
	}
}

// kvMiBFor returns the projected KV cache size in MiB for n tokens.
func (m *ggufModel) kvMiBFor(n int, ck, cv string) float64 {
	b, err := m.kvBytesPerToken(ck, cv)
	if err != nil {
		return -1
	}
	return b * float64(n) / (1024 * 1024)
}

func isHFRef(s string) bool {
	// "user/repo" or "user/repo:quant"; local paths are not refs
	if strings.Contains(s, ".gguf") || strings.Contains(s, ".ggmlf") {
		return false
	}
	if strings.ContainsAny(s, " \t") ||
		strings.HasPrefix(s, "/") || strings.HasPrefix(s, "./") ||
		strings.HasPrefix(s, "../") || strings.HasPrefix(s, "~") ||
		strings.Contains(s, ":\\") {
		return false
	}
	base := s
	if i := strings.LastIndex(s, ":"); i > 0 { // strip :quant
		base = s[:i]
	}
	parts := strings.Split(base, "/")
	return len(parts) == 2 && parts[0] != "" && parts[1] != ""
}
