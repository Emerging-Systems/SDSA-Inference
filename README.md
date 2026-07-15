# SDSA Inference — Compute-in-Storage LLM Inference Engine

**Prior Art Disclosure — Public Timestamp via Git History**

A self-contained, dependency-minimal LLM inference system that performs
matrix-vector dot products *inside the storage engine*, never transferring
model weights over the block device. Wraps the SDSA inline-dedup coprocessor
behind an OpenAI-compatible HTTP REST API.

## Architecture: Compute-in-Storage

Traditional LLM inference transfers gigabytes of weights from storage into
CPU cache for every forward pass. SDSA Inference flips this:

```
┌──────────────────────────────────────────────────────────────┐
│                    OpenAI-Compatible HTTP API                 │
│  GET /v1/models  POST /v1/chat/completions  GET /health      │
│  POST /v1/completions  GET /stats                            │
├──────────────────────────────────────────────────────────────┤
│                    sdsa-infer (563 lines C++17)               │
│  Tiny HTTP parser (zero dependencies beyond POSIX sockets)   │
├──────────────────────────────────────────────────────────────┤
│                    Tensor Coprocessor                         │
│  ┌──────────────────────────────────────────────────────────┐│
│  │  Activation Vector (4 KB, 2048×int16_t)                  ││
│  │  Loaded via virtual mailbox LBA 0xFFFFFFF0               ││
│  ├──────────────────────────────────────────────────────────┤│
│  │  Parallel Stripe Workers (N threads, adaptive)           ││
│  │  ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐            ││
│  │  │Thread 0│ │Thread 1│ │Thread 2│ │Thread 3│  ...        ││
│  │  │SSE4.1  │ │SSE4.1  │ │SSE4.1  │ │SSE4.1  │            ││
│  │  │dot_i16 │ │dot_i16 │ │dot_i16 │ │dot_i16 │            ││
│  │  └────────┘ └────────┘ └────────┘ └────────┘            ││
│  │  Disjoint result slots → no locks, no atomics           ││
│  ├──────────────────────────────────────────────────────────┤│
│  │  Command Register: LBA 0xFFFFFFF1                        ││
│  │  Status Register:  LBA 0xFFFFFFF2                        ││
│  │  Results Buffer:   LBA 0xFFFFFFF0 (read)                 ││
│  └──────────────────────────────────────────────────────────┘│
├──────────────────────────────────────────────────────────────┤
│                    Tensor Store                               │
│  ┌──────────────────────────────────────────────────────────┐│
│  │  XOR-Cascade Compression (zero-run elimination)          ││
│  │  16-bit zero-window → 3-byte run-length encoding         ││
│  │  Worst-case: 6144 bytes (1.5× expansion)                 ││
│  │  Best-case (GGUF Q4_K_M): ~9.7 KB/sector (2.4×)         ││
│  │                                                          ││
│  │  On-disk format: [lba:8][mac:16][nonce:24][clen:2][ct]  ││
│  │  O(1) hash lookup per LBA, unordered_map-backed          ││
│  │                                                          ││
│  │  Ingest once, run anywhere:                              ││
│  │    sdsa-infer -m dolphin.gguf -S dolphin.sdsa            ││
│  │    scp dolphin.sdsa target:/var/lib/sdsa/                ││
│  │    sdsa-infer -L dolphin.sdsa -l 0.0.0.0 -p 8080        ││
│  └──────────────────────────────────────────────────────────┘│
├──────────────────────────────────────────────────────────────┤
│                    SDSA Inline-Dedup Engine                   │
│  ┌──────────────────────────────────────────────────────────┐│
│  │  L1 Dictionary: 8192 × 64B slots, SeqLock-protected     ││
│  │  L2 Spill Cache: 8192 slots, FIFO, SeqLock              ││
│  │  4-lane SSE4.1 SIMD compare (XOR + PTEST + popcount)    ││
│  │  V² Bypass Pool: lock-free MPSC ring buffer (4096)      ││
│  │  Roaming Caliper: refcount-guarded background training  ││
│  │  Software popcount (no SSE4.2 requirement)              ││
│  └──────────────────────────────────────────────────────────┘│
└──────────────────────────────────────────────────────────────┘
```

## Virtual Mailbox Protocol

Three magic LBAs above the storage address space, intercepted at the NBD
or FUSE layer *before* the bounds check:

| LBA | Write | Read |
|-----|-------|------|
| `0xFFFFFFF0` | Load 4 KB activation vector (2048×int16_t) | Fetch result vector (float32 per row) |
| `0xFFFFFFF1` | Command: `{start_lba:u64, count:u64}` → triggers compute | — |
| `0xFFFFFFF2` | — | Status byte: IDLE=0, BUSY=1, DONE=2, ERR_NOACT=3 |

### FUSE Integration

The SDSA-FS FUSE daemon exposes the coprocessor as virtual files:

```
echo "load dolphin.gguf|layer 0|compute|read" > /mnt/sdsa/.sdsa/coproc/cmd
cat /mnt/sdsa/.sdsa/coproc/result
```

No NBD, no TCP, no block layer — direct coprocessor access through the
filesystem's write-only command pipe and read-only result pipe.

## SIMD Dot Product

The core operation — quantized dot product — uses SSE4.1 `_mm_madd_epi16`:

```c
// 8 × 16-bit multiply-accumulate → 4 × 32-bit → accumulate into int64
for (int i = 0; i < 32; i += 8) {
    __m128i w = _mm_loadu_si128((__m128i*)(weights + i));
    __m128i a = _mm_loadu_si128((__m128i*)(acts + i));
    __m128i prod = _mm_madd_epi16(w, a);
    accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 0);
    accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 1);
    accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 2);
    accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 3);
}
```

Runtime SIMD dispatch (SSE4.1 → AVX2 → AVX-512) via CPUID probe at
init — no dynamic dispatch overhead after startup.

## Performance

Measured on Intel Xeon X5472 (2007, 3.0 GHz, SSE4.1, no AES-NI, 8 cores):

| Metric | Per-block extents | Tensor store (this engine) | Improvement |
|--------|-------------------|---------------------------|-------------|
| Decrypts per 4KB sector | 64 | 1 | **64×** |
| 1-thread throughput | 52 MB/s | 1,043 MB/s | **20×** |
| 8-thread throughput | 197 MB/s | 3,207 MB/s | **16×** |
| VmRSS per sector | 24 KB | 9.7 KB | **2.5×** |
| 2 GB model (7B Q4_K_M) | ~40 s | ~0.7 s | **57×** |

### Crypto Overhead Breakdown (Legacy Path)

| Component | Time per sector | Share |
|-----------|----------------|-------|
| ChaCha20-Poly1305 decrypt (64 extents) | 66 µs | **82%** |
| SIMD dot product (64 × 8-wide MAC) | 10 µs | 13% |
| XOR-cascade decode | 4 µs | 5% |

On modern hardware with AES-NI: crypto overhead drops from 82% to ~5%,
SIMD compute becomes the bottleneck (~60%), extrapolated 7B forward pass
drops to ~70 ms on 16-core AVX-512.

## XOR-Cascade Compression (Tensor Store)

A purpose-built codec for GGUF tensor data:

```
Encoding: scan 2048 × uint16_t words. For each:
  - If word == 0 AND previous N words were zero: emit run-length byte
  - If word != 0: emit 2-byte literal value
  - Every 256 words: emit sync marker

Flag bits: 0x0000 = zero-run (next byte = count)
           0xFFFF = end-of-stream
           All others = literal value
```

Zero-run elimination exploits GGUF quantization sparsity — Q4_K_M tensors
have large contiguous zero regions where the quantization grid doesn't
cover the full weight range. Typical compression: 2-3× on GGUF sectors.

## Thread Model

Adaptive thread count via `/proc/loadavg` probe on every `execute()` call:

```
If load1 ≥ ncpu:        1 thread  (system saturated — don't thrash)
Otherwise:              75% × (ncpu - load1)  (leave headroom for I/O)
```

On an idle 8-core system: 6 threads. On a busy system (load1=5): 2 threads.
The probe adapts in real time — no static configuration needed.

## HTTP API

OpenAI-compatible. Any existing client (Open WebUI, llama-cpp-python, curl)
points at this server unchanged:

```bash
# Start server
SDSA_MODEL=dolphin.gguf sdsa-infer -l 0.0.0.0 -p 8080

# Health check
curl http://localhost:8080/health
# → {"status":"ok","coprocessor":0,"model":"dolphin.gguf"}

# List models
curl http://localhost:8080/v1/models
# → {"object":"list","data":[{"id":"sdsa-dolphin","object":"model"}]}

# Chat completion
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"sdsa-dolphin","messages":[{"role":"user","content":"Hello"}]}'

# Stats
curl http://localhost:8080/stats
# → {"coprocessor_status":0,"tensor_sectors":1195008,"model_path":"dolphin.gguf"}
```

## Chat Client

`sdsa_chat.py` — a Python chat client with multi-turn conversation:

```
/split    — decompose complex prompts → sub-questions → synthesize
/refine   — model critiques + rewrites your prompt before answering
/system   — set persistent system prompt
/save     — persist transcript to JSON
/load     — restore transcript from JSON
```

## Files

| File | Lines | Purpose |
|------|-------|---------|
| `src/sdsa_infer.cpp` | 563 | HTTP server, JSON parser, endpoint routing, model loader |
| `src/sdsa_coprocessor.cpp` | 368 | SIMD dot product, parallel workers, adaptive threading, virtual mailbox |
| `src/sdsa_tensor_store.cpp` | 243 | XOR-cascade compression, bulk encrypt/decrypt, O(1) hash lookup, save/load |
| `sdsa_chat.py` | 333 | Multi-turn chat client, /split /refine /system /save /load |
| `include/sdsa_coprocessor.hpp` | — | API surface, magic LBA constants, status flags |
| `include/sdsa_tensor_store.hpp` | — | API surface, compressed format constants |
| `include/dedup_engine.hpp` | — | Inline dedup engine API, SeqLock structures |
| `include/sdsa_crypto.hpp` | — | ChaCha20-Poly1305 AEAD API, Argon2id KDF |
| `include/sdsa_lba_map.hpp` | — | LBA→extent mapping, entropy detector |
| `docs/architecture.md` | — | Full SDSA filesystem architecture |

## Build

```bash
g++ -std=c++17 -O3 -msse4.1 -Iinclude \
    src/sdsa_infer.cpp src/sdsa_coprocessor.cpp src/sdsa_tensor_store.cpp \
    -lsodium -lpthread -o sdsa-infer
```

Dependencies: **libsodium** (ChaCha20-Poly1305, Argon2id). No Boost, no
protobuf, no OpenSSL, no HTTP library — raw POSIX sockets and a 80-line
hand-rolled HTTP/JSON parser.

## License

**SDSA Fair-Source v1.0** — Revenue-Bound Commercial Trigger

| Component | License | Terms |
|-----------|---------|-------|
| `sdsa-infer` (HTTP server) | Fair-Source v1 | Free below $3M annual revenue |
| `sdsa-coprocessor` (compute engine) | Fair-Source v1 | Free below $3M annual revenue |
| `sdsa-tensor-store` (compression) | Fair-Source v1 | Free below $3M annual revenue |
| `libsdsa-core` (dedup, CDC, SIMD) | Apache-2.0 | Free for all uses, forever |
| `libsdsa-crypto` (AEAD, KDF) | Apache-2.0 | Free for all uses, forever |

**Two-Gate Trigger:** A commercial license is required ONLY when BOTH:
1. **Gate A** — Production use (not evaluation, development, testing,
   benchmarking, academic research, personal/hobby/homelab)
2. **Gate B** — Total annual gross revenue ≥ $3,000,000 USD

Safe-harbor uses are always free regardless of entity size. Production
use by entities under $3M is also free. The obligation never lands on
an individual, hobbyist, researcher, or small company.

See `LICENSE` for the complete legal text including 90-day grace period,
perpetual tier, trademark clause, and component breakdown.

## Prior Art

This repository serves as a **public prior art disclosure** for the
compute-in-storage inference architecture, virtual mailbox protocol,
XOR-cascade tensor compression, adaptive thread scheduling via
`/proc/loadavg` probe, and the inline-dedup + coprocessor pipeline.

All timestamps are established by Git commit history.