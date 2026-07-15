/*
 * SDSA — Software-Defined Storage Accelerator
 * Inline Deduplication and Delta-Compression Engine
 *   temporal-delta + entropy-bypass edition
 *
 * Target: x86_64 Linux, SSE4.1 minimum, pthreads.
 */

#pragma once

#include <cstdint>
#include <cstddef>
#include <immintrin.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants
 * ========================================================================= */

#define SDSA_DICT_SIZE       49152u
#define SDSA_SLOT_SIZE       64u
#define SDSA_NUM_SLOTS       768u
#define SDSA_CACHE_LINE      64u
#define SDSA_CONTEXT_WINDOW  64u
#define SDSA_CANDIDATES      16u
#define SDSA_NEAR_THRESHOLD  256u
#define SDSA_SPARSE_MAX      72u
#define SDSA_TRAIN_LOCKS     64u
#define SDSA_SECTOR_SIZE     4096u
#define SDSA_L2_SLOTS        8192u   /* L2 spill cache: 512 KB (8192 × 64B) */
#define SDSA_L2_PROBE_MAX    8u      /* linear probe attempts for L2 lookup */

#define SDSA_DICT_INDEX_TEMPORAL  0x4FFFu  /* sentinel: use temporal delta (avoids 0x2000 tensor + 0x8000 literal) */

#define SDSA_FLAG_EXACT_MATCH    (1u << 0)
#define SDSA_FLAG_NEAR_MATCH     (1u << 1)
#define SDSA_FLAG_NO_MATCH       (1u << 2)
#define SDSA_FLAG_DICT_LOCKED    (1u << 3)
#define SDSA_FLAG_TEMPORAL_MATCH (1u << 4)  /* XOR'd against prev_block       */
#define SDSA_FLAG_L2_NEAR        (1u << 5)  /* L2 spill-cache near/exact match */

/* =========================================================================
 * Public types
 * ========================================================================= */

typedef struct {
    uint32_t flags;
    uint16_t dict_index;
    uint8_t  sparse_delta[SDSA_SPARSE_MAX];
    uint8_t  sparse_len;
    uint16_t diff_bits;
} sdsa_result_t;

/*
 * Per-stream context accumulator.
 *   prev_block / prev_valid support temporal differential encoding:
 *   each incoming block is XOR'd against the previous block in the
 *   same stream; if the temporal delta is sparser than the dictionary
 *   best-match, the temporal path is taken.
 */
typedef struct {
    uint8_t  ctx_buf[SDSA_CONTEXT_WINDOW];
    uint32_t ctx_pos;
    int      ctx_warm;
    uint8_t  prev_block[SDSA_SLOT_SIZE];
    int      prev_valid;
} sdsa_stream_t;

typedef struct sdsa_engine_s sdsa_engine_t;

typedef int (*sdsa_output_cb_t)(void *ctx, const sdsa_result_t *res,
                                 const uint8_t *raw_chunk, size_t raw_len);

/* =========================================================================
 * Stream API
 * ========================================================================= */

static inline void sdsa_stream_init(sdsa_stream_t *stream) {
    __builtin_memset(stream, 0, sizeof(*stream));
}

/* =========================================================================
 * Engine API
 * ========================================================================= */

int  sdsa_init(sdsa_engine_t **engine, const char *dict_filepath);
void sdsa_shutdown(sdsa_engine_t *engine);

void sdsa_process(sdsa_engine_t *engine, sdsa_stream_t *stream,
                  const uint8_t block[SDSA_SLOT_SIZE],
                  sdsa_result_t *result);

int  sdsa_compress(sdsa_engine_t *engine, sdsa_stream_t *stream,
                   const uint8_t *src, size_t srclen,
                   sdsa_output_cb_t cb, void *ctx);

void sdsa_train(sdsa_engine_t *engine,
                const uint8_t *data, size_t len);

void sdsa_reset_context(sdsa_stream_t *stream);

int  sdsa_reconstruct(const sdsa_engine_t *engine,
                      uint16_t dict_index,
                      const uint8_t delta[SDSA_SLOT_SIZE],
                      uint8_t out[SDSA_SLOT_SIZE]);

/* Reconstruct from L2 spill cache — same as sdsa_reconstruct but reads
 * the reference block from the L2 dictionary instead of L1.  l2_index
 * must be < SDSA_L2_SLOTS. */
int  sdsa_reconstruct_l2(const sdsa_engine_t *engine,
                         uint32_t l2_index,
                         const uint8_t delta[SDSA_SLOT_SIZE],
                         uint8_t out[SDSA_SLOT_SIZE]);

int  sdsa_reconstruct_sparse(const sdsa_engine_t *engine,
                             uint16_t dict_index,
                             const uint8_t *sparse_delta,
                             uint8_t  sparse_len,
                             uint8_t out[SDSA_SLOT_SIZE]);

uint8_t sdsa_encode_sparse_delta(const uint8_t raw_delta[SDSA_SLOT_SIZE],
                                  uint8_t sparse_out[SDSA_SPARSE_MAX]);
void sdsa_decode_sparse_delta(const uint8_t *sparse_in,
                               uint8_t delta_out[SDSA_SLOT_SIZE]);

/*
 * Entropy heuristic — returns 1 if data appears incompressible.
 * Samples the first 256 bytes; if >128 unique byte values appear
 * (>50% uniqueness), the data is likely encrypted/random/compressed.
 */
int  sdsa_is_entropic(const uint8_t *data, size_t len);

const uint8_t *sdsa_debug_dict(const sdsa_engine_t *engine);

/*
 * Reference-counting for safe caliper eviction.
 * The roaming caliper must only overwrite dictionary slots that have
 * zero active references from the LBA map.  These functions are called
 * by sdsa_write_sector when extents are added/removed.
 */
void     sdsa_refcount_inc(sdsa_engine_t *eng, uint32_t slot);
void     sdsa_refcount_dec(sdsa_engine_t *eng, uint32_t slot);
int      sdsa_refcount_is_zero(sdsa_engine_t *eng, uint32_t slot);

/* L2 refcount management — separate namespace from L1 (indices 0..8191). */
void     sdsa_refcount_inc_l2(sdsa_engine_t *eng, uint32_t l2_slot);
void     sdsa_refcount_dec_l2(sdsa_engine_t *eng, uint32_t l2_slot);
int      sdsa_refcount_is_zero_l2(sdsa_engine_t *eng, uint32_t l2_slot);

#ifdef __cplusplus
}
#endif