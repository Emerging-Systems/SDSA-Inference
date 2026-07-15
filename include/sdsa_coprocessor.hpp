/*
 * SDSA Active Tensor Coprocessor — Compute-in-Storage via Virtual Mailbox
 *
 * The host writes an activation vector (4KB, 2048×int16_t) to magic
 * LBA 0xFFFFFFF0, then writes {start_lba, count} to 0xFFFFFFF1 to
 * trigger computation.  The coprocessor iterates the tensor extents
 * in the target LBA range, decodes the 16-bit weights on-device, and
 * computes sparse SIMD dot products — returning only the result
 * vector (one float32 per row) when the host reads LBA 0xFFFFFFF0.
 */
#pragma once

#include <cstdint>
#include <cstddef>

/* Opaque handle (defined in .cpp). */
typedef struct sdsa_coprocessor_s sdsa_coprocessor_t;

/* Forward-declared types from sibling headers. */
typedef struct sdsa_engine_s sdsa_engine_t;
typedef struct sdsa_lba_map_s sdsa_lba_map_t;
typedef struct sdsa_tensor_store_s sdsa_tensor_store_t;

/* Magic LBA addresses — live outside the storage address space
 * so they never collide with real data sectors. */
#define SDSA_MAILBOX_ACTIVATION 0xFFFFFFF0u  /* write: load act. vector; read: fetch results */
#define SDSA_MAILBOX_COMMAND    0xFFFFFFF1u  /* write: {start_lba:u64, count:u64} → triggers compute */
#define SDSA_MAILBOX_STATUS     0xFFFFFFF2u  /* read:  returns coprocessor status word       */

/* Coprocessor status flags (returned by a read of MAILBOX_STATUS). */
#define SDSA_COPROC_IDLE        0x00u
#define SDSA_COPROC_BUSY        0x01u
#define SDSA_COPROC_DONE        0x02u
#define SDSA_COPROC_ERR_NOACT   0x04u  /* no activation vector loaded */
#define SDSA_COPROC_ERR_RANGE   0x08u  /* invalid LBA range           */

/* Max results: one float32 per output row.
 * 16384 results = 64 KB (bumped from 1024 for scale testing). */
#define SDSA_COPROC_MAX_RESULTS 16384u

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Lifecycle ---- */

sdsa_coprocessor_t *sdsa_coprocessor_create(void);
void                sdsa_coprocessor_destroy(sdsa_coprocessor_t *cp);

/* Set the tensor store for fast iteration (1 decrypt per sector vs 64).
 * If set, execute() uses the store; if NULL, falls back to LBA map reads. */
void sdsa_coprocessor_set_tensor_store(sdsa_coprocessor_t *cp,
                                        sdsa_tensor_store_t *ts);

/* Set number of parallel worker threads.
 *   n > 0  → use exactly n threads
 *   n = 0  → use hardware_concurrency()
 *   n < 0  → auto-adaptive: probe /proc/loadavg and use only idle cores
 * Call before sdsa_coprocessor_execute.  Default: -1 (adaptive). */
void sdsa_coprocessor_set_threads(sdsa_coprocessor_t *cp, int n);

/* ---- Activation vector operations ---- */

/* Load a 4KB activation vector (2048×int16_t from host memory). */
int  sdsa_coprocessor_load_activation(sdsa_coprocessor_t *cp,
                                      const uint8_t *buf);

/* ---- Command / execution ---- */

/* Write the command register (16 bytes: start_lba | count, LE u64×2).
 * Returns 0 on success, -1 if activation not loaded.              */
int  sdsa_coprocessor_write_command(sdsa_coprocessor_t *cp,
                                    const uint8_t *cmd /* 16 bytes */);

/* Trigger the compute pipeline: for each LBA in [start, start+count),
 * read the tensor sector → decode 64 weight blocks → compute dot
 * product of each row against the activation vector → store float32
 * result.  Results accumulate in the internal result buffer.
 *
 * Returns 0 on success, -1 on error, or the number of results
 * computed (positive). */
int  sdsa_coprocessor_execute(sdsa_coprocessor_t *cp,
                              sdsa_engine_t      *engine,
                              const uint8_t      *master_key,
                              sdsa_lba_map_t     *map);

/* ---- Result retrieval ---- */

/* Copy up to 4KB of result floats to *buf.  Returns bytes copied. */
int  sdsa_coprocessor_read_results(sdsa_coprocessor_t *cp,
                                   uint8_t *buf, size_t buf_max);

/* Return status byte (see SDSA_COPROC_*). */
uint8_t sdsa_coprocessor_status(const sdsa_coprocessor_t *cp);

/* ---- SIMD dot-product (exposed for testing) ---- */

/* Compute int16 dot product: sum(weights[i] * acts[i]) for i < n.
 * Uses SSE _mm_madd_epi16 with int64 accumulation.
 * n must be a multiple of 8.  Result is exact int64 → float64 cast. */
double sdsa_coprocessor_dot_i16_simd(const int16_t *weights,
                                     const int16_t *acts,
                                     int n);

#ifdef __cplusplus
}
#endif