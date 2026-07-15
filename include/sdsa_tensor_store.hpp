/*
 * SDSA Tensor Store — sector-level bulk storage for GGUF / AI models
 *
 * Problem: storing each 64-byte tensor block as a separate sdsa_extent_t
 * inflates metadata 3× (105B struct + unordered_map node per block).
 * A 4KB sector has 64 blocks → 64 extents → ~12KB overhead.
 *
 * Solution: compress all 64 blocks of a 4KB sector into ONE encrypted
 * blob with ONE MAC and ONE nonce.  Per-sector overhead drops from
 * ~12KB to ~30 bytes, making 20GB+ models viable on consumer hardware.
 *
 *   Per sector:  [mac:16] [nonce:12] [clen:2] [ciphertext:≤8192]
 *   Total:      30 + compressed_size bytes  (vs ~12KB before)
 */
#pragma once

#include <cstdint>
#include <cstddef>

/* Forward declarations. */
typedef struct sdsa_engine_s sdsa_engine_t;
typedef struct sdsa_tensor_store_s sdsa_tensor_store_t;

#define SDSA_TENSOR_STORE_SECTOR_SIZE   4096u
#define SDSA_TENSOR_STORE_COMPRESSED_MAX 8192u  /* worst case: 2 + 2047*3 + 1 */

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Lifecycle ---- */

sdsa_tensor_store_t *sdsa_tensor_store_create(void);
void                 sdsa_tensor_store_destroy(sdsa_tensor_store_t *ts);

/* ---- Write ---- */

/* Compress + encrypt + store one 4096-byte sector.
 * Returns 0 on success, -1 on error.  Thread-safe (internal mutex). */
int sdsa_tensor_store_write(sdsa_tensor_store_t *ts,
                            const uint8_t *master_key,
                            uint64_t lba_index,
                            const uint8_t sector[SDSA_TENSOR_STORE_SECTOR_SIZE]);

/* ---- Read (for coprocessor) ---- */

/* Decrypt + decompress one sector into *sector_out (4096 bytes).
 * Returns 0 on success, -1 if not found or MAC mismatch. */
int sdsa_tensor_store_read(sdsa_tensor_store_t *ts,
                           const uint8_t *master_key,
                           uint64_t lba_index,
                           uint8_t sector_out[SDSA_TENSOR_STORE_SECTOR_SIZE]);

/* ---- Iteration (for coprocessor, with per-row callback) ---- */

/* Callback: receives the decompressed 4096-byte sector of int16_t weights
 * and the 0-based row index within the range.  Return 0 to continue,
 * non-zero to abort. */
typedef int (*sdsa_tensor_row_cb)(void *ctx, uint64_t row_index,
                                  const int16_t *weights /* 2048 elements */);

/* Iterate LBAs [start, start+count) calling cb for each found sector.
 * Returns number of rows processed, or -1 on fatal error. */
int sdsa_tensor_store_iterate(sdsa_tensor_store_t *ts,
                              const uint8_t *master_key,
                              uint64_t start_lba,
                              uint64_t count,
                              sdsa_tensor_row_cb cb,
                              void *ctx);

/* ---- Stats ---- */

/* Return number of stored sectors. */
uint64_t sdsa_tensor_store_count(const sdsa_tensor_store_t *ts);

/* Return total compressed bytes stored. */
uint64_t sdsa_tensor_store_bytes(const sdsa_tensor_store_t *ts);

#ifdef __cplusplus
}
#endif