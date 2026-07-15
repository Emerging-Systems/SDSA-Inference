/*
 * SDSA LBA Translation Layer
 *
 * Bridges Linux 4KB block-device LBAs to SDSA's variable-length CDC chunks.
 * Each 4KB sector is compressed into a sequence of extents; the LBA map
 * stores (lba_index → extent_list) with shared-mutex thread safety.
 */

#pragma once

#include "sdsa/dedup_engine.hpp"
#include "sdsa/sdsa_crypto.hpp"

#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

#define SDSA_SECTOR_SIZE      4096u
#define SDSA_FORMAT_VERSION    2u     /* bumped 1→2: 12B→24B nonce (XChaCha20) */
#define SDSA_EXTENT_IS_LITERAL  0x8000u  /* bit 15 in dict_index: raw data, not reference */
#define SDSA_EXTENT_IS_TENSOR   0x2000u  /* bit 13: 16-bit XOR cascade, GGUF-aware    */

/* ==================================================================
 * Extent — one compressed chunk on "disk"
 * ================================================================== */

typedef struct {
    uint16_t dict_index;            /* dictionary slot [0..767]            */
    uint8_t  sparse_len;            /* encrypted sparse delta length       */
    uint8_t  ciphertext[SDSA_SPARSE_MAX];   /* encrypted sparse delta      */
    uint8_t  mac[SDSA_CRYPTO_MAC_SIZE];     /* Poly1305 tag                */
    uint8_t  nonce[SDSA_CRYPTO_NONCE_SIZE]; /* unique per chunk            */
    uint16_t raw_len;               /* original CDC chunk length (1..64)   */
} sdsa_extent_t;

/* ==================================================================
 * LBA Map  (opaque, thread-safe)
 * ================================================================== */

typedef struct sdsa_lba_map_s sdsa_lba_map_t;

/*
 * Allocate an empty LBA mapping table.
 * Returns nullptr on allocation failure.
 */
sdsa_lba_map_t *sdsa_lba_map_create(void);

/*
 * Destroy the map and free all extent data.
 */
void sdsa_lba_map_destroy(sdsa_lba_map_t *map);

/* ==================================================================
 * Sector I/O
 * ================================================================== */

/*
 * Write a 4KB sector.
 *
 *   1. CDC-chunks the 4096-byte sector.
 *   2. Each chunk: zero-pad to 64B, sdsa_process(), auto-train if novel.
 *   3. Encrypts each sparse delta with ChaCha20-Poly1305.
 *   4. Builds an extent per chunk, stores in the LBA map under lba_index.
 *
 * Nonces are deterministic: lba_index (8B LE) || chunk_seq (4B LE).
 *
 * Returns 0 on success, -1 on engine/crypto failure.
 */
int sdsa_write_sector(sdsa_engine_t *engine,
                      sdsa_stream_t *stream,
                      const uint8_t master_key[SDSA_CRYPTO_KEY_SIZE],
                      sdsa_lba_map_t *map,
                      uint64_t lba_index,
                      const uint8_t sector[SDSA_SECTOR_SIZE]);

/*
 * Read a 4KB sector.
 *
 *   1. Looks up lba_index in the map.
 *   2. Unwritten LBAs return all zeros (thin provisioning).
 *   3. For each extent: decrypt MAC-tagged ciphertext, decode sparse delta,
 *      reconstruct the 64B block from the dictionary, extract raw_len bytes.
 *   4. Concatenates all chunk payloads into sector_out.
 *
 * Returns 0 on success, -2 on MAC failure, -3 on size overflow,
 *         -5 (EIO) on sector-size mismatch (offset != 4096).
 */
int sdsa_read_sector(sdsa_engine_t *engine,
                     const uint8_t master_key[SDSA_CRYPTO_KEY_SIZE],
                     const sdsa_lba_map_t *map,
                     uint64_t lba_index,
                     uint8_t sector_out[SDSA_SECTOR_SIZE]);

#ifdef __cplusplus
}
#endif