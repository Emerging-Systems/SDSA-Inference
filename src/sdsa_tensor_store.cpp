/*
 * SDSA Tensor Store — implementation
 */
#include "sdsa/sdsa_tensor_store.hpp"
#include "sdsa/sdsa_crypto.hpp"

#include <shared_mutex>
#include <mutex>
#include <unordered_map>
#include <cstring>
#include <cstdlib>
#include <sodium.h>

/* ==================================================================
 * Compressed sector entry
 * ================================================================== */

struct tensor_sector_entry {
    uint8_t  mac[SDSA_CRYPTO_MAC_SIZE];
    uint8_t  nonce[SDSA_CRYPTO_NONCE_SIZE];
    uint16_t compressed_len;
    uint8_t  ciphertext[SDSA_TENSOR_STORE_COMPRESSED_MAX];
};

/* ==================================================================
 * Store internals
 * ================================================================== */

struct sdsa_tensor_store_s {
    mutable std::shared_mutex                            mutex;
    std::unordered_map<uint64_t, tensor_sector_entry>    sectors;
    uint64_t                                             total_bytes;
};

/* ==================================================================
 * Tensor encoder:  compress 4096 bytes (2048 int16) → packed buffer
 *
 * Format:  [first_val:2] [run_byte:1][delta:2]... [0x00 terminator]
 *
 *   run_byte = 0 → single non-zero uint16_t delta follows
 *   run_byte = N (1..255) → N zero-deltas then uint16_t delta
 *   terminator = run_byte 0 with no more data
 *
 * Returns compressed length, or -1 on overflow.
 * ================================================================== */

static int tensor_compress_sector(const uint8_t *raw,
                                   uint8_t *out, size_t out_max) {
    const uint16_t *words = (const uint16_t *)raw;
    uint16_t prev = words[0];
    memcpy(out, &prev, 2);
    int pos = 2;
    int zrun = 0;

    for (int i = 1; i < 2048; i++) {
        uint16_t delta = words[i] ^ prev;
        prev = words[i];

        if (delta == 0) {
            zrun++;
            if (zrun == 255) {
                if (pos + 3 > (int)out_max) return -1;
                out[pos++] = (uint8_t)zrun;
                out[pos++] = 0; out[pos++] = 0;
                zrun = 0;
            }
        } else {
            if (zrun > 0) {
                if (pos + 3 > (int)out_max) return -1;
                out[pos++] = (uint8_t)zrun;
                out[pos++] = 0; out[pos++] = 0;
                zrun = 0;
            }
            if (pos + 3 > (int)out_max) return -1;
            out[pos++] = 0;   /* single delta */
            memcpy(out + pos, &delta, 2); pos += 2;
        }
    }
    if (zrun > 0) {
        if (pos + 3 > (int)out_max) return -1;
        out[pos++] = (uint8_t)zrun;
        out[pos++] = 0; out[pos++] = 0;
    }
    out[pos++] = 0;  /* terminator */
    return pos;
}

/* ==================================================================
 * Tensor decompressor: reverse the zero-run XOR cascade
 * ================================================================== */

static int tensor_decompress_sector(const uint8_t *in, int in_len,
                                     uint8_t *out /* 4096 bytes */) {
    uint16_t *words = (uint16_t *)out;
    if (in_len < 2) return -1;
    memcpy(&words[0], in, 2);
    int ipos = 2, wpos = 1;

    while (ipos < in_len && wpos < 2048) {
        uint8_t run = in[ipos++];
        if (run == 0 && ipos >= in_len) break;  /* terminator */

        uint16_t delta;
        if (ipos + 2 > in_len) return -1;
        memcpy(&delta, in + ipos, 2); ipos += 2;

        if (run > 0) {
            for (int k = 0; k < run && wpos < 2048; k++, wpos++)
                words[wpos] = words[wpos - 1];
        }
        if (wpos < 2048) {
            words[wpos] = words[wpos - 1] ^ delta;
            wpos++;
        }
    }
    return (wpos == 2048) ? 0 : -1;
}

/* ==================================================================
 * Lifecycle
 * ================================================================== */

sdsa_tensor_store_t *sdsa_tensor_store_create(void) {
    auto *ts = new (std::nothrow) sdsa_tensor_store_s;
    if (ts) ts->total_bytes = 0;
    return ts;
}

void sdsa_tensor_store_destroy(sdsa_tensor_store_t *ts) {
    delete ts;
}

/* ==================================================================
 * Write
 * ================================================================== */

int sdsa_tensor_store_write(sdsa_tensor_store_t *ts,
                            const uint8_t *master_key,
                            uint64_t lba_index,
                            const uint8_t sector[SDSA_TENSOR_STORE_SECTOR_SIZE]) {
    if (!ts || !master_key || !sector) return -1;

    /* Step 1: compress the sector (XOR cascade + zero-run encoding). */
    uint8_t compressed[SDSA_TENSOR_STORE_COMPRESSED_MAX];
    int clen = tensor_compress_sector(sector, compressed, sizeof(compressed));
    if (clen < 0 || clen > (int)sizeof(compressed)) return -1;

    /* Step 2: encrypt the compressed blob (one MAC, one nonce per sector). */
    uint8_t nonce[SDSA_CRYPTO_NONCE_SIZE];
    randombytes_buf(nonce, SDSA_CRYPTO_NONCE_SIZE);

    uint8_t ct[SDSA_TENSOR_STORE_COMPRESSED_MAX];
    uint8_t mac[SDSA_CRYPTO_MAC_SIZE];
    if (sdsa_crypto_encrypt_sparse(master_key, compressed, (uint8_t)clen,
                                    ct, mac, nonce) != 0)
        return -1;

    /* Step 3: store the entry. */
    tensor_sector_entry entry;
    memcpy(entry.mac,   mac,   sizeof(mac));
    memcpy(entry.nonce, nonce, sizeof(nonce));
    entry.compressed_len = (uint16_t)clen;
    memcpy(entry.ciphertext, ct, (size_t)clen);

    {
        std::unique_lock lock(ts->mutex);
        ts->sectors[lba_index] = entry;
        ts->total_bytes += sizeof(entry.mac) + sizeof(entry.nonce)
                         + sizeof(entry.compressed_len) + (size_t)clen;
    }

    return 0;
}

/* ==================================================================
 * Read (single sector)
 * ================================================================== */

int sdsa_tensor_store_read(sdsa_tensor_store_t *ts,
                           const uint8_t *master_key,
                           uint64_t lba_index,
                           uint8_t sector_out[SDSA_TENSOR_STORE_SECTOR_SIZE]) {
    if (!ts || !master_key || !sector_out) return -1;

    std::shared_lock lock(ts->mutex);
    auto it = ts->sectors.find(lba_index);
    if (it == ts->sectors.end()) return -1;

    const auto &e = it->second;

    /* Decrypt. */
    uint8_t compressed[SDSA_TENSOR_STORE_COMPRESSED_MAX];
    if (sdsa_crypto_decrypt_sparse(master_key,
                                    e.ciphertext, e.compressed_len,
                                    e.mac, e.nonce,
                                    compressed) != 0)
        return -2;

    /* Decompress. */
    return tensor_decompress_sector(compressed, e.compressed_len, sector_out);
}

/* ==================================================================
 * Iterate (for coprocessor)
 * ================================================================== */

int sdsa_tensor_store_iterate(sdsa_tensor_store_t *ts,
                              const uint8_t *master_key,
                              uint64_t start_lba,
                              uint64_t count,
                              sdsa_tensor_row_cb cb,
                              void *ctx) {
    if (!ts || !master_key || !cb) return -1;

    uint8_t sector[SDSA_TENSOR_STORE_SECTOR_SIZE];
    int processed = 0;

    for (uint64_t lba = start_lba; lba < start_lba + count; lba++) {
        if (sdsa_tensor_store_read(ts, master_key, lba, sector) != 0)
            continue;  /* skip unwritten LBAs */

        int rc = cb(ctx, lba - start_lba, (const int16_t *)sector);
        if (rc != 0) break;
        processed++;
    }

    return processed;
}

/* ==================================================================
 * Stats
 * ================================================================== */

uint64_t sdsa_tensor_store_count(const sdsa_tensor_store_t *ts) {
    if (!ts) return 0;
    std::shared_lock lock(ts->mutex);
    return (uint64_t)ts->sectors.size();
}

uint64_t sdsa_tensor_store_bytes(const sdsa_tensor_store_t *ts) {
    if (!ts) return 0;
    std::shared_lock lock(ts->mutex);
    return ts->total_bytes;
}