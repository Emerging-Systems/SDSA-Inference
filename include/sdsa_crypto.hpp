/*
 * SDSA Cryptographic Layer — Authenticated encryption at rest
 * (Argon2id key derivation + XChaCha20-Poly1305 AEAD)
 *
 * Depends on libsodium (>= 1.0.12 for Argon2id, >= 1.0.13 for XChaCha20).
 * No AES-NI required — XChaCha20 runs fast in software on any x86_64 or aarch64.
 */

#pragma once

#include <cstdint>
#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

#define SDSA_CRYPTO_KEY_SIZE     32u   /* XChaCha20 256-bit key                  */
#define SDSA_CRYPTO_SALT_SIZE    16u   /* Argon2id salt                          */
#define SDSA_CRYPTO_NONCE_SIZE   24u   /* XChaCha20 nonce length (192-bit, random-safe) */
#define SDSA_CRYPTO_MAC_SIZE     16u   /* Poly1305 tag                           */

/* Argon2id tuning — targets a few hundred ms on modern hardware, still
 * tolerable on constrained/old machines.  Lower via CONFIG for embedded. */
#define SDSA_CRYPTO_OPSLIMIT     3u
#define SDSA_CRYPTO_MEMLIMIT     (64ULL * 1024ULL * 1024ULL)  /* 64 MiB */

/* ==================================================================
 * Control Plane — Key Derivation (Argon2id)
 * ================================================================== */

/*
 * Derive a 32-byte master key from a password and 16-byte salt.
 *
 * Uses Argon2id with SDSA_CRYPTO_OPSLIMIT passes and
 * SDSA_CRYPTO_MEMLIMIT bytes of RAM to resist ASIC/GPU attacks.
 *
 * Returns 0 on success, -1 if libsodium fails or cannot lock memory.
 */
int sdsa_crypto_derive_key(const char *password,
                           const uint8_t salt[SDSA_CRYPTO_SALT_SIZE],
                           uint8_t master_key[SDSA_CRYPTO_KEY_SIZE]);

/*
 * Calibrate Argon2id opslimit to achieve at least `target_ms` milliseconds
 * of derivation time at the given `memlimit` (in bytes).
 *
 * Runs crypto_pwhash in a loop, increasing opslimit from 2 upward,
 * timing each run.  Returns the smallest opslimit whose wall-clock
 * derivation time ≥ target_ms, clamped to [2, 10].
 * `out_ops` receives the result.
 *
 * Reasoning: memory-hard KDFs resist GPU/ASIC attacks primarily through
 * memory bandwidth, not iteration count.  Increasing opslimit is a linear
 * cost increase for the defender and the attacker alike — the birthday
 * bound does not apply.  Still, opslimit should not be set arbitrarily
 * high on battery-powered or embedded devices, so an upper clamp of 10
 * avoids pathological startup latency.
 *
 * Returns 0 on success, -1 on libsodium error.
 */
int sdsa_crypto_calibrate(unsigned target_ms,
                          uint32_t *out_ops,
                          size_t memlimit);

/* ==================================================================
 * Data Plane — XChaCha20-Poly1305 AEAD (detached MAC)
 * ================================================================== */

/*
 * Encrypt a sparse delta under `key` with a unique 24-byte `nonce`.
 *
 *   ciphertext  — output, same length as plaintext_sparse
 *   mac         — output, 16-byte Poly1305 authentication tag
 *
 * XChaCha20 is a stream cipher; ciphertext length == plaintext length.
 * Poly1305 authenticates the ciphertext; any tampering is detectable.
 * 192-bit random nonces are collision-safe at any realistic scale.
 *
 * Returns 0 on success, -1 on libsodium error.
 */
int sdsa_crypto_encrypt_sparse(const uint8_t key[SDSA_CRYPTO_KEY_SIZE],
                               const uint8_t *plaintext_sparse,
                               uint8_t  sparse_len,
                               uint8_t *ciphertext,
                               uint8_t  mac[SDSA_CRYPTO_MAC_SIZE],
                               const uint8_t nonce[SDSA_CRYPTO_NONCE_SIZE]);

/*
 * Decrypt and verify.
 *
 * Returns 0 if the MAC is valid, -1 if the ciphertext was tampered with
 * or the key/nonce are wrong (constant-time verification).
 */
int sdsa_crypto_decrypt_sparse(const uint8_t key[SDSA_CRYPTO_KEY_SIZE],
                               const uint8_t *ciphertext,
                               uint8_t  ciphertext_len,
                               const uint8_t mac[SDSA_CRYPTO_MAC_SIZE],
                               const uint8_t nonce[SDSA_CRYPTO_NONCE_SIZE],
                               uint8_t *plaintext_sparse);

/*
 * Encrypt arbitrary-length data with XChaCha20-Poly1305 (bulk variant).
 *
 * Unlike sdsa_crypto_encrypt_sparse which targets ≤255 byte sparse deltas,
 * this handles full sectors (4096 bytes) for the entropy bypass path.
 * Same detached AEAD construction.
 */
int sdsa_crypto_encrypt_bulk(const uint8_t key[SDSA_CRYPTO_KEY_SIZE],
                             const uint8_t *plaintext,
                             uint16_t plaintext_len,
                             uint8_t *ciphertext,
                             uint8_t mac[SDSA_CRYPTO_MAC_SIZE],
                             const uint8_t nonce[SDSA_CRYPTO_NONCE_SIZE]);

int sdsa_crypto_decrypt_bulk(const uint8_t key[SDSA_CRYPTO_KEY_SIZE],
                             const uint8_t *ciphertext,
                             uint16_t ciphertext_len,
                             const uint8_t mac[SDSA_CRYPTO_MAC_SIZE],
                             const uint8_t nonce[SDSA_CRYPTO_NONCE_SIZE],
                             uint8_t *plaintext);

#ifdef __cplusplus
}
#endif