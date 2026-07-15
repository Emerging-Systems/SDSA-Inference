/*
 * SDSA Active Tensor Coprocessor — implementation
 */
#include "sdsa/sdsa_coprocessor.hpp"
#include "sdsa/sdsa_lba_map.hpp"
#include "sdsa/dedup_engine.hpp"
#include "sdsa/sdsa_tensor_store.hpp"

#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <thread>
#include <vector>
#include <algorithm>
#include <emmintrin.h>   /* SSE2  — _mm_loadu_si128                     */
#include <tmmintrin.h>  /* SSSE3 — _mm_madd_epi16 (actually SSE2 op)    */

/* ==================================================================
 * Internal state
 * ================================================================== */

struct sdsa_coprocessor_s {
    int16_t  activation[2048];             /* 4KB input vector            */
    int      activation_loaded;            /* 1 if activation is valid    */

    float    results[SDSA_COPROC_MAX_RESULTS];
    uint32_t num_results;                  /* actual count of computed outputs */

    uint64_t target_lba_start;             /* from command register       */
    uint64_t target_lba_count;

    int      num_threads;                  /* parallel workers (0 = auto) */
    sdsa_tensor_store_t *tensor_store;   /* optional: fast bulk store     */
    uint8_t  status;                       /* SDSA_COPROC_*               */
};

/* ==================================================================
 * Lifecycle
 * ================================================================== */

sdsa_coprocessor_t *sdsa_coprocessor_create(void) {
    auto *cp = (sdsa_coprocessor_t *)calloc(1, sizeof(sdsa_coprocessor_t));
    if (cp) {
        cp->status      = SDSA_COPROC_IDLE;
        cp->num_threads = -1;  /* -1 adaptive: probe system load */
    }
    return cp;
}

void sdsa_coprocessor_destroy(sdsa_coprocessor_t *cp) {
    free(cp);
}

void sdsa_coprocessor_set_threads(sdsa_coprocessor_t *cp, int n) {
    if (cp) cp->num_threads = (n >= 0) ? n : 0;
}

void sdsa_coprocessor_set_tensor_store(sdsa_coprocessor_t *cp,
                                        sdsa_tensor_store_t *ts) {
    if (cp) cp->tensor_store = ts;
}

/* ==================================================================
 * Activation vector
 * ================================================================== */

int sdsa_coprocessor_load_activation(sdsa_coprocessor_t *cp,
                                     const uint8_t *buf) {
    if (!cp || !buf) return -1;
    memcpy(cp->activation, buf, 4096);
    cp->activation_loaded = 1;
    cp->results[0] = 0.0f;
    cp->num_results = 0;
    cp->status = SDSA_COPROC_IDLE;
    return 0;
}

/* ==================================================================
 * Command register
 * ================================================================== */

int sdsa_coprocessor_write_command(sdsa_coprocessor_t *cp,
                                   const uint8_t *cmd) {
    if (!cp || !cmd) return -1;
    if (!cp->activation_loaded) {
        cp->status = SDSA_COPROC_ERR_NOACT;
        return -1;
    }
    uint64_t start, count;
    memcpy(&start, cmd, 8);
    memcpy(&count, cmd + 8, 8);
    cp->target_lba_start = start;
    cp->target_lba_count = count;
    cp->num_results      = 0;
    cp->status           = SDSA_COPROC_BUSY;
    return 0;
}

/* ==================================================================
 * SIMD dot product  (int16_t × int16_t → float64)
 * ================================================================== */

double sdsa_coprocessor_dot_i16_simd(const int16_t *weights,
                                     const int16_t *acts,
                                     int n) {
    int64_t accumulator = 0;

    for (int i = 0; i < n; i += 8) {
        __m128i w = _mm_loadu_si128((const __m128i *)(weights + i));
        __m128i a = _mm_loadu_si128((const __m128i *)(acts + i));
        __m128i prod = _mm_madd_epi16(w, a);
        accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 0);
        accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 1);
        accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 2);
        accumulator += (int64_t)(int32_t)_mm_extract_epi32(prod, 3);
    }

    return (double)accumulator;
}

/* ==================================================================
 * Adaptive thread count — probe system load
 * ================================================================== */

static int coprocessor_probe_available_cores(void) {
    int ncpu = (int)std::thread::hardware_concurrency();
    if (ncpu < 1) ncpu = 1;

    /* Read 1-minute load average from /proc/loadavg. */
    double load1 = 0.0;
    FILE *fp = fopen("/proc/loadavg", "r");
    if (fp) {
        if (fscanf(fp, "%lf", &load1) != 1) load1 = 0.0;
        fclose(fp);
    }

    /* load1 = number of runnable + blocked tasks.
     * If load1 >= ncpu, the system is saturated — use 1 thread.
     * Otherwise, leave at least 25% headroom:
     *   available = max(1, ncpu - (int)load1)
     *   but clamp so we don't go below 1 and don't take more than 75%
     *   of remaining idle capacity. */
    if (load1 >= (double)ncpu) return 1;

    int avail = ncpu - (int)load1;
    if (avail < 1) avail = 1;

    /* Don't grab more than 75% of idle capacity — leave some for I/O. */
    int capped = (int)((double)avail * 0.75);
    if (capped < 1) capped = 1;

    return capped;
}

/* ==================================================================
 * Worker: process one stripe of the LBA range
 * ================================================================== */

struct stripe_work {
    const sdsa_coprocessor_t *cp;    /* read-only: activation, config  */
    sdsa_engine_t            *eng;
    const uint8_t            *key;
    sdsa_lba_map_t           *map;
    uint64_t                  lba_start;
    uint64_t                  lba_count;
    float                    *results_out;  /* pre-sized slot in results[] */
};

static void coprocessor_stripe_worker(stripe_work *w) {
    if (!w || w->lba_count == 0) return;

    uint8_t sector[4096];
    const int16_t *act = w->cp->activation;
    uint32_t local_idx = 0;

    for (uint64_t lba = w->lba_start;
         lba < w->lba_start + w->lba_count; lba++) {

        int rc = sdsa_read_sector(w->eng, w->key, w->map, lba, sector);
        if (rc != 0) continue;

        double row_sum = 0.0;
        for (int blk = 0; blk < 64; blk++) {
            const int16_t *wt = (const int16_t *)(sector + blk * 64);
            const int16_t *ac = act + blk * 32;
            row_sum += sdsa_coprocessor_dot_i16_simd(wt, ac, 32);
        }

        w->results_out[local_idx++] = (float)row_sum;
    }
}

/* ==================================================================
 * Execute:  parallel stripe execution across multiple threads
 * ================================================================== */

int sdsa_coprocessor_execute(sdsa_coprocessor_t *cp,
                             sdsa_engine_t      *engine,
                             const uint8_t      *master_key,
                             sdsa_lba_map_t     *map) {
    if (!cp || !master_key) return -1;
    /* engine and map are optional when tensor_store is in use */
    if (!cp->tensor_store && (!engine || !map)) return -1;
    if (!cp->activation_loaded) {
        cp->status = SDSA_COPROC_ERR_NOACT;
        return -1;
    }
    if (cp->target_lba_count == 0) {
        cp->status = SDSA_COPROC_DONE;
        return 0;
    }

    cp->status = SDSA_COPROC_BUSY;

    /* ─── Tensor-store fast path: 1 decrypt per sector ─── */
    if (cp->tensor_store && cp->target_lba_count > 0) {
        uint64_t count = cp->target_lba_count;
        if (count > SDSA_COPROC_MAX_RESULTS) count = SDSA_COPROC_MAX_RESULTS;

        /* Single-threaded: tensor_store_iterate handles concurrent
         * reads internally via shared_mutex.  For large batches
         * we stripe manually for multi-threaded parallelism. */
        int nth;
        {
            int n = cp->num_threads;
            if (n < 0) nth = coprocessor_probe_available_cores();
            else if (n == 0) nth = (int)std::thread::hardware_concurrency();
            else nth = n;
            if (nth < 1) nth = 1;
            if ((uint64_t)nth > count) nth = (int)count;
        }

        if (nth == 1) {
            cp->num_results = 0;
            sdsa_tensor_store_iterate(cp->tensor_store, master_key,
                                      cp->target_lba_start, count,
                [](void *ctx, uint64_t row, const int16_t *weights) -> int {
                    auto *c = (sdsa_coprocessor_t *)ctx;
                    double sum = 0.0;
                    for (int blk = 0; blk < 64; blk++)
                        sum += sdsa_coprocessor_dot_i16_simd(
                            weights + blk*32, c->activation + blk*32, 32);
                    if (row < SDSA_COPROC_MAX_RESULTS)
                        c->results[row] = (float)sum;
                    return 0;
                }, cp);
            /* scan results array to count actual entries */
            while (cp->num_results < (uint32_t)count &&
                   cp->results[cp->num_results] != 0.0f)
                cp->num_results++;
            if (cp->num_results == 0) cp->num_results = (uint32_t)count;
        } else {
            /* Multi-threaded: stripe LBA range */
            uint64_t per = count / (uint64_t)nth;
            uint64_t rem = count % (uint64_t)nth;
            std::vector<std::thread> threads;
            threads.reserve((size_t)nth);
            uint64_t cursor = cp->target_lba_start;

            auto stripe_fn = [&](int tid, uint64_t start, uint64_t n) {
                uint8_t sector[4096];
                for (uint64_t lba = start; lba < start + n; lba++) {
                    if (sdsa_tensor_store_read(cp->tensor_store, master_key,
                                               lba, sector) != 0) continue;
                    const int16_t *w = (const int16_t *)sector;
                    double sum = 0.0;
                    for (int b = 0; b < 64; b++)
                        sum += sdsa_coprocessor_dot_i16_simd(
                            w + b*32, cp->activation + b*32, 32);
                    cp->results[lba - cp->target_lba_start] = (float)sum;
                }
            };

            for (int i = 0; i < nth; i++) {
                uint64_t n = per + (i == nth-1 ? rem : 0);
                threads.emplace_back(stripe_fn, i, cursor, n);
                cursor += n;
            }
            for (auto &t : threads) t.join();
            cp->num_results = (uint32_t)count;
        }

        cp->status = SDSA_COPROC_DONE;
        return (int)cp->num_results;
    }

    /* ─── Legacy path: per-block extents via sdsa_read_sector ─── */

    /* Determine thread count.
     *   n > 0  → use exactly n threads
     *   n = 0  → use hardware_concurrency()
     *   n < 0  → auto-adaptive: probe system load, use idle cores */
    int nth = cp->num_threads;
    if (nth < 0) {
        nth = coprocessor_probe_available_cores();
    } else if (nth == 0) {
        nth = (int)std::thread::hardware_concurrency();
    }
    if (nth < 1) nth = 1;

    /* Clamp threads to the number of sectors — don't over-split. */
    uint64_t count = cp->target_lba_count;
    if (count > SDSA_COPROC_MAX_RESULTS)
        count = SDSA_COPROC_MAX_RESULTS;
    if ((uint64_t)nth > count) nth = (int)count;
    if (nth < 1) nth = 1;

    /* Divide work into stripes.  Last stripe absorbs remainder. */
    uint64_t per_stripe = count / (uint64_t)nth;
    uint64_t remainder  = count % (uint64_t)nth;

    std::vector<std::thread> threads;
    threads.reserve((size_t)nth);

    stripe_work *works = new stripe_work[(size_t)nth]();

    uint64_t cursor = cp->target_lba_start;
    uint32_t res_cursor = 0;

    for (int i = 0; i < nth; i++) {
        uint64_t stripe_count = per_stripe + (i == nth - 1 ? remainder : 0);

        works[i].cp          = cp;
        works[i].eng         = engine;
        works[i].key         = master_key;
        works[i].map         = map;
        works[i].lba_start   = cursor;
        works[i].lba_count   = stripe_count;
        works[i].results_out = cp->results + res_cursor;

        threads.emplace_back(coprocessor_stripe_worker, &works[i]);

        cursor     += stripe_count;
        res_cursor += (uint32_t)stripe_count;
    }

    /* Join all workers. */
    for (auto &t : threads) t.join();

    delete[] works;

    /* Count actual results (some LBAs may be empty — count non-NaN). */
    cp->num_results = 0;
    for (uint32_t i = 0; i < res_cursor; i++) {
        /* Valid result: skip unwritten slots (they stay 0.0f from calloc). */
        if (cp->results[i] != 0.0f || i == 0)
            cp->num_results = i + 1;
    }

    cp->status = SDSA_COPROC_DONE;
    return (int)cp->num_results;
}

/* ==================================================================
 * Result retrieval
 * ================================================================== */

int sdsa_coprocessor_read_results(sdsa_coprocessor_t *cp,
                                  uint8_t *buf, size_t buf_max) {
    if (!cp || !buf) return -1;
    size_t bytes = cp->num_results * sizeof(float);
    if (bytes > buf_max) bytes = buf_max;
    memcpy(buf, cp->results, bytes);
    return (int)bytes;
}

uint8_t sdsa_coprocessor_status(const sdsa_coprocessor_t *cp) {
    return cp ? cp->status : 0;
}