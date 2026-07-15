# SDSA-Native Filesystem Architecture

> **Target:** Linux kernel module (production) or FUSE daemon (prototype)  
> **Hardware:** Xeon X5472 Harpertown — SSE4.1 only (no AVX/AVX2, no AES-NI), 39 GB RAM  
> **Codebase conventions:** C++17, `-msse4.1 -O3 -march=native`, `#pragma pack(push,1)`, explicit size constants, `extern "C"` C-ABI boundaries  
> **Dependencies:** libsodium ≥ 1.0.12 (Argon2id), ≥ 1.0.13 (XChaCha20)  
> **Revision:** 2026-07-13 — draft for implementation start

---

## Table of Contents

1. [Filesystem Layout on "Disk"](#1-filesystem-layout-on-disk)
2. [Inode Structure](#2-inode-structure)
3. [Content-Addressed Write Path](#3-content-addressed-write-path)
4. [Read Path](#4-read-path)
5. [Coprocessor API](#5-coprocessor-api)
6. [Crash Recovery](#6-crash-recovery)
7. [Memory Layout](#7-memory-layout)
8. [Prototype Plan](#8-prototype-plan)

---

## 1. Filesystem Layout on "Disk"

The "disk" is a flat file or raw block device divided into fixed 4 KB sectors.
SDSA-FS operates directly on these sectors — no intermediate block layer (no
dm-crypt, no LVM). There is **no journal**. All mutations are append-only or
overwrite-in-place with atomic sector writes.

### 1.1 Superblock — Sector 0

The superblock occupies exactly one 4096-byte sector at offset 0. It is
identified by the magic bytes `SDSAFS__` at the start. The superblock is
checksummed with BLAKE2b-256 (the libsodium `crypto_generichash` function,
no new dependency).

```c
#pragma pack(push, 1)

#define SDSAFS_MAGIC           0x5F5F534641534453ULL  /* "SDSAFS__" LE */
#define SDSAFS_VERSION_MAJOR   1u
#define SDSAFS_VERSION_MINOR   0u
#define SDSAFS_SUPERBLOCK_SECTOR 0u
#define SDSAFS_INODE_SIZE      256u
#define SDSAFS_MAX_INODES      1048576u  /* 1M inodes, 256 MiB inode table */
#define SDSAFS_INODE_TABLE_SECTORS (SDSAFS_MAX_INODES * SDSAFS_INODE_SIZE / SDSA_SECTOR_SIZE)
                                             /* = 65536 sectors (256 MiB) */

typedef struct __attribute__((packed)) {
    /* ---- Identification ---- */
    uint64_t magic;                        /* SDSAFS_MAGIC                  */
    uint32_t version_major;                /* 1                             */
    uint32_t version_minor;                /* 0                             */
    uint8_t  uuid[16];                     /* filesystem UUID               */

    /* ---- Argon2id key material ---- */
    uint8_t  salt[SDSA_CRYPTO_SALT_SIZE];  /* 16 bytes, random, stored here */
    uint32_t opslimit;                     /* Argon2id opslimit, calibrated */
    uint64_t memlimit;                     /* Argon2id memlimit (bytes)     */
    uint8_t  wrapped_master_key[48];       /* XChaCha20-encrypted master    */
                                           /* key, wrapped with a KDF-      */
                                           /* derived wrapping key          */

    /* ---- Layout geometry ---- */
    uint64_t total_sectors;                /* total 4KB sectors in device   */
    uint64_t inode_table_start;            /* first sector of inode table   */
    uint64_t inode_table_sectors;          /* sectors occupied by inodes    */
    uint64_t extent_heap_start;            /* first sector of extent data   */
    uint64_t extent_heap_sectors;          /* sectors in extent data area   */
    uint64_t free_map_start;               /* first sector of free bitmap   */
    uint64_t free_map_sectors;             /* sectors occupied by bitmap    */
    uint64_t dict_store_start;             /* start of per-file dictionary  */
                                           /* namespace area                */
    uint64_t dict_store_sectors;           /* sectors for dictionary store  */

    /* ---- Allocation watermarks ---- */
    uint64_t next_free_inode;              /* hint: next likely-free inode  */
    uint64_t extent_heap_tail;             /* next write position (append)  */
    uint64_t free_sector_count;            /* cached count of free sectors  */

    /* ---- Coprocessor state ---- */
    uint64_t coproc_result_inode;          /* inode number of result store  */
                                           /* (0 = coprocessor disabled)    */
    uint32_t coproc_features;              /* bitmask of available ops      */

    /* ---- Mount metadata ---- */
    uint64_t mount_count;                  /* incremented on successful     */
                                           /* mount                         */
    uint64_t last_mount_time;              /* unix timestamp                */
    uint64_t last_write_time;              /* unix timestamp                */
    uint64_t fsck_state;                   /* 0=clean, 1=replaying, 2=dirty*/

    /* ---- Padding and checksum ---- */
    uint8_t  _reserved[3848];              /* pad to 4096 - 40             */
    uint8_t  checksum[32];                 /* BLAKE2b-256 over bytes 0..4063*/
} sdsafs_superblock_t;
#pragma pack(pop)

/* Compile-time assurance: */
static_assert(sizeof(sdsafs_superblock_t) == SDSA_SECTOR_SIZE,
              "Superblock must be exactly 4096 bytes");
```

**Master key wrapping:** The user-supplied password is run through Argon2id
(with the stored salt, opslimit, memlimit) to produce a 32-byte derived key.
That derived key is then used to encrypt a randomly-generated 32-byte master
key via XChaCha20 (nonce = first 24 bytes of UUID). The wrapped key lives in
`wrapped_master_key[]` (32 ciphertext + 16 MAC = 48 bytes). This means the
password can be changed without re-encrypting all data — only the wrapped key
and salt change.

### 1.2 Free Space Bitmap

A bitmap where each bit represents one 4 KB sector. Bit = 0 means free,
bit = 1 means allocated. The bitmap starts at `free_map_start` and covers
`total_sectors` bits. For a 1 TiB device, that's 268,435,456 bits =
33,554,432 bytes = 8192 sectors.

```c
#pragma pack(push, 1)

#define SDSAFS_BITMAP_MAGIC 0x50414D5449424644ULL  /* "FDBITMAP" LE */

typedef struct __attribute__((packed)) {
    uint64_t magic;                        /* SDSAFS_BITMAP_MAGIC           */
    uint64_t total_bits;                   /* total sectors tracked         */
    uint64_t free_count;                   /* cached free-bit count         */
    uint8_t  _reserved[4072];              /* pad to 4096                   */
} sdsafs_bitmap_header_t;
#pragma pack(pop)

static_assert(sizeof(sdsafs_bitmap_header_t) == SDSA_SECTOR_SIZE,
              "Bitmap header must be one sector");

/* Bitmap data follows immediately in subsequent sectors.
 * Each sector holds 32768 bits (4096 * 8).
 * Bit i refers to sector i in the overall device.
 * Bit 0 (superblock) is always marked allocated. */
```

Bit operations use `__builtin_ctzll` / `__builtin_clzll` for fast scanning.
The header sector contains a `free_count` that is updated atomically and
used as a quick "out of space?" check.

### 1.3 Inode Table

A flat array of `sdsafs_inode_t` structures, each 256 bytes. Inode 0 is
reserved (never allocated). Inode 1 is the root directory. The table occupies
`inode_table_sectors` contiguous sectors starting at `inode_table_start`.

```c
#pragma pack(push, 1)

#define SDSAFS_MAX_NAME_LEN   255u
#define SDSAFS_TYPE_FILE      0x01u
#define SDSAFS_TYPE_DIR       0x02u
#define SDSAFS_TYPE_SYMLINK   0x04u
#define SDSAFS_TYPE_COPROC    0x08u   /* coprocessor result node          */
#define SDSAFS_DATA_TYPE_AUTO 0x00u   /* FS detects type heuristically    */
#define SDSAFS_DATA_TYPE_TEXT 0x01u   /* text source / logs               */
#define SDSAFS_DATA_TYPE_BIN  0x02u   /* generic binary                   */
#define SDSAFS_DATA_TYPE_GGUF 0x04u   /* GGUF quantized model weights     */
#define SDSAFS_DATA_TYPE_INCO 0x08u   /* incompressible (entropy bypass)  */

/* SDSA-FS uses extent-based addressing. An inode points to up to 14 extents
 * directly (for tiny files), then switches to indirect blocks. Each extent
 * on disk is a contiguous run of 4KB sectors containing `extent_count`
 * individual sdsa_extent_t records packed sequentially. */
typedef struct __attribute__((packed)) {
    uint64_t start_sector;               /* first sector of extent data    */
    uint32_t sector_count;               /* sectors in this extent run     */
    uint32_t extent_count;               /* number of sdsa_extent_t inside */
    uint64_t byte_offset;                /* byte offset within first       */
                                         /* reconstructed sector (for      */
                                         /* partial-file extents)          */
    uint64_t byte_length;                /* reconstructed data length      */
} sdsafs_extent_ptr_t;                   /* = 32 bytes                     */

static_assert(sizeof(sdsafs_extent_ptr_t) == 32,
              "Extent pointer must be 32 bytes");

/* Maximum extent-pointers per inode (direct): 14
 * Then: 4 indirect levels, each occupying one sector:
 *   L1: 128 PTRs (4096 / 32)
 *   L2: 128 PTRs → 128 * 128 = 16384 extents
 *   L3: 128 PTRs → 128 * 16384 = 2,097,152 extents
 *   L4: 128 PTRs → 128 * 2M = 268 million extents
 * Max file: ~268M extents * ~4096 bytes/extent ≈ 1.1 TiB (practical: 256 GiB) */

typedef struct __attribute__((packed)) {
    /* ---- File identification ---- */
    uint64_t inode_number;               /* self-referencing for fsck      */
    uint8_t  name[SDSAFS_MAX_NAME_LEN];  /* filename (UTF-8, no null)      */
    uint8_t  name_len;                   /* actual filename length         */

    /* ---- Type and data hint ---- */
    uint8_t  file_type;                  /* SDSAFS_TYPE_*                  */
    uint8_t  data_type;                  /* SDSAFS_DATA_TYPE_* hint        */

    /* ---- Size and timestamps ---- */
    uint64_t file_size;                  /* logical file size in bytes     */
    uint64_t created_time;               /* unix timestamp (seconds)       */
    uint64_t modified_time;              /* unix timestamp (seconds)       */
    uint64_t accessed_time;              /* unix timestamp (seconds)       */

    /* ---- Encryption context ---- */
    uint8_t  file_key[SDSA_CRYPTO_KEY_SIZE]; /* per-file key, encrypted   */
                                             /* under master key. Nonce   */
                                             /* = first 24 bytes of inode */
                                             /* number LE.                */
    uint8_t  file_mac[SDSA_CRYPTO_MAC_SIZE]; /* MAC of encrypted file_key */

    /* ---- Content addressing ---- */
    uint8_t  content_hash[32];           /* BLAKE2b of reconstructed data  */
                                         /* (used for dedup across inodes) */

    /* ---- Dictionary namespace ---- */
    uint32_t dict_namespace;             /* 0 = global pool                  */
                                         /* >0 = per-file dictionary ID      */
                                         /* assigned from dict_store area    */

    /* ---- Extent tree ---- */
    uint32_t extent_count_total;         /* total extents in this file     */
    uint32_t flags;                      /* see SDSAFS_INODE_FLAG_* below  */
    sdsafs_extent_ptr_t direct[14];      /* first 14 extent runs           */
    uint64_t indirect_l1;                /* sector of level-1 indirect blk */
    uint64_t indirect_l2;                /* sector of level-2 indirect blk */
    uint64_t indirect_l3;                /* sector of level-3 indirect blk */
    uint64_t indirect_l4;                /* sector of level-4 indirect blk */

    /* ---- Coprocessor linkage ---- */
    uint64_t coproc_inode;               /* if file_type==COPROC: linked   */
                                         /* compute result inode           */

    /* ---- Padding ---- */
    uint8_t  _pad[24];                   /* pad to exactly 256 bytes       */
} sdsafs_inode_t;
#pragma pack(pop)

static_assert(sizeof(sdsafs_inode_t) == SDSAFS_INODE_SIZE,
              "Inode must be 256 bytes");

/* Inode flags */
#define SDSAFS_INODE_FLAG_COMPRESSED   (1u << 0)  /* dedup dictionary coding  */
#define SDSAFS_INODE_FLAG_ENCRYPTED    (1u << 1)  /* per-file key encryption  */
#define SDSAFS_INODE_FLAG_CHECKSUMMED  (1u << 2)  /* content_hash is valid    */
#define SDSAFS_INODE_FLAG_SPARSE       (1u << 3)  /* file has holes           */
#define SDSAFS_INODE_FLAG_IMMUTABLE    (1u << 4)  /* content-addressed, never */
                                                   /* overwritten in place     */
#define SDSAFS_INODE_FLAG_TRIM_PENDING (1u << 5)  /* scheduled for TRIM/DISCARD*/

/* Indirect block — exactly one 4KB sector containing packed extent pointers: */
typedef struct __attribute__((packed)) {
    uint64_t magic;                        /* 0x4B4C424E49494449 ("IDINBLK") */
    uint32_t count;                        /* number of populated entries    */
    uint32_t level;                        /* 1..4 indirect level             */
    uint64_t parent_inode;                 /* owning inode number             */
    sdsafs_extent_ptr_t ptrs[127];         /* 127 × 32 = 4064 bytes          */
} sdsafs_indirect_block_t;
/* Total: 8 + 4 + 4 + 8 + 4064 = 4088 bytes. 8 bytes padding implicit. */

static_assert(sizeof(sdsafs_indirect_block_t) <= SDSA_SECTOR_SIZE,
              "Indirect block must fit in one sector");
```

### 1.4 Extent Data Heap

The bulk of the filesystem: a contiguous region where `sdsa_extent_t` records
are packed into 4 KB sectors. Each sector contains as many extents as fit
(the existing `sdsa_extent_t` is 131 bytes; 4096 / 131 = 31 extents per sector,
with 35 bytes of padding per sector).

```c
#pragma pack(push, 1)

/* On-disk extent — identical to the in-memory sdsa_extent_t from
 * sdsa_lba_map.hpp, plus a 1-byte crumb for fsck validation. */

#define SDSAFS_EXTENT_ON_DISK_SIZE 132u  /* 131 + 1 crumb */

typedef struct __attribute__((packed)) {
    /* ---- From existing sdsa_extent_t (131 bytes) ---- */
    uint16_t dict_index;                 /* dictionary slot or sentinel    */
    uint8_t  sparse_len;                 /* encrypted sparse delta length  */
    uint8_t  ciphertext[SDSA_SPARSE_MAX];/* encrypted sparse delta (72 B)  */
    uint8_t  mac[SDSA_CRYPTO_MAC_SIZE];  /* Poly1305 tag (16 B)            */
    uint8_t  nonce[SDSA_CRYPTO_NONCE_SIZE]; /* unique nonce (24 B)         */
    uint16_t raw_len;                    /* original CDC chunk length      */

    /* ---- SDSA-FS extension (1 byte) ---- */
    uint8_t  crc_crumb;                  /* XOR of all 131 bytes above,    */
                                         /* used by fsck to detect bitrot  */
} sdsafs_extent_on_disk_t;
#pragma pack(pop)

static_assert(sizeof(sdsafs_extent_on_disk_t) == SDSAFS_EXTENT_ON_DISK_SIZE,
              "On-disk extent size mismatch");

/* A "chunk" on disk is one 4KB sector holding up to 31 extents: */
#define SDSAFS_EXTENTS_PER_SECTOR 31u

typedef struct __attribute__((packed)) {
    uint16_t count;                      /* number of extents in this      */
                                         /* sector (1..31)                 */
    uint8_t  _pad[2];                    /* alignment                      */
    sdsafs_extent_on_disk_t extents[SDSAFS_EXTENTS_PER_SECTOR];
                                         /* 31 * 132 = 4092 bytes          */
                                         /* Total: 2 + 2 + 4092 = 4096    */
} sdsafs_extent_sector_t;
#pragma pack(pop)

static_assert(sizeof(sdsafs_extent_sector_t) == SDSA_SECTOR_SIZE,
              "Extent sector must be exactly 4096 bytes");
```

A "extent run" (`sdsafs_extent_ptr_t`) points to a contiguous sequence of
`extent_sector_t` sectors on disk. For a 4 KB file with ~128 CDC chunks,
that's ceil(128 / 31) = 5 sectors, or ~20 KB of on-disk extent metadata.

### 1.5 Dictionary Store

Each per-file dictionary is 49,152 bytes (768 slots × 64 bytes, matching
`SDSA_DICT_SIZE`). Multiple dictionaries are packed into 4 KB sectors:

```c
#define SDSAFS_DICT_SIZE        49152u  /* = SDSA_DICT_SIZE              */
#define SDSAFS_DICTS_PER_SECTOR 0u      /* 49152 / 4096 = 12 sectors/dict */
                                        /* 4096 / 49152 = 0 dicts per 4K  */
                                        /* So each dict spans 12 sectors  */

typedef struct __attribute__((packed)) {
    uint32_t magic;                      /* 0x54434944 ("DICT")            */
    uint32_t namespace_id;               /* matches inode.dict_namespace   */
    uint32_t refcount;                   /* how many inodes use this dict  */
    uint8_t  _pad[4];                    /* alignment                      */
    uint8_t  slots[SDSA_DICT_SIZE];      /* 768 × 64 byte dictionary       */
} sdsafs_dict_on_disk_t;
#pragma pack(pop)

static_assert(sizeof(sdsafs_dict_on_disk_t) % SDSA_SECTOR_SIZE == 0,
              "Dictionary must be sector-aligned");
```

Dictionaries are allocated in runs of 12 sectors (the minimum for one
dict). The global pool (namespace 0) is stored at `dict_store_start`.
Per-file dicts follow sequentially. A namespace ID of 0xFFFFFFFF means
the inode uses the global pool.

### 1.6 Overall Disk Layout

```
Sector 0:                    Superblock
Sector 1:                    Free bitmap header
Sectors 2 .. B_end:          Free bitmap data
Sectors B_end+1 .. I_start:  Inode table (65536 sectors for 1M inodes)
Sectors I_end+1 .. E_start:  Extent data heap (append-only)
Sectors E_end+1 .. D_start:  Dictionary store
Sectors D_end+1 .. end:      Unallocated (grow extent heap / dict store)
```

---

## 2. Inode Structure

Already detailed above in §1.3. Key design decisions:

### 2.1 Per-File Encryption

Each file gets its own random 256-bit key, encrypted under the master key.
The nonce for wrapping is deterministic: the first 24 bytes of the inode
number in little-endian (padded with zeros). This means:
- File keys can be individually rotated without re-keying the entire FS.
- Files can be securely deleted by zeroing their `file_key[]` and `file_mac[]`.
- Different files can have different data types / dictionaries without
  cross-contamination.

### 2.2 Content Hash

The `content_hash` is a BLAKE2b-256 of the fully reconstructed file data
(byte-for-byte, after decryption and decompression). It enables:
- **Cross-file dedup:** Two inodes with identical `content_hash` can share
  extent data on disk (copy-on-write).
- **fsck verification:** Reconstruct the file, hash it, compare against
  `content_hash`. Mismatch = corruption.
- **Immutable snapshot** (`SDSAFS_INODE_FLAG_IMMUTABLE`): The content hash
  IS the file's identity. No accidental modification possible.

### 2.3 Extent Tree Hierarchy

```
Inode (256 B)
 ├─ direct[0..13]  →  14 extent runs (up to 14 × 31 = 434 extents = ~27 KB)
 ├─ indirect_l1    →  1 sector → up to 127 extent runs
 ├─ indirect_l2    →  1 sector → 127 L1 blocks → 127 × 127 = 16,129 runs
 ├─ indirect_l3    →  1 sector → 127 L2 blocks → 127³ ≈ 2M runs
 └─ indirect_l4    →  1 sector → 127 L3 blocks → 127⁴ ≈ 268M runs
```

For a 128 KB file with 2,048 CDC chunks (avg 64 bytes), that's:
- ceil(2048 / 31) = 67 sectors of extent metadata
- Fits in 3 direct pointers (3 × 31 = 93 extent capacity) — no indirect.

For a 1 GB file with the dedup engine's 64-byte SLOT_SIZE, that's:
- 16M 64-byte blocks → 16M extents (worst case, no dedup)
- ceil(16M / 31) = ~516,130 extent sectors
- Needs L3 indirect: 516,130 / 127 / 127 = 32 L1 blocks → fits easily.

### 2.4 Data Type Declaration

Applications set `data_type` via an `ioctl(SDSAFS_IOC_SET_DATA_TYPE)` or
via extended attribute `user.sdsa.data_type`. The filesystem uses this hint:
- `SDSAFS_DATA_TYPE_GGUF` → bypass CDC, use 16-bit XOR cascade (like
  the existing NBD server tensor path), store per-sector in `tensor_store`.
- `SDSAFS_DATA_TYPE_TEXT` → enable temporal-delta path aggressively
  (reset stream context less often).
- `SDSAFS_DATA_TYPE_INCO` → always use bulk-literal encryption (entropy
  bypass path) — no dictionary lookup overhead.
- `SDSAFS_DATA_TYPE_AUTO` (default) → run entropy heuristic as in current
  code to decide per-sector.

---

## 3. Content-Addressed Write Path

### 3.1 High-Level Algorithm

```
APP WRITE(file, offset, data, len)
    │
    ▼
1.  Determine which 4KB sector(s) the write touches.
    (offset / 4096) → start_lba, (offset+len+4095)/4096 → end_lba.
    │
    ▼
2.  For each sector in [start_lba, end_lba]:
    a. Read existing sector data (if partial write — read-modify-write).
    b. Merge new data into the sector buffer.
    c. Compute content hash of the new sector data.
    d. If content_hash == existing sector hash → skip (dedup hit).
    e. Otherwise: call sdsafs_write_sector() (below).
    │
    ▼
3.  After all sectors written:
    a. Update inode.file_size.
    b. Recompute inode.content_hash (if IMMUTABLE, assert no change).
    c. Mark inode dirty → scheduled for inode table writeback.
    d. Update free bitmap (old extent sectors freed, new ones allocated).
    │
    ▼
4.  Writeback daemon flushes dirty inodes and superblock every 5 seconds
    (or on fsync()).
```

### 3.2 `sdsafs_write_sector()` — The Core Write Routine

```c
/*
 * Write a single 4KB logical sector, producing extent data on the
 * extent heap and returning a sdsafs_extent_ptr_t that the inode
 * tree can store.
 *
 * This function is the on-disk analog of the existing sdsa_write_sector()
 * from sdsa_lba_map.cpp, but it:
 *   1. Respects the inode's data_type hint.
 *   2. Writes extents to disk (extent heap) instead of an in-memory map.
 *   3. Uses the inode's per-file dictionary (if dict_namespace != 0).
 *   4. Returns extent_ptr for the inode tree.
 *
 * Returns: 0 on success, -1 on I/O error, -2 on crypto failure.
 */
int sdsafs_write_sector(
        sdsafs_fs_t           *fs,
        sdsafs_inode_t        *inode,
        uint64_t               logical_sector,  /* 0..file_size/4096 */
        const uint8_t          sector_data[SDSA_SECTOR_SIZE],
        sdsafs_extent_ptr_t   *out_ptr);

/* Internal algorithm: */

/* Step 1: Select processing pipeline based on data_type */
if (inode->data_type == SDSAFS_DATA_TYPE_GGUF) {
    /* ---- GGUF / Tensor path ---- */
    /* Detect GGUF magic: bytes 0..3 == "GGUF" (0x46554747 LE) */
    if (sector_data[0] == 0x47 && sector_data[1] == 0x55 &&
        sector_data[2] == 0x46 && sector_data[3] == 0x47) {

        /* Encode 64 fixed 64-byte blocks with 16-bit XOR cascade.
         * Same algorithm as sdsa_lba_map.cpp lines 220-269.
         * Each block produces an encrypted sdsafs_extent_on_disk_t. */

        sdsafs_extent_on_disk_t extents[64];
        for (int blk = 0; blk < 64; blk++) {
            uint8_t tensor_encoded[72];  /* mask(4) + up to 32*2 = 68 bytes */
            int tlen = tensor_encode_block_16bit(
                            sector_data + blk * 64, tensor_encoded);

            /* Encrypt under file_key */
            uint8_t nonce[24];  /* random per extent */
            randombytes_buf(nonce, 24);

            extents[blk].dict_index = SDSA_EXTENT_IS_TENSOR; /* 0x2000 */
            extents[blk].sparse_len = (uint8_t)tlen;
            sdsa_crypto_encrypt_sparse(inode->file_key,
                                        tensor_encoded, tlen,
                                        extents[blk].ciphertext,
                                        extents[blk].mac,
                                        nonce);
            memcpy(extents[blk].nonce, nonce, 24);
            extents[blk].raw_len = 64;
            extents[blk].crc_crumb = compute_xor_crumb(&extents[blk]);
        }
        /* Pack 64 extents → ceil(64/31)=3 sectors on extent heap */
        return pack_and_append_extent_sectors(fs, extents, 64, out_ptr);
    }
    /* else: fall through to normal path */
}

if (inode->data_type == SDSAFS_DATA_TYPE_INCO ||
    sdsa_is_entropic(sector_data, SDSA_SECTOR_SIZE)) {
    /* ---- Entropy bypass / bulk-literal path ---- */
    /* Single encrypted blob: MAC(16) + nonce(24) + ciphertext(4096)
     * Stored as a "bulk sector" — NOT as extents.
     * Uses special extent_ptr with extent_count=0 (marker). */

    uint8_t nonce[24];
    randombytes_buf(nonce, 24);

    uint8_t ciphertext[SDSA_SECTOR_SIZE];
    uint8_t mac[SDSA_CRYPTO_MAC_SIZE];

    sdsa_crypto_encrypt_bulk(inode->file_key,
                              sector_data, SDSA_SECTOR_SIZE,
                              ciphertext, mac, nonce);

    /* Allocate one sector on extent heap, write: */
    /* [mac:16] [nonce:24] [ciphertext:4096] [pad:56] */
    sdsafs_bulk_sector_t bulk;
    memcpy(bulk.mac, mac, 16);
    memcpy(bulk.nonce, nonce, 24);
    memcpy(bulk.ciphertext, ciphertext, SDSA_SECTOR_SIZE);

    out_ptr->start_sector  = append_sector(fs, &bulk);
    out_ptr->sector_count  = 1;
    out_ptr->extent_count  = 0;  /* marker: bulk */
    out_ptr->byte_offset   = 0;
    out_ptr->byte_length   = SDSA_SECTOR_SIZE;
    return 0;
}

/* ---- Standard CDC + dedup path ---- */
/* Step 2: CDC-chunk the sector */
sdsa_stream_t stream;
sdsa_stream_init(&stream);

sdsafs_extent_on_disk_t extents[128];  /* worst case: 4096/16 = 256 chunks*/
                                        /* but with dedup, extents are     */
                                        /* limited by 31/sector. 128 is    */
                                        /* a safe upper bound.             */
int extent_count = 0;

struct cdc_ctx {
    sdsafs_fs_t     *fs;
    sdsafs_inode_t  *inode;
    sdsafs_extent_on_disk_t *extents;
    int             *count;
    sdsa_engine_t   *engine;       /* per-dict-namespace engine */
} ctx = {fs, inode, extents, &extent_count, resolve_engine(fs, inode)};

sdsa_cdc_chunk(sector_data, SDSA_SECTOR_SIZE, cdc_callback, &ctx);

/* Step 3: Pack extents into sectors and write to extent heap */
return pack_and_append_extent_sectors(fs, extents, extent_count, out_ptr);

/* CDC Callback (per chunk): */
static int cdc_callback(void *v, const uint8_t *chunk, size_t chunk_len) {
    struct cdc_ctx *c = (struct cdc_ctx *)v;

    /* Zero-pad to 64 bytes */
    uint8_t padded[SDSA_SLOT_SIZE] = {0};
    memcpy(padded, chunk, chunk_len < SDSA_SLOT_SIZE ? chunk_len : SDSA_SLOT_SIZE);

    /* Run dedup process against the per-file dictionary */
    sdsa_result_t res;
    sdsa_process(c->engine, &c->stream, padded, &res);

    /* Encrypt sparse delta */
    uint8_t nonce[24];
    randombytes_buf(nonce, 24);

    sdsafs_extent_on_disk_t *ext = &c->extents[(*c->count)++];

    if (res.flags & SDSA_FLAG_NO_MATCH) {
        /* Literal: encrypt raw chunk data */
        ext->dict_index = SDSA_EXTENT_IS_LITERAL;
        ext->sparse_len = (uint8_t)chunk_len;
        ext->raw_len    = (uint16_t)chunk_len;
        uint8_t lt_nonce[24];
        randombytes_buf(lt_nonce, 24);
        sdsa_crypto_encrypt_sparse(c->inode->file_key,
                                    chunk, (uint8_t)chunk_len,
                                    ext->ciphertext, ext->mac, lt_nonce);
        memcpy(ext->nonce, lt_nonce, 24);
    } else if (res.flags & SDSA_FLAG_TEMPORAL_MATCH) {
        ext->dict_index = SDSA_DICT_INDEX_TEMPORAL; /* 0x4FFF */
        ext->sparse_len = res.sparse_len;
        ext->raw_len    = (uint16_t)chunk_len;
        sdsa_crypto_encrypt_sparse(c->inode->file_key,
                                    res.sparse_delta, res.sparse_len,
                                    ext->ciphertext, ext->mac, nonce);
        memcpy(ext->nonce, nonce, 24);
    } else {
        /* L1 or L2 dictionary match */
        ext->dict_index = res.dict_index;
        ext->sparse_len = res.sparse_len;
        ext->raw_len    = (uint16_t)chunk_len;
        sdsa_crypto_encrypt_sparse(c->inode->file_key,
                                    res.sparse_delta, res.sparse_len,
                                    ext->ciphertext, ext->mac, nonce);
        memcpy(ext->nonce, nonce, 24);
    }

    ext->crc_crumb = compute_xor_crumb(ext);
    return 0;
}
```

### 3.3 Append-Only Extent Heap

The extent heap grows monotonically forward. When old extents are freed
(because a sector was overwritten), their sectors are marked free in the
bitmap but NOT immediately reclaimed. A background "compaction" thread
(analogous to GC) can relocate live extents and trim the heap tail.

Overwrite semantics: Since SDSA extents are immutable (they're content-
addressed under encrypted form), an overwrite DOES NOT modify in-place.
Instead:
1. New extents are written to the heap tail.
2. The inode's extent pointer is updated atomically.
3. Old extent sectors are marked free in the bitmap.
4. The dictionary slot refcount is decremented (if applicable).

This eliminates the need for a journal entirely. A crash mid-write leaves
either (a) the old extent pointer intact (write didn't complete), or (b)
the new one partially written (fsck detects via crc_crumb). In case (a),
no data is lost — the old extents are still valid. In case (b), fsck
truncates the file to the last valid sector.

### 3.4 Dictionary Namespace Isolation

Each inode gets a `dict_namespace` field. On first write:
- If `dict_namespace == 0`: use the global engine (same as current NBD server).
- If `dict_namespace > 0`: resolve or allocate a per-file dictionary.

```
sdsa_engine_t *resolve_engine(sdsafs_fs_t *fs, sdsafs_inode_t *inode) {
    if (inode->dict_namespace == 0)
        return fs->global_engine;

    auto it = fs->engine_cache.find(inode->dict_namespace);
    if (it != fs->engine_cache.end())
        return it->second;

    /* Load dict from disk (or create empty if new). */
    sdsa_engine_t *eng;
    sdsa_init(&eng, NULL);  /* NULL path → empty in-memory dict */

    /* Restore dict from disk: read 12 sectors from dict_store */
    uint64_t dict_sector = fs->superblock.dict_store_start
                         + (inode->dict_namespace - 1) * 12;
    sdsafs_dict_on_disk_t ddict;
    read_sectors(fs, dict_sector, 12, &ddict);

    /* Train engine with recovered dictionary slots */
    sdsa_train(eng, ddict.slots, SDSA_DICT_SIZE);

    fs->engine_cache[inode->dict_namespace] = eng;
    return eng;
}
```

The global pool (namespace 0) has 768 L1 slots + 8192 L2 slots = 8960 total
dictionary entries shared across all files. Per-file namespaces get their own
isolated 768 L1 slots. This prevents one dataset's patterns from polluting
another's — critical when mixing GGUF weights, text logs, and binaries on
the same filesystem.

---

## 4. Read Path

### 4.1 High-Level Algorithm

```
APP READ(file, offset, data, len)
    │
    ▼
1.  Determine which 4KB sector(s) overlap the read range.
    │
    ▼
2.  For each sector in [start_lba, end_lba]:
    a. Walk the inode extent tree to find the extent_ptr for this sector.
    b. If no extent → sector is a hole → fill with zeros.
    c. Otherwise: call sdsafs_read_sector().
    │
    ▼
3.  Copy requested byte range from sector buffer to user buffer.
    Returns bytes actually read.
    │
    ▼
4.  (Optional) Update inode.accessed_time.
```

### 4.2 `sdsafs_read_sector()` — Core Read Routine

```c
int sdsafs_read_sector(
        sdsafs_fs_t      *fs,
        sdsafs_inode_t   *inode,
        uint64_t          logical_sector,
        uint8_t           sector_out[SDSA_SECTOR_SIZE]);

/* Algorithm: */

/* Step 1: Locate the extent_ptr for this logical_sector.
 * This walks the inode's extent tree (direct → L1 → L2 → L3 → L4).
 * Each extent_ptr has byte_offset + byte_length; the logical_sector
 * maps to a contiguous range of logical bytes. */
sdsafs_extent_ptr_t *ptr = find_extent_ptr(inode, logical_sector * SDSA_SECTOR_SIZE);
if (!ptr) {
    memset(sector_out, 0, SDSA_SECTOR_SIZE);
    return 0;  /* hole — all zeros */
}

/* Step 2: Check for bulk-literal marker */
if (ptr->extent_count == 0) {
    /* Bulk encrypted sector */
    sdsafs_bulk_sector_t bulk;
    read_sectors(fs, ptr->start_sector, 1, &bulk);

    if (sdsa_crypto_decrypt_bulk(inode->file_key,
                                  bulk.ciphertext, SDSA_SECTOR_SIZE,
                                  bulk.mac, bulk.nonce,
                                  sector_out) != 0)
        return -2;  /* MAC failure */
    return 0;
}

/* Step 3: Read extent sectors from disk */
/* Calculate how many sectors we need: ceil(extent_count / 31) */
uint32_t needed_sectors = (ptr->extent_count + SDSAFS_EXTENTS_PER_SECTOR - 1)
                        / SDSAFS_EXTENTS_PER_SECTOR;
/* Allocate buffer for the extent sectors */
sdsafs_extent_sector_t *ext_sectors =
    (sdsafs_extent_sector_t *)malloc(needed_sectors * SDSA_SECTOR_SIZE);
read_sectors(fs, ptr->start_sector, needed_sectors, ext_sectors);

/* Step 4: Validate CRC crumbs (fsck-lite) */
for (uint32_t i = 0; i < ptr->extent_count; i++) {
    const sdsafs_extent_on_disk_t *ext = &...(ext_sectors, i);
    if (compute_xor_crumb(ext) != ext->crc_crumb)
        return -3;  /* bitrot detected */
}

/* Step 5: Reconstruct the sector byte-by-byte */
uint8_t prev_recon[SDSA_SLOT_SIZE] = {0};
int have_prev = 0;
size_t offset = 0;

sdsa_engine_t *engine = resolve_engine(fs, inode);

for (uint32_t i = 0; i < ptr->extent_count; i++) {
    const sdsafs_extent_on_disk_t *ext = get_extent(ext_sectors, i);

    /* Decrypt */
    uint8_t sparse[SDSA_SPARSE_MAX];
    if (sdsa_crypto_decrypt_sparse(inode->file_key,
                                    ext->ciphertext, ext->sparse_len,
                                    ext->mac, ext->nonce,
                                    sparse) != 0)
        return -2;  /* MAC failure — tampering */

    /* Reconstruct based on dict_index */
    if (ext->dict_index & SDSA_EXTENT_IS_TENSOR) {
        /* 16-bit XOR cascade decode */
        uint8_t blk[64];
        if (tensor_decode_block_16bit(sparse, ext->sparse_len, blk) != 0)
            return -1;
        memcpy(sector_out + offset, blk, ext->raw_len);
        offset += ext->raw_len;
        continue;
    }

    if (ext->dict_index & SDSA_EXTENT_IS_LITERAL) {
        size_t copy = ext->raw_len;
        memcpy(sector_out + offset, sparse, copy);
        offset += copy;
        continue;
    }

    /* Decode sparse delta → raw 64-byte delta */
    uint8_t raw_delta[SDSA_SLOT_SIZE];
    sdsa_decode_sparse_delta(sparse, raw_delta);

    uint8_t block[SDSA_SLOT_SIZE];

    if (ext->dict_index == SDSA_DICT_INDEX_TEMPORAL) {
        if (!have_prev) return -1;  /* temporal with no predecessor */
        for (unsigned j = 0; j < SDSA_SLOT_SIZE; j++)
            block[j] = prev_recon[j] ^ raw_delta[j];
    } else if (ext->dict_index >= SDSA_NUM_SLOTS
               && ext->dict_index < SDSA_L2_SLOTS) {
        /* L2 spill-cache lookup */
        if (sdsa_reconstruct_l2(engine, ext->dict_index, raw_delta, block) != 0)
            return -1;
    } else {
        /* L1 dictionary lookup */
        if (sdsa_reconstruct(engine, ext->dict_index, raw_delta, block) != 0)
            return -1;
    }

    memcpy(prev_recon, block, SDSA_SLOT_SIZE);
    have_prev = 1;

    memcpy(sector_out + offset, block, ext->raw_len);
    offset += ext->raw_len;
}

/* Step 6: Verify sector size */
if (offset != SDSA_SECTOR_SIZE) {
    fprintf(stderr, "SDSA-FS: sector %lu reconstructed %zu bytes (expected %u)\n",
            (unsigned long)logical_sector, offset, SDSA_SECTOR_SIZE);
    return -5;  /* EIO */
}

return 0;
```

### 4.3 Extent-Pointer Lookup

```c
static sdsafs_extent_ptr_t *find_extent_ptr(
        sdsafs_inode_t *inode,
        uint64_t logical_byte) {

    /* Iterate through direct pointers first */
    for (int i = 0; i < 14; i++) {
        if (inode->direct[i].byte_length == 0) continue;
        uint64_t start = inode->direct[i].byte_offset;
        uint64_t end   = start + inode->direct[i].byte_length;
        if (logical_byte >= start && logical_byte < end)
            return &inode->direct[i];
    }

    /* Walk indirect levels */
    uint64_t accumulated = 0;
    /* After 14 direct pointers, remaining are indirect.
     * We walk L1 → L2 → L3 → L4 breadth-first. */
    // ... (full tree walk with sector reads for indirect blocks)
}
```

---

## 5. Coprocessor API

### 5.1 Design Philosophy

Replace the current "magic LBA" hack (0xFFFFFFF0-F2) with a first-class
compute-in-storage API. The coprocessor operates on **named tensors**
(inodes tagged as `SDSAFS_TYPE_COPROC`) rather than raw LBA ranges.
Applications interact via `ioctl()` on a special control file descriptor.

### 5.2 Kernel Interface (ioctl)

```c
/* /dev/sdsa-ctl or ioctl on the mountpoint fd */

#define SDSAFS_IOC_MAGIC  'S'  /* 0x53 */

/* ---- Control ---- */
#define SDSAFS_IOC_SET_DATA_TYPE   _IOW(SDSAFS_IOC_MAGIC, 1, uint8_t)
  /* Set inode.data_type. arg: pointer to uint8_t value. */

#define SDSAFS_IOC_GET_STATS       _IOR(SDSAFS_IOC_MAGIC, 2, sdsafs_ioc_stats_t)
  /* Retrieve filesystem-wide dedup/crypto/cdc statistics. */

/* ---- Coprocessor ---- */
#define SDSAFS_IOC_COPROC_LOAD_ACT  _IOW(SDSAFS_IOC_MAGIC, 10, sdsafs_ioc_coproc_act_t)
  /* Load an activation vector (2048 × int16_t) into the coprocessor. */

#define SDSAFS_IOC_COPROC_COMPUTE  _IOW(SDSAFS_IOC_MAGIC, 11, sdsafs_ioc_coproc_cmd_t)
  /* Execute a compute operation over a tensor inode range. */

#define SDSAFS_IOC_COPROC_RESULTS  _IOR(SDSAFS_IOC_MAGIC, 12, sdsafs_ioc_coproc_results_t)
  /* Read back computed float32 results. */

#define SDSAFS_IOC_COPROC_STATUS   _IOR(SDSAFS_IOC_MAGIC, 13, uint32_t)
  /* Query coprocessor status word. */

#define SDSAFS_IOC_COPROC_ABORT    _IO(SDSAFS_IOC_MAGIC, 14)
  /* Abort running computation. */

/* ---- TRIM / hole punching ---- */
#define SDSAFS_IOC_TRIM            _IOW(SDSAFS_IOC_MAGIC, 20, sdsafs_ioc_trim_t)
  /* Inform FS that a range is no longer needed (TRIM/DISCARD).
   * Decrements dict refcounts and marks sectors free. */

#define SDSAFS_IOC_FSCK            _IO(SDSAFS_IOC_MAGIC, 21)
  /* Trigger filesystem check (online). */

/* ==================================================================
 * Ioctl structures
 * ================================================================== */

#pragma pack(push, 1)

/* Activation vector: 4KB of int16_t values = 2048 elements */
typedef struct __attribute__((packed)) {
    uint64_t inode_number;               /* tensor inode to compute against*/
    int16_t  activations[2048];          /* 2048 × int16_t = 4096 bytes   */
} sdsafs_ioc_coproc_act_t;

/* Compute command: which rows to process */
typedef struct __attribute__((packed)) {
    uint64_t inode_number;               /* tensor inode                   */
    uint64_t start_row;                  /* 0-based row index (each row is */
                                         /* 4096 bytes / 2048 int16s)      */
    uint64_t row_count;                  /* number of rows to compute      */
    uint32_t operation;                  /* 0 = dot product (default)       */
                                         /* 1 = cosine similarity          */
                                         /* 2 = Euclidean distance          */
    uint32_t flags;                      /* reserved                       */
    uint8_t  _pad[36];                   /* pad to 64 bytes                */
} sdsafs_ioc_coproc_cmd_t;

/* Results buffer: up to 16384 float32 values = 64 KB */
typedef struct __attribute__((packed)) {
    uint64_t rows_computed;              /* actual count of results        */
    uint32_t status;                     /* coprocessor status flags       */
    uint32_t _pad;
    float    results[SDSA_COPROC_MAX_RESULTS]; /* 16384 × 4 = 65536 bytes  */
} sdsafs_ioc_coproc_results_t;

/* TRIM range */
typedef struct __attribute__((packed)) {
    uint64_t inode_number;
    uint64_t byte_offset;
    uint64_t byte_length;
} sdsafs_ioc_trim_t;

/* Stats */
typedef struct __attribute__((packed)) {
    uint64_t sectors_written;
    uint64_t sectors_read;
    uint64_t extents_on_disk;
    uint64_t dedup_hits;                 /* L1+L2 exact matches             */
    uint64_t dedup_near;                 /* L1+L2 near matches              */
    uint64_t temporal_hits;
    uint64_t tensor_sectors;
    uint64_t literal_sectors;
    uint64_t bytes_before_dedup;
    uint64_t bytes_after_dedup;
    uint64_t mac_failures;               /* tampering detected             */
} sdsafs_ioc_stats_t;

#pragma pack(pop)
```

### 5.3 Coprocessor Execution Flow

```
APP                          KERNEL/FUSE                    COPROC ENGINE
 │                               │                               │
 │ ioctl(LOAD_ACT, &act)         │                               │
 │──────────────────────────────>│                               │
 │                               │ sdsa_coprocessor_load_act()   │
 │                               │──────────────────────────────>│
 │                               │                               │ stores 2048 int16s
 │                               │<──────────────────────────────│
 │                               │                               │
 │ ioctl(COMPUTE, &cmd)          │                               │
 │──────────────────────────────>│                               │
 │                               │ sdsa_coprocessor_write_cmd()  │
 │                               │──────────────────────────────>│
 │                               │                               │
 │  (non-blocking return)        │     async compute thread      │
 │<──────────────────────────────│     ┌──────────────────┐      │
 │                               │     │ For each row:     │      │
 │  ioctl(STATUS)                │     │  read sector from │      │
 │──────────────────────────────>│     │  inode extent tree│      │
 │                               │     │  decrypt+decode   │      │
 │<──────────────────────────────│     │  sdsa_coprocessor  │      │
 │  SDSA_COPROC_BUSY             │     │  _dot_i16_simd()  │      │
 │                               │     │  → float32 result │      │
 │  ...poll...                   │     └──────────────────┘      │
 │                               │                               │
 │  ioctl(STATUS)                │                               │
 │──────────────────────────────>│                               │
 │<──────────────────────────────│                               │
 │  SDSA_COPROC_DONE             │                               │
 │                               │                               │
 │  ioctl(RESULTS, &res)         │                               │
 │──────────────────────────────>│  copy results to user buf     │
 │<──────────────────────────────│                               │
 │  rows_computed=16384          │                               │
```

### 5.4 FUSE Prototype Equivalent

For the FUSE prototype, the coprocessor API is exposed via a virtual file
in the mounted filesystem: `.sdsa/coproc`. Reading/writing this file
implements the same protocol:

```
# Load activation vector
echo -n $ACTIVATION_BINARY | dd of=/mnt/sdsa/.sdsa/coproc/activation bs=4096 count=1

# Issue compute command (16 bytes: start_row LE u64, row_count LE u64)
echo -n $COMPUTE_CMD | dd of=/mnt/sdsa/.sdsa/coproc/command bs=16 count=1

# Poll status (returns "BUSY\n" or "DONE\n" or "IDLE\n")
cat /mnt/sdsa/.sdsa/coproc/status

# Read results
dd if=/mnt/sdsa/.sdsa/coproc/results bs=65536 count=1
```

---

## 6. Crash Recovery

### 6.1 No-Journal Design Rationale

SDSA-FS has no journal because:

1. **Extents are immutable.** Once written to the extent heap, an extent
   sector is never modified in place. Overwrites create new extent sectors
   and update pointers atomically.

2. **Pointer updates are single-sector writes.** The inode's `sdsafs_extent_ptr_t`
   fields are within a 256-byte structure inside a 4096-byte sector. On
   modern disks (even spinning rust with 512e/4Kn sectors), a 4KB sector
   write is atomic — you either get the old data or the new data, never a
   torn write.

3. **Bitmap updates are deferred.** The free bitmap is updated *after* new
   data is on disk and pointers are updated. If a crash occurs before the
   bitmap write, the old extent sectors are still there — just temporarily
   "leaked" (fsck reclaims them).

### 6.2 Superblock fsck_state

```
SDSAFS_FSCK_CLEAN     (0) — normal operation
SDSAFS_FSCK_REPLAYING (1) — fsck in progress
SDSAFS_FSCK_DIRTY     (2) — unclean unmount detected
```

On mount:
- If `fsck_state == SDSAFS_FSCK_CLEAN`: normal mount, skip fsck.
- If `fsck_state == SDSAFS_FSCK_DIRTY`: run online fsck before accepting writes.
- Set `fsck_state = SDSAFS_FSCK_REPLAYING`, run fsck, then set back to CLEAN.

On unmount: set `fsck_state = SDSAFS_FSCK_CLEAN`, write superblock.

### 6.3 fsck Algorithm

```
sdsafs_fsck(fs):
  1. VALIDATE SUPERBLOCK
     - Verify magic == SDSAFS_MAGIC
     - Verify checksum (BLAKE2b-256 over bytes 0..4063)
     - Check version compatibility
     - Mount count increments

  2. REBUILD FREE BITMAP
     - Start with all bits = 0 (free)
     - Mark sectors 0..(inode_table_end) as allocated
     - Mark superblock, bitmap header, bitmap data as allocated
     - PASS 1: Walk all inodes, mark every referenced sector as allocated
       * Each extent_ptr → mark start_sector..start_sector+sector_count-1
       * Each indirect block → mark its sector
     - PASS 2: Walk extent heap from heap_start to heap_tail
       * Any sector NOT marked in PASS 1 but within heap range is a
         "leaked" extent (orphaned by crash mid-overwrite). Reclaim it.
     - Recalculate free_count

  3. VALIDATE INODES
     For each inode (0..max_inodes):
       a. Skip inode_number == 0 (never allocated)
       b. If file_size == 0 and name_len == 0 → unallocated, skip
       c. Validate each extent_ptr:
          - start_sector within device bounds
          - start_sector + sector_count within device bounds
          - If extent_count > 0: verify each extent's crc_crumb
          - If extent_count == 0: bulk sector, verify MAC (requires key)
       d. Walk indirect blocks:
          - Verify magic == 0x4B4C424E49494449 ("IDINBLK")
          - Verify parent_inode == current inode
          - Recurse into ptrs[], validate each
       e. If SDSAFS_INODE_FLAG_CHECKSUMMED:
          - Reconstruct entire file, verify content_hash
          - Mismatch → flag file as corrupted (clear checksum flag,
            set inode.modified_time to 0 as "damaged" marker)

  4. VALIDATE EXTENT HEAP
     - Scan all extent sectors within [extent_heap_start, extent_heap_tail]
     - For each sdsafs_extent_on_disk_t, verify crc_crumb
     - Corrupted extents can be tolerated if no inode references them
       (they are unreachable garbage). If an inode DOES reference a
       corrupted extent → mark that file as damaged.

  5. VALIDATE DICTIONARY STORE
     - For each dictionary namespace:
       - Verify magic == 0x54434944
       - Verify namespace_id matches position
       - Verify refcount matches actual number of inodes using it
         (walk all inodes, count dict_namespace references)

  6. WRITE SUPERBLOCK
     - Set fsck_state = SDSAFS_FSCK_CLEAN
     - Update checksum
     - Write sector 0
```

### 6.4 Crash Scenarios and Recovery

| Crash point | What happens | fsck recovery |
|---|---|---|
| Mid-extent-write (writing extent sectors) | Extent sectors are partially written | fsck PASS 3: extent sectors beyond heap_tail are ignored (heap_tail not updated yet). Partially-written sector has invalid extent headers → orphaned, no inode references it, reclaimed. |
| After extent write, before inode update | New extents on disk, inode still points to old | Old data still intact. New extents are leaked (orphaned). fsck PASS 2 reclaims leaked sectors. No data loss. |
| After inode write, before bitmap update | New extents referenced, bitmap says they're free | fsck PASS 1 marks them allocated. Old extent sectors may still be marked allocated (conservative). fsck PASS 2 checks: if no inode references a sector, reclaim it. |
| Mid-inode write (partial) | Inode sector torn | The first field is `inode_number`. If it's zero or garbage, fsck skips this inode entry (treats as unallocated). File appears deleted — but extent data is still on disk (orphaned). In a future version, we could scan the extent heap for extents with known structure to attempt recovery. |
| Mid-superblock write | Superblock torn | fsck validates checksum first. If checksum fails, try reading alternate superblock (sector SDSA_SECTOR_SIZE, a backup copy). If both fail, manual recovery needed. |

### 6.5 Backup Superblock

Sector 1 contains a byte-for-byte copy of sector 0's superblock. Updated
atomically after the primary superblock write. On mount, if the primary
checksum fails, try the backup.

---

## 7. Memory Layout

### 7.1 What Stays in RAM

| Structure | RAM Footprint | Notes |
|---|---|---|
| Superblock copy | 4 KB | Single sector, read at mount |
| Free bitmap | ceil(total_sectors / 8) bytes | For 1 TiB: 32 MB. Always resident. |
| Inode cache | Variable (LRU) | Up to `sdsafs_cache_max_inodes` × 256 bytes. Default: 10,000 = 2.5 MB. |
| Extent-sector cache | Variable (LRU) | Up to `sdsafs_cache_max_extent_sectors` × 4 KB. Default: 8192 = 32 MB. |
| Dictionary engines | Per-namespace: 49 KB L1 + 512 KB L2 + 256 KB V² pool | Default max: 16 engines = ~13 MB. |
| Active engine cache | Pointers | Unordered map: namespace_id → sdsa_engine_t*. Negligible. |

**Total default RAM:** ~32 MB (bitmap) + 2.5 MB (inodes) + 32 MB (extent cache) + 13 MB (dictionaries) = **~80 MB**. On a 39 GB system, this is trivially affordable.

### 7.2 Versioned Inode Cache

Inodes are cached in memory with a version counter:

```c
struct sdsafs_inode_cache_entry {
    sdsafs_inode_t inode;
    uint64_t       disk_version;  /* incremented on each writeback */
    bool           dirty;
    time_t         last_access;
};
```

A background writeback daemon flushes dirty inodes and the superblock every
5 seconds, or immediately on `fsync()` / `sync()`.

### 7.3 Extent Sector Cache

The extent-sector cache is a simple LRU of 4 KB sectors read from the extent
heap. Since extents are immutable, cached sectors are never invalidated
(except by TRIM, which removes the inode reference — the sector data is still
valid in cache until evicted). Cache key: `(start_sector, namespace_id)`.

### 7.4 What Is NOT in RAM (unlike current NBD server)

| NBD Server (current) | SDSA-FS (native) |
|---|---|
| `unordered_map<uint64_t, vector<extent>>` | No — extents live on disk, cached LRU |
| `unordered_map<uint64_t, bulk_entry>` | No — bulk sectors live on disk |
| All extents for all sectors | Only hot extents (LRU cache) |
| 39 GB usable for data | 39 GB - 80 MB = ~38.9 GB usable for data + OS |

The current NBD server was limited to 1 GiB because all extent metadata
was held in RAM. The native FS can handle multi-TB devices with a fixed
~80 MB RAM overhead.

---

## 8. Prototype Plan

### Phase 1: FUSE Prototype (Weeks 1-4)

**Goal:** Validate the architecture, iterate on the design without kernel
module complexity.

```c
/* FUSE operations implemented: */
static struct fuse_operations sdsafs_fuse_ops = {
    .getattr    = sdsafs_fuse_getattr,
    .readdir    = sdsafs_fuse_readdir,
    .open       = sdsafs_fuse_open,
    .read       = sdsafs_fuse_read,       /* §4 read path                 */
    .write      = sdsafs_fuse_write,      /* §3 write path                */
    .truncate   = sdsafs_fuse_truncate,
    .unlink     = sdsafs_fuse_unlink,
    .mkdir      = sdsafs_fuse_mkdir,
    .rmdir      = sdsafs_fuse_rmdir,
    .rename     = sdsafs_fuse_rename,
    .fsync      = sdsafs_fuse_fsync,
    .ioctl      = sdsafs_fuse_ioctl,      /* §5 coprocessor API           */
    .fallocate  = sdsafs_fuse_fallocate,  /* TRIM/hole punching           */
    .init       = sdsafs_fuse_init,
    .destroy    = sdsafs_fuse_destroy,
};
```

**FUSE-specific simplifications:**
- Single-threaded initially (FUSE `-s` flag). Add `-o clone_fd` + threading later.
- `mmap` the backing file for direct sector access (avoid `pread`/`pwrite` overhead).
- Use the existing `dedup_engine.o`, `sdsa_cdc.o`, `sdsa_crypto.o` objects directly
  (they already compile with `-msse4.1` and have no kernel dependencies).
- No need for `copy_from_user`/`copy_to_user` — FUSE handles that.

**FUSE prototype file structure:**
```
src/sdsafs/
├── sdsafs_fuse.cpp          # FUSE main + operation dispatch
├── sdsafs_superblock.cpp    # Superblock read/write/validate
├── sdsafs_inode.cpp         # Inode tree read/write/walk
├── sdsafs_extent.cpp        # Extent heap append/read/reclaim
├── sdsafs_bitmap.cpp        # Free bitmap allocation/free
├── sdsafs_write.cpp         # §3 write path
├── sdsafs_read.cpp          # §4 read path
├── sdsafs_coproc_ioctl.cpp  # §5 ioctl handlers
├── sdsafs_fsck.cpp          # §6 fsck implementation
├── sdsafs_cache.cpp         # LRU caches for inodes + extents
├── sdsafs_keyring.cpp       # Key derivation, wrapping, per-file keys
├── sdsafs_dict.cpp          # Dictionary namespace management
├── sdsafs_mkfs.cpp          # mkfs.sdsafs tool (creates superblock)
└── CMakeLists.txt           # Build system
```

**Phase 1 Milestones:**
1. `mkfs.sdsafs` creates a valid filesystem image (empty).
2. Mount via FUSE, create a file, write data, read it back.
3. Unmount, remount, verify data persists (survives restart!).
4. TRIM/DISCARD deletes data and frees space.
5. Coprocessor API works end-to-end (load activation, compute, fetch results).
6. fsck validates and repairs a deliberately corrupted image.

### Phase 2: Performance Optimization (Week 5)

- Add threading: one FUSE worker per CPU core.
- Implement `splice()` / `sendfile()` support for zero-copy reads.
- Tune cache sizes based on workload profiling.
- Add `mmap` support via FUSE `init()` → `direct_io` + `fuse_req_getgroups`.
- Profile with `perf` — identify hot paths, optimize SSE4.1 inner loops.

### Phase 3: Kernel Module (Weeks 6-10)

**Goal:** Port the validated FUSE prototype to a Linux kernel module.

**Key differences from FUSE:**
- Replace FUSE dispatch with VFS `struct file_operations`, `struct inode_operations`,
  `struct super_operations`, `struct address_space_operations`.
- Replace `mmap` of backing file with `submit_bio()` / `blkdev_get_by_path()`.
- Replace `malloc`/`free` with `kmalloc`/`kfree` (GFP_KERNEL / GFP_NOFS).
- Add `struct bio` completion handling for async I/O.
- Integrate with Linux crypto API (or keep libsodium as a statically-linked
  kernel library — non-trivial but possible for XChaCha20 + Argon2id).
- Replace `std::thread`/`std::atomic` with kernel `kthread_create`/`atomic_t`.
- Replace `std::unordered_map` with kernel `rhashtable` or `radix_tree`.
- Add `syncfs` / `->sync_fs` super operation for writeback.

**Kernel module file structure:**
```
src/sdsafs-kernel/
├── sdsafs_main.c            # module_init/module_exit, mount/unmount
├── sdsafs_super.c           # fill_super, put_super, sync_fs, statfs
├── sdsafs_inode.c           # iget, iput, new_inode, write_inode
├── sdsafs_file.c            # file_operations (read/write/mmap/ioctl)
├── sdsafs_dir.c             # inode_operations (create/lookup/unlink/mkdir)
├── sdsafs_extent.c          # Extent tree operations
├── sdsafs_bitmap.c          # Free space bitmap
├── sdsafs_fsck.c            # Online fsck
├── sdsafs_coproc.c          # Coprocessor ioctl handlers
├── sdsafs_crypto_kernel.c   # Crypto glue (libsodium statically linked)
├── sdsafs_kv.c              # Key/value cache for extent sectors
└── Kconfig / Makefile       # Kernel build integration
```

**Phase 3 Milestones:**
1. `insmod sdsafs.ko` — module loads, registers filesystem type.
2. `mount -t sdsafs /dev/sda /mnt/sdsa` — mount succeeds.
3. Basic `dd` write/read round-trip works.
4. `bonnie++` / `fio` benchmarks match or exceed FUSE performance.
5. Crash recovery: pull power mid-write, reboot, filesystem mounts cleanly.
6. TRIM via `fallocate(FALLOC_FL_PUNCH_HOLE)` works.

### Phase 4: Production Hardening (Weeks 11+)

- **ficlone / FIDEDUPERANGE:** Expose content-addressed clone via standard
  Linux ioctls. Two files with identical `content_hash` can share extent
  sectors (copy-on-write).
- **Encryption at rest:** Ensure key material is never paged to swap (mlock).
- **Secure deletion:** `shred`-like overwrite + key rotation ensures
  cryptographic erasure even if extent data is recovered from disk.
- **Snapshots:** Add a superblock-level snapshot table. Each snapshot is a
  copy of the inode table at a point in time. Extents are shared (immutable),
  so snapshots cost only inode table space.
- **Compression levels:** Allow per-inode dictionary size tuning
  (reduced dict for tiny files, expanded for large media).

---

## Appendix A: Extent On-Disk Size Calculation

```
sdsa_extent_t (in-memory, existing):
  uint16_t dict_index          =  2
  uint8_t  sparse_len          =  1
  uint8_t  ciphertext[72]      = 72
  uint8_t  mac[16]             = 16
  uint8_t  nonce[24]           = 24
  uint16_t raw_len             =  2
  Total                        = 117 bytes (packed)

Wait — let's recheck from the header:
  typedef struct {
      uint16_t dict_index;           2
      uint8_t  sparse_len;           1
      uint8_t  ciphertext[SDSA_SPARSE_MAX]; // 72
      uint8_t  mac[SDSA_CRYPTO_MAC_SIZE];   // 16
      uint8_t  nonce[SDSA_CRYPTO_NONCE_SIZE]; // 24
      uint16_t raw_len;              2
  } sdsa_extent_t;                  = 117 bytes

But the earlier comment said 105 bytes and 131 bytes. Let's trust the struct
definition: sizeof(sdsa_extent_t) = 2+1+72+16+24+2 = 117 bytes.
With `#pragma pack(push,1)`: exactly 117 bytes.

Per sector: 4096 / 117 = 35 extents (with 1 byte remainder).
SDSAFS_EXTENTS_PER_SECTOR = 35.

Adjust the extent sector struct:
  4096 - 2 (count) - 2 (pad) = 4092 bytes available
  4092 / 117 = 34 extents with 114 bytes remainder.

Better: drop the `count` field (use a sentinel extent with dict_index=0xFFFF)
and pack 35 extents:
  117 * 35 = 4095 bytes (1 byte padding).

Or keep count at the END of the sector so all 35 extents pack tightly.
Let's use: 35 extents * 117 bytes = 4095 bytes + 1 byte count = 4096.

```c
#pragma pack(push, 1)
typedef struct __attribute__((packed)) {
    sdsafs_extent_on_disk_t extents[35]; /* 35 × 118 = 4130... too big */
    /* Recalculate: 35 * 117 = 4095. 1 byte left for count. */
} sdsafs_extent_sector_t;  /* Actually 35*117+1 = 4096 */
#pragma pack(pop)
```

Wait, `sdsafs_extent_on_disk_t` adds 1 byte (`crc_crumb`) to `sdsa_extent_t`,
so it's 118 bytes. 35 * 118 = 4130 > 4096. So we get 34 extents:
34 * 118 = 4012 bytes. Remaining: 84 bytes for sector header.

Let's use 34 as SDSAFS_EXTENTS_PER_SECTOR and adjust:
- 2 bytes count
- 2 bytes flags/reserved
- 34 * 118 = 4012 bytes
- 80 bytes pad → 4096.
```

**Final extent sector layout:**

```c
#pragma pack(push, 1)
#define SDSAFS_EXTENTS_PER_SECTOR 34u

typedef struct __attribute__((packed)) {
    uint16_t count;                      /* number of extents (0..34)      */
    uint16_t flags;                      /* reserved                       */
    sdsafs_extent_on_disk_t extents[SDSAFS_EXTENTS_PER_SECTOR];
                                         /* 34 × 118 = 4012 bytes          */
    uint8_t  _pad[80];                   /* to 4096                        */
} sdsafs_extent_sector_t;
#pragma pack(pop)

static_assert(sizeof(sdsafs_extent_sector_t) == SDSA_SECTOR_SIZE,
              "Extent sector size mismatch");
```

And `sdsafs_extent_on_disk_t`:

```c
#pragma pack(push, 1)
typedef struct __attribute__((packed)) {
    uint16_t dict_index;                 /* 2                               */
    uint8_t  sparse_len;                 /* 1                               */
    uint8_t  ciphertext[SDSA_SPARSE_MAX];/* 72                              */
    uint8_t  mac[SDSA_CRYPTO_MAC_SIZE];  /* 16                              */
    uint8_t  nonce[SDSA_CRYPTO_NONCE_SIZE]; /* 24                          */
    uint16_t raw_len;                    /* 2                               */
    uint8_t  crc_crumb;                  /* 1: XOR of all 117 bytes above   */
} sdsafs_extent_on_disk_t;              /* = 118 bytes                      */
#pragma pack(pop)

static_assert(sizeof(sdsafs_extent_on_disk_t) == 118,
              "On-disk extent must be 118 bytes");
```

---

## Appendix B: Key Derivation and Key Wrapping

```
                    User Password (ASCII/UTF-8)
                           │
                           ▼
                    Argon2id(salt, opslimit, memlimit)
                           │
                           ▼
                    Derived Key (32 bytes)
                           │
              ┌────────────┤
              │            │
              ▼            ▼
       Wrap master key  Verify stored wrapped key
       (encrypt random   (decrypt + check MAC)
        32-byte key
        with derived)

Master key:
  - 32 bytes random (libsodium randombytes_buf)
  - Used for all per-file key wrapping
  - Never stored plaintext — only as wrapped_master_key[48] in superblock

Per-file key:
  - 32 bytes random, generated at file creation
  - Stored in inode.file_key[32], encrypted under master key
  - Nonce for per-file key encryption: first 24 bytes of inode_number (LE,
    zero-padded). This is deterministic and unique per inode.
  - MAC stored in inode.file_mac[16]

Why per-file keys?
  1. Secure deletion: zero the encrypted key + MAC. Even if extent data
     survives on disk, it cannot be decrypted.
  2. Key rotation: change master password → re-wrap all file keys
     (scan inode table, decrypt each file_key with old master, re-encrypt
     with new derived key). Does NOT require re-encrypting file data.
  3. Isolation: compromise of one file's key does not compromise others.
```

---

## Appendix C: Build Integration

The FUSE prototype links against existing SDSA objects:

```makefile
# SDSA-FS FUSE prototype
SDAFS_FUSE_SRC := src/sdsafs/sdsafs_fuse.cpp \
                  src/sdsafs/sdsafs_superblock.cpp \
                  src/sdsafs/sdsafs_inode.cpp \
                  src/sdsafs/sdsafs_extent.cpp \
                  src/sdsafs/sdsafs_bitmap.cpp \
                  src/sdsafs/sdsafs_write.cpp \
                  src/sdsafs/sdsafs_read.cpp \
                  src/sdsafs/sdsafs_coproc_ioctl.cpp \
                  src/sdsafs/sdsafs_fsck.cpp \
                  src/sdsafs/sdsafs_cache.cpp \
                  src/sdsafs/sdsafs_keyring.cpp \
                  src/sdsafs/sdsafs_dict.cpp

SDAFS_FUSE_OBJ := $(patsubst %.cpp,$(BUILDDIR)/%.o,$(SDAFS_FUSE_SRC))

SDAFS_MKFS_SRC := src/sdsafs/sdsafs_mkfs.cpp
SDAFS_MKFS_BIN := $(BUILDDIR)/mkfs.sdsafs

SDAFS_FUSE_BIN := $(BUILDDIR)/sdsafs-fuse
SDAFS_FSCK_BIN := $(BUILDDIR)/fsck.sdsafs

# Link against existing SDSA objects + libsodium + libfuse3
$(SDAFS_FUSE_BIN): $(SDAFS_FUSE_OBJ) $(ENGINE_OBJ) $(CDC_OBJ) \
                    $(CRYPTO_OBJ) $(COPROC_OBJ) $(TENSOR_STORE_OBJ)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@ -lsodium -lfuse3 $(LDFLAGS)

$(SDAFS_MKFS_BIN): $(SDAFS_MKFS_SRC) $(CRYPTO_OBJ)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@ -lsodium $(LDFLAGS)

$(SDAFS_FSCK_BIN): src/sdsafs/sdsafs_fsck_tool.cpp $(SDAFS_FUSE_OBJ) \
                    $(ENGINE_OBJ) $(CDC_OBJ) $(CRYPTO_OBJ)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $^ -o $@ -lsodium $(LDFLAGS)
```

---

*End of architecture document. Ready for implementation start.*