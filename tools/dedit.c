/* dedit: split a zstd dictionary into header and content, or finalize raw content.
 *
 *   dedit content DICT OUT_CONTENT
 *       writes the dictionary's raw content (everything after magic, dictionary ID,
 *       entropy tables and repeat offsets) and prints {"header_bytes":..,"content_bytes":..}
 *   dedit finalize --size BYTES --dict-id ID --level L CONTENT SAMPLES OUT_DICT
 *       ZDICT_finalizeDictionary on CONTENT with the newline-separated SAMPLES (records
 *       contain no '\n'); content beyond the budget is dropped from the front, as libzstd
 *       does. Prints {"dict_bytes":..,"content_bytes_kept":..}
 *
 * Uses the pinned zstd's internal ZSTD_loadCEntropy to find where the content starts.
 */
#define ZSTD_STATIC_LINKING_ONLY
#define ZDICT_STATIC_LINKING_ONLY
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "zstd_compress_internal.h"
#include "zdict.h"

static void die(const char *m) { fprintf(stderr, "dedit: %s\n", m); exit(2); }

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die(strerror(errno));
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc(n > 0 ? n : 1);
    if (!b || fread(b, 1, n, f) != (size_t)n) die("read failed");
    fclose(f);
    *len = n;
    return b;
}

static void spit(const char *path, const void *b, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(b, 1, n, f) != n || fclose(f) != 0) die("write failed");
}

int main(int argc, char **argv) {
    if (argc >= 4 && strcmp(argv[1], "content") == 0) {
        size_t n;
        char *d = slurp(argv[2], &n);
        if (n < 8 || MEM_readLE32(d) != ZSTD_MAGIC_DICTIONARY) die("not a zstd dictionary");
        ZSTD_compressedBlockState_t *bs = malloc(sizeof *bs);
        void *ws = malloc(ENTROPY_WORKSPACE_SIZE);
        size_t h = ZSTD_loadCEntropy(bs, ws, d, n);
        if (ZSTD_isError(h)) die(ZSTD_getErrorName(h));
        spit(argv[3], d + h, n - h);
        printf("{\"header_bytes\":%zu,\"content_bytes\":%zu}\n", h, n - h);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "finalize") == 0) {
        unsigned long size = 0, id = 0; int level = 3; const char *pos[3]; int np = 0;
        for (int i = 2; i < argc; i++) {
            if (!strcmp(argv[i], "--size") && i + 1 < argc) size = strtoul(argv[++i], 0, 10);
            else if (!strcmp(argv[i], "--dict-id") && i + 1 < argc) id = strtoul(argv[++i], 0, 10);
            else if (!strcmp(argv[i], "--level") && i + 1 < argc) level = atoi(argv[++i]);
            else if (np < 3) pos[np++] = argv[i];
            else die("too many arguments");
        }
        if (np != 3 || !size || !id) die("usage: finalize --size B --dict-id ID --level L CONTENT SAMPLES OUT");
        size_t cn, sn;
        char *content = slurp(pos[0], &cn);
        char *raw = slurp(pos[1], &sn);
        size_t n = 0, cap = 1024, w = 0, start = 0;
        size_t *sizes = malloc(cap * sizeof *sizes);
        for (size_t p = 0; p < sn; p++) {
            if (raw[p] != '\n') continue;
            size_t L = p - start;
            memmove(raw + w, raw + start, L);
            w += L;
            if (n == cap) sizes = realloc(sizes, (cap *= 2) * sizeof *sizes);
            sizes[n++] = L;
            start = p + 1;
        }
        if (start != sn) die("samples file must end with a newline");
        void *out = malloc(size);
        ZDICT_params_t z = {.compressionLevel = level, .notificationLevel = 0, .dictID = (unsigned)id};
        size_t r = ZDICT_finalizeDictionary(out, size, content, cn, raw, sizes, (unsigned)n, z);
        if (ZDICT_isError(r)) die(ZDICT_getErrorName(r));
        spit(pos[2], out, r);
        ZSTD_compressedBlockState_t *bs = malloc(sizeof *bs);
        void *ws = malloc(ENTROPY_WORKSPACE_SIZE);
        size_t h = ZSTD_loadCEntropy(bs, ws, out, r);
        printf("{\"dict_bytes\":%zu,\"content_bytes_kept\":%zu}\n", r, ZSTD_isError(h) ? 0 : r - h);
        return 0;
    }
    die("usage: dedit content DICT OUT | dedit finalize --size B --dict-id ID --level L CONTENT SAMPLES OUT");
}
