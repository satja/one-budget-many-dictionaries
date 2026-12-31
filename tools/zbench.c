/* zbench: per-record zstd compression with preloaded dictionaries; bytes, speed and memory.
 *
 *   zbench --level L [--repeat R] [--batch N] RECORDS ASSIGN [DICT ...]
 *
 * RECORDS: newline-terminated records (no '\n' inside). ASSIGN: one line per record with the
 * index of its dictionary in the DICT list, or -1 for none. Every record is compressed as its
 * own frame (checksum off, content size on, dictionary ID on, as configs/protocol.json), then
 * decompressed and compared. Dictionaries are loaded once as CDict/DDict before timing; the
 * best of R passes is reported for compression and decompression (single thread).
 * With --batch N, up to N consecutive records with the same dictionary index form one frame
 * (records joined by their '\n', as in RECORDS); raw_bytes still counts record bytes only.
 * Prints one JSON object.
 */
#define ZSTD_STATIC_LINKING_ONLY
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "zstd.h"

static void die(const char *m) { fprintf(stderr, "zbench: %s\n", m); exit(2); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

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

int main(int argc, char **argv) {
    int level = 3, repeat = 3, i = 1;
    long batch = 1;
    for (; i < argc && argv[i][0] == '-' && argv[i][1] == '-'; i++) {
        if (!strcmp(argv[i], "--level") && i + 1 < argc) level = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) repeat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = atol(argv[++i]);
        else die("unknown option");
    }
    if (argc - i < 2) die("usage: zbench --level L [--repeat R] [--batch N] RECORDS ASSIGN [DICT ...]");
    if (batch < 1) die("--batch must be >= 1");
    size_t rlen, alen;
    char *raw = slurp(argv[i], &rlen);
    char *asg = slurp(argv[i + 1], &alen);
    int nd = argc - i - 2;
    ZSTD_CDict **cd = calloc(nd > 0 ? nd : 1, sizeof *cd);
    ZSTD_DDict **dd = calloc(nd > 0 ? nd : 1, sizeof *dd);
    size_t dict_bytes = 0, cmem = 0, dmem = 0;
    double read_seconds = 0.0, cdict_seconds = 0.0, ddict_seconds = 0.0;
    for (int k = 0; k < nd; k++) {
        size_t n;
        double t0 = now();
        char *d = slurp(argv[i + 2 + k], &n);
        read_seconds += now() - t0;
        dict_bytes += n;
        t0 = now();
        cd[k] = ZSTD_createCDict(d, n, level);
        cdict_seconds += now() - t0;
        t0 = now();
        dd[k] = ZSTD_createDDict(d, n);
        ddict_seconds += now() - t0;
        if (!cd[k] || !dd[k]) die("bad dictionary");
        cmem += ZSTD_sizeof_CDict(cd[k]);
        dmem += ZSTD_sizeof_DDict(dd[k]);
        free(d);
    }
    size_t cap = 1024, n = 0;
    size_t *off = malloc(cap * sizeof *off), *len = malloc(cap * sizeof *len);
    int *which = malloc(cap * sizeof *which);
    size_t start = 0;
    char *ap = asg;
    for (size_t p = 0; p < rlen; p++) {
        if (raw[p] != '\n') continue;
        if (n == cap) {
            cap *= 2;
            off = realloc(off, cap * sizeof *off); len = realloc(len, cap * sizeof *len);
            which = realloc(which, cap * sizeof *which);
        }
        off[n] = start; len[n] = p - start;
        char *e;
        long w = strtol(ap, &e, 10);
        if (e == ap) die("ASSIGN has fewer lines than RECORDS");
        if (w >= nd) die("dictionary index out of range");
        which[n++] = (int)w;
        ap = e;
        start = p + 1;
    }
    size_t maxlen = 0, raw_bytes = 0, n_records = n;
    for (size_t k = 0; k < n; k++) raw_bytes += len[k];
    if (batch > 1) {                   /* merge runs of records into frames */
        size_t m = 0;
        for (size_t k = 0; k < n;) {
            size_t j = k + 1;
            while (j < n && (long)(j - k) < batch && which[j] == which[k]) j++;
            off[m] = off[k]; len[m] = off[j - 1] + len[j - 1] - off[k]; which[m] = which[k];
            m++;
            k = j;
        }
        n = m;
    }
    for (size_t k = 0; k < n; k++) if (len[k] > maxlen) maxlen = len[k];
    /* output space: each frame's own bound, not n times the largest one */
    size_t *foff = malloc((n + 1) * sizeof *foff);
    if (!foff) die("out of memory");
    foff[0] = 0;
    for (size_t k = 0; k < n; k++) foff[k + 1] = foff[k] + ZSTD_compressBound(len[k]);
    char *frames = malloc(foff[n] ? foff[n] : 1);
    size_t *flen = malloc((n ? n : 1) * sizeof *flen);
    char *back = malloc(maxlen ? maxlen : 1);
    if (!frames || !flen || !back) die("out of memory");
    ZSTD_CCtx *cc = ZSTD_createCCtx();
    ZSTD_DCtx *dc = ZSTD_createDCtx();
    ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_checksumFlag, 0);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_contentSizeFlag, 1);
    ZSTD_CCtx_setParameter(cc, ZSTD_c_dictIDFlag, 1);
    double best_c = 1e30, best_d = 1e30;
    size_t total = 0;
    for (int r = 0; r < repeat; r++) {
        double t0 = now();
        total = 0;
        for (size_t k = 0; k < n; k++) {
            ZSTD_CCtx_refCDict(cc, which[k] >= 0 ? cd[which[k]] : NULL);
            size_t c = ZSTD_compress2(cc, frames + foff[k], foff[k + 1] - foff[k], raw + off[k], len[k]);
            if (ZSTD_isError(c)) die(ZSTD_getErrorName(c));
            flen[k] = c;
            total += c;
        }
        double tc = now() - t0;
        if (tc < best_c) best_c = tc;
        t0 = now();
        for (size_t k = 0; k < n; k++) {
            size_t d = which[k] >= 0
                ? ZSTD_decompress_usingDDict(dc, back, maxlen, frames + foff[k], flen[k], dd[which[k]])
                : ZSTD_decompressDCtx(dc, back, maxlen, frames + foff[k], flen[k]);
            if (ZSTD_isError(d) || d != len[k]) die("decompression failed");
        }
        double td = now() - t0;
        if (td < best_d) best_d = td;
    }
    for (size_t k = 0; k < n; k++) {   /* exactness check, outside timing */
        size_t d = which[k] >= 0
            ? ZSTD_decompress_usingDDict(dc, back, maxlen, frames + foff[k], flen[k], dd[which[k]])
            : ZSTD_decompressDCtx(dc, back, maxlen, frames + foff[k], flen[k]);
        if (d != len[k] || memcmp(back, raw + off[k], d) != 0) die("roundtrip mismatch");
    }
    printf("{\"n_records\":%zu,\"n_frames\":%zu,\"batch\":%ld,\"raw_bytes\":%zu,\"compressed_bytes\":%zu,\"n_dictionaries\":%d,"
           "\"dictionary_bytes\":%zu,\"cdict_memory_bytes\":%zu,\"ddict_memory_bytes\":%zu,"
           "\"dictionary_read_seconds\":%.9f,\"cdict_create_seconds\":%.9f,\"ddict_create_seconds\":%.9f,"
           "\"cctx_memory_bytes\":%zu,\"dctx_memory_bytes\":%zu,\"compress_seconds\":%.6f,"
           "\"decompress_seconds\":%.6f,\"compress_MBps\":%.2f,\"decompress_MBps\":%.2f,"
           "\"repeat\":%d,\"level\":%d,\"zstd_version\":\"%s\",\"roundtrip\":true}\n",
           n_records, n, batch, raw_bytes, total, nd, dict_bytes, cmem, dmem,
           read_seconds, cdict_seconds, ddict_seconds, ZSTD_sizeof_CCtx(cc), ZSTD_sizeof_DCtx(dc),
           best_c, best_d, raw_bytes / best_c / 1e6, raw_bytes / best_d / 1e6, repeat, level, ZSTD_versionString());
    return 0;
}
