/* dtrain: train one zstd dictionary with COVER or FastCOVER using libzstd's dictBuilder.
 *
 * Samples are read from a file of newline-terminated records (records contain no '\n').
 * Prints one JSON object with the chosen parameters, training time and peak memory.
 *
 *   dtrain --method fastcover|cover --size BYTES --dict-id ID --level L \
 *          [--k K] [--d D] [--f F] [--accel A] [--optimize --steps S --split P] \
 *          SAMPLES OUT_DICT
 *
 * Without --optimize, k and d are used as given (one training run). With --optimize,
 * libzstd's own parameter search runs (k/d of 0 mean "search"), scoring candidates on
 * the last (1 - split) of the samples, as `zstd --train` does.
 * Training is single-threaded so that timings are comparable.
 */
#define ZDICT_STATIC_LINKING_ONLY
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "zdict.h"
#include "zstd.h"

static void die(const char *msg) {
    fprintf(stderr, "dtrain: %s\n", msg);
    exit(2);
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *method = NULL, *samples_path = NULL, *out_path = NULL;
    unsigned long size = 0, dict_id = 0, k = 0, d = 0, f = 20, accel = 1, steps = 4;
    int level = 3, optimize = 0;
    double split = 1.0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
#define OPT(name) (strcmp(a, name) == 0 && v && (++i, 1))
        if (OPT("--method")) method = v;
        else if (OPT("--size")) size = strtoul(v, NULL, 10);
        else if (OPT("--dict-id")) dict_id = strtoul(v, NULL, 10);
        else if (OPT("--level")) level = atoi(v);
        else if (OPT("--k")) k = strtoul(v, NULL, 10);
        else if (OPT("--d")) d = strtoul(v, NULL, 10);
        else if (OPT("--f")) f = strtoul(v, NULL, 10);
        else if (OPT("--accel")) accel = strtoul(v, NULL, 10);
        else if (OPT("--steps")) steps = strtoul(v, NULL, 10);
        else if (OPT("--split")) split = atof(v);
        else if (strcmp(a, "--optimize") == 0) optimize = 1;
        else if (!samples_path) samples_path = a;
        else if (!out_path) out_path = a;
        else die("unexpected argument");
#undef OPT
    }
    if (!method || !samples_path || !out_path || !size || !dict_id) die("missing required argument");
    int cover = strcmp(method, "cover") == 0;
    if (!cover && strcmp(method, "fastcover") != 0) die("--method must be cover or fastcover");

    FILE *fp = fopen(samples_path, "rb");
    if (!fp) die(strerror(errno));
    fseek(fp, 0, SEEK_END);
    long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *raw = malloc(len > 0 ? len : 1);
    if (!raw || fread(raw, 1, len, fp) != (size_t)len) die("cannot read samples");
    fclose(fp);

    /* Split at newlines; pack records contiguously without separators. */
    size_t n = 0, cap = 1024, w = 0;
    size_t *sizes = malloc(cap * sizeof(size_t));
    long start = 0;
    for (long p = 0; p < len; p++) {
        if (raw[p] != '\n') continue;
        size_t L = p - start;
        memmove(raw + w, raw + start, L);
        w += L;
        if (n == cap) sizes = realloc(sizes, (cap *= 2) * sizeof(size_t));
        sizes[n++] = L;
        start = p + 1;
    }
    if (start != len) die("samples file must end with a newline");

    void *dict = malloc(size);
    ZDICT_params_t z = {.compressionLevel = level, .notificationLevel = 0, .dictID = (unsigned)dict_id};
    size_t r;
    double t0 = now();
    if (cover) {
        ZDICT_cover_params_t p = {.k = k, .d = d, .steps = steps, .nbThreads = 1,
                                  .splitPoint = split, .zParams = z};
        r = optimize ? ZDICT_optimizeTrainFromBuffer_cover(dict, size, raw, sizes, n, &p)
                     : ZDICT_trainFromBuffer_cover(dict, size, raw, sizes, n, p);
        k = p.k, d = p.d, steps = p.steps, split = p.splitPoint;
    } else {
        ZDICT_fastCover_params_t p = {.k = k, .d = d, .f = f, .accel = accel, .steps = steps,
                                      .nbThreads = 1, .splitPoint = split, .zParams = z};
        r = optimize ? ZDICT_optimizeTrainFromBuffer_fastCover(dict, size, raw, sizes, n, &p)
                     : ZDICT_trainFromBuffer_fastCover(dict, size, raw, sizes, n, p);
        k = p.k, d = p.d, f = p.f, accel = p.accel, steps = p.steps, split = p.splitPoint;
    }
    double secs = now() - t0;
    if (ZDICT_isError(r)) die(ZDICT_getErrorName(r));

    FILE *out = fopen(out_path, "wb");
    if (!out || fwrite(dict, 1, r, out) != r || fclose(out) != 0) die("cannot write dictionary");

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("{\"method\":\"%s\",\"optimize\":%s,\"dict_bytes\":%zu,\"dict_id\":%u,\"level\":%d,"
           "\"k\":%lu,\"d\":%lu,\"f\":%lu,\"accel\":%lu,\"steps\":%lu,\"split\":%g,"
           "\"n_samples\":%zu,\"sample_bytes\":%zu,\"train_seconds\":%.6f,\"peak_rss_kb\":%ld,"
           "\"zstd_version\":\"%s\"}\n",
           method, optimize ? "true" : "false", r, ZDICT_getDictID(dict, r), level, k, d,
           cover ? 0UL : f, cover ? 0UL : accel, steps, split, n, w, secs, ru.ru_maxrss,
           ZSTD_versionString());
    return 0;
}
