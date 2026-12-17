/*
 * Native C11 CLI for Corvel CV-GEMV W4A8-G32 exact integer reference kernel (cv_gemv_ref.c).
 * Reads compact plain-text fixture format:
 *   ROWS GROUPS SKIP_ZERO
 *   group_zero[0..GROUPS-1]
 *   x[0..GROUPS*32-1]
 *   For each row r in 0..ROWS-1:
 *     s[r,0..GROUPS-1]
 *     z[r,0..GROUPS-1]
 *     q[r,0..GROUPS*32-1]
 * Prints JSON with status, exact int32 y[] array, and FNV-1a 64-bit digest.
 */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "cv_gemv_ref.h"

static uint64_t fnv64_i32(const int32_t *vals, uint32_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    const uint64_t prime = 0x100000001b3ULL;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t u = (uint32_t)vals[i];
        for (int b = 0; b < 4; b++) {
            uint8_t byte = (uint8_t)((u >> (b * 8)) & 0xFFu);
            h = (h ^ (uint64_t)byte) * prime;
        }
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <fixture.txt>\n", argv[0]);
        return 2;
    }
    FILE *fp = fopen(argv[1], "r");
    if (!fp) {
        fprintf(stderr, "Cannot open %s\n", argv[1]);
        return 2;
    }

    uint32_t rows = 0, groups = 0, skip_u = 0;
    if (fscanf(fp, "%u %u %u", &rows, &groups, &skip_u) != 3) {
        fclose(fp);
        return 2;
    }
    if (rows == 0 || rows > CV_MAX_ROWS || groups == 0 || groups > CV_MAX_GROUPS) {
        fclose(fp);
        printf("{\"status\":%d,\"y\":[]}\n", CV_BAD_DIM);
        return 0;
    }

    uint32_t cols = groups * CV_GROUP_SIZE;
    uint8_t *gz = (uint8_t *)calloc(groups, sizeof(uint8_t));
    int8_t *x = (int8_t *)calloc(cols, sizeof(int8_t));
    uint8_t *s = (uint8_t *)calloc((size_t)rows * groups, sizeof(uint8_t));
    int8_t *z = (int8_t *)calloc((size_t)rows * groups, sizeof(int8_t));
    int8_t *q = (int8_t *)calloc((size_t)rows * cols, sizeof(int8_t));
    int32_t *y = (int32_t *)calloc(rows, sizeof(int32_t));

    int v = 0;
    for (uint32_t g = 0; g < groups; g++) {
        if (fscanf(fp, "%d", &v) != 1) { fclose(fp); return 2; }
        gz[g] = (uint8_t)(v ? 1 : 0);
    }
    for (uint32_t c = 0; c < cols; c++) {
        if (fscanf(fp, "%d", &v) != 1) { fclose(fp); return 2; }
        x[c] = (int8_t)v;
    }
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t g = 0; g < groups; g++) {
            if (fscanf(fp, "%d", &v) != 1) { fclose(fp); return 2; }
            s[r * groups + g] = (uint8_t)v;
        }
        for (uint32_t g = 0; g < groups; g++) {
            if (fscanf(fp, "%d", &v) != 1) { fclose(fp); return 2; }
            z[r * groups + g] = (int8_t)v;
        }
        for (uint32_t c = 0; c < cols; c++) {
            if (fscanf(fp, "%d", &v) != 1) { fclose(fp); return 2; }
            q[(size_t)r * cols + c] = (int8_t)v;
        }
    }
    fclose(fp);

    int32_t rc = cv_gemv_ref_eval(rows, groups, (uint8_t)(skip_u ? 1 : 0), q, s, z, x, gz, y, NULL);
    printf("{\"status\":%d,\"rows\":%u,\"groups\":%u,\"y_fnv64\":\"%016" PRIx64 "\",\"y\":[",
           (int)rc, rows, groups, fnv64_i32(y, rows));
    for (uint32_t r = 0; r < rows; r++) {
        printf("%s%" PRId32, r ? "," : "", y[r]);
    }
    printf("]}\n");

    free(gz); free(x); free(s); free(z); free(q); free(y);
    return 0;
}
