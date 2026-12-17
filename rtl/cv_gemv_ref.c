#include "cv_gemv_ref.h"

int32_t cv_sat32(int64_t v) {
    if (v > (int64_t)2147483647LL) {
        return (int32_t)2147483647L;
    }
    if (v < (int64_t)-2147483648LL) {
        return (int32_t)(-2147483647L - 1L);
    }
    return (int32_t)v;
}

int32_t cv_gemv_ref_eval(
    uint32_t rows,
    uint32_t groups,
    uint8_t skip_zero,
    const int8_t *q,
    const uint8_t *s,
    const int8_t *z,
    const int8_t *x,
    const uint8_t *group_zero,
    int32_t *out_y,
    int64_t *out_acc_raw
) {
    if (!q || !s || !z || !x || !group_zero || !out_y) {
        return CV_NULL_ARG;
    }
    if (rows == 0u || rows > CV_MAX_ROWS || groups == 0u || groups > CV_MAX_GROUPS) {
        return CV_BAD_DIM;
    }

    uint32_t cols = groups * CV_GROUP_SIZE;

    for (uint32_t r = 0u; r < rows; r++) {
        int64_t row_acc = 0;
        for (uint32_t g = 0u; g < groups; g++) {
            uint32_t meta_idx = r * groups + g;
            int32_t zv = (int32_t)z[meta_idx];
            if (zv < -8 || zv > 7) {
                return CV_BAD_RANGE;
            }
            int32_t sv = (int32_t)s[meta_idx];

            if (skip_zero && group_zero[g]) {
                /* Still validate q range in skipped groups? No, hardware skips reading skipped groups. */
                continue;
            }

            int32_t gsum = 0;
            uint32_t base_c = g * CV_GROUP_SIZE;
            uint32_t row_off = r * cols + base_c;
            for (uint32_t k = 0u; k < CV_GROUP_SIZE; k++) {
                int32_t qv = (int32_t)q[row_off + k];
                if (qv < -8 || qv > 7) {
                    return CV_BAD_RANGE;
                }
                int32_t xv = (int32_t)x[base_c + k];
                int32_t dq = qv - zv; /* in [-15, 15] */
                gsum += dq * xv;      /* |dq*xv| <= 1920, |gsum| <= 61440 */
            }
            int64_t prod = (int64_t)sv * (int64_t)gsum; /* |prod| <= 15,667,200 */
            row_acc += prod;
        }
        if (out_acc_raw) {
            out_acc_raw[r] = row_acc;
        }
        out_y[r] = cv_sat32(row_acc);
    }
    return CV_OK;
}
