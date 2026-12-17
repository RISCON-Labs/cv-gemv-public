#ifndef CV_GEMV_REF_H
#define CV_GEMV_REF_H

#include <stddef.h>
#include <stdint.h>

#define CV_OK          0
#define CV_NULL_ARG    1
#define CV_BAD_DIM     2
#define CV_BAD_RANGE   3

#define CV_GROUP_SIZE  32u
#define CV_MAX_ROWS    4096u
#define CV_MAX_GROUPS  256u  /* up to COLS = 8192 */

/*
 * Freestanding exact W4A8-G32 integer reference kernel matching Corvel CV-GEMV SPEC.md
 * and core_r16.sv (PAIR_REG = 0/1/2/3).
 *
 * Weight nibble q in [-8, 7], zero point z in [-8, 7], scale s in [0, 255],
 * activation x in [-128, 127]. Exact int64 row accumulation + single final int32 saturation.
 */
int32_t cv_sat32(int64_t v);

int32_t cv_gemv_ref_eval(
    uint32_t rows,
    uint32_t groups,
    uint8_t skip_zero,
    const int8_t *q,           /* [rows * groups * 32], each in [-8, 7] */
    const uint8_t *s,          /* [rows * groups], each in [0, 255] */
    const int8_t *z,           /* [rows * groups], each in [-8, 7] */
    const int8_t *x,           /* [groups * 32], each in [-128, 127] */
    const uint8_t *group_zero, /* [groups], 0 or 1 */
    int32_t *out_y,            /* [rows] */
    int64_t *out_acc_raw       /* optional [rows], may be NULL */
);

#endif /* CV_GEMV_REF_H */
