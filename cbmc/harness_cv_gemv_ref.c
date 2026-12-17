#include <assert.h>
#include <stdint.h>
#include "../rtl/cv_gemv_ref.h"

extern int8_t __VERIFIER_nondet_char(void);
extern uint8_t __VERIFIER_nondet_uchar(void);
extern uint32_t __VERIFIER_nondet_uint(void);
extern int __VERIFIER_nondet_int(void);
extern void __CPROVER_assume(_Bool);

/*
 * Proof 1: Exact W4A8-G32 Arithmetic Range, Zero Signed Overflow, and Exact Saturation
 * for ALL symbolic valid nibbles q in [-8,7], zero-point z in [-8,7], scale s in [0,255],
 * and activations x in [-128,127] on a 1-row, 2-group (64-element) dot product.
 */
void proof_cv_gemv_arith_and_saturation(void) {
    int8_t q[64];
    uint8_t s[2];
    int8_t z[2];
    int8_t x[64];
    uint8_t gz[2] = {0u, 0u};
    int32_t y[1] = {0};
    int64_t raw[1] = {0};

    for (uint32_t g = 0u; g < 2u; g++) {
        s[g] = __VERIFIER_nondet_uchar();
        z[g] = __VERIFIER_nondet_char();
        __CPROVER_assume(z[g] >= -8 && z[g] <= 7);
    }
    for (uint32_t i = 0u; i < 64u; i++) {
        q[i] = __VERIFIER_nondet_char();
        __CPROVER_assume(q[i] >= -8 && q[i] <= 7);
        x[i] = __VERIFIER_nondet_char();
    }

    int32_t rc = cv_gemv_ref_eval(1u, 2u, 0u, q, s, z, x, gz, y, raw);
    assert(rc == CV_OK);
    /* Exact mathematical upper bound for 2 groups: 2 * 255 * 32 * 15 * 128 = 31,334,400 */
    assert(raw[0] >= -31334400LL && raw[0] <= 31334400LL);
    assert((int64_t)y[0] == raw[0]);
}

extern int64_t __VERIFIER_nondet_longlong(void);

/*
 * Proof 2: Exhaustive int64 -> int32 Saturation Clamp Proof over ALL 2^64 bit-patterns!
 * Proves cv_sat32(v) clamps > 2^31-1 to INT32_MAX, < -2^31 to INT32_MIN, and is exact
 * identity on [-2^31, 2^31-1] with zero undefined behavior or signed overflow.
 */
void proof_cv_gemv_saturation_clamp(void) {
    int64_t v = __VERIFIER_nondet_longlong();
    int32_t y = cv_sat32(v);
    if (v > 2147483647LL) {
        assert(y == 2147483647L);
    } else if (v < -2147483648LL) {
        assert(y == (-2147483647L - 1L));
    } else {
        assert((int64_t)y == v);
    }
}

/*
 * Proof 3: SKIP_ZERO Equivalence + ABI/Range Guards Fail-Closed Proof
 * (Dedicated fixed-dimension calls so CBMC avoids dead-path loop unrolling
 *  and proves exact fail-closed behavior with --unwinding-assertions.)
 */
void proof_cv_gemv_guards_and_skip(void) {
    int8_t q[64], z[2], x[64], x_zeroed[64];
    uint8_t s[2] = {100u, 200u}, gz[2] = {0u, 1u}, gz0[2] = {0u, 0u};
    int32_t y1[1] = {0}, y2[1] = {0};

    for (uint32_t i = 0u; i < 64u; i++) {
        q[i] = 3;
        x[i] = (i < 32u) ? 10 : -50;
        x_zeroed[i] = (i < 32u) ? 10 : 0;
    }
    z[0] = -2; z[1] = 1;

    int mode = __VERIFIER_nondet_int();
    if (mode == 0) {
        /* SKIP_ZERO=1 with gz[1]=1 MUST equal SKIP_ZERO=0 with group 1 activations zeroed */
        int32_t rc1 = cv_gemv_ref_eval(1u, 2u, 1u, q, s, z, x, gz, y1, NULL);
        int32_t rc2 = cv_gemv_ref_eval(1u, 2u, 0u, q, s, z, x_zeroed, gz0, y2, NULL);
        assert(rc1 == CV_OK && rc2 == CV_OK);
        assert(y1[0] == y2[0]);
    } else if (mode == 1) {
        /* NULL pointer rejected */
        int32_t rc = cv_gemv_ref_eval(1u, 2u, 0u, NULL, s, z, x, gz0, y1, NULL);
        assert(rc == CV_NULL_ARG);
    } else if (mode == 2) {
        /* Out-of-range zero-point z > 7 or z < -8 rejected */
        int8_t bad_z = __VERIFIER_nondet_char();
        __CPROVER_assume(bad_z < -8 || bad_z > 7);
        z[0] = bad_z;
        int32_t rc = cv_gemv_ref_eval(1u, 2u, 0u, q, s, z, x, gz0, y1, NULL);
        assert(rc == CV_BAD_RANGE);
    } else {
        /* Out-of-range nibble q > 7 or q < -8 rejected */
        int8_t bad_q = __VERIFIER_nondet_char();
        __CPROVER_assume(bad_q < -8 || bad_q > 7);
        q[5] = bad_q;
        int32_t rc = cv_gemv_ref_eval(1u, 2u, 0u, q, s, z, x, gz0, y1, NULL);
        assert(rc == CV_BAD_RANGE);
    }
}

/*
 * Proof 4: Symbolic Invalid Dimension Guard Proof (rows=0 or >CV_MAX_ROWS,
 * groups=0 or >CV_MAX_GROUPS) with --unwind 1 proving early return before any loop!
 */
void proof_cv_gemv_bad_dim_guards(void) {
    int8_t q[32] = {0}, z[1] = {0}, x[32] = {0};
    uint8_t s[1] = {1u}, gz[1] = {0u};
    int32_t y[1] = {0};
    uint32_t r = __VERIFIER_nondet_uint();
    uint32_t g = __VERIFIER_nondet_uint();
    __CPROVER_assume(r == 0u || r > CV_MAX_ROWS || g == 0u || g > CV_MAX_GROUPS);
    int32_t rc = cv_gemv_ref_eval(r, g, 0u, q, s, z, x, gz, y, NULL);
    assert(rc == CV_BAD_DIM);
}
