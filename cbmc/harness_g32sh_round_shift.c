/*
 * CBMC Exhaustive Proof Harness for core_r18_g32sh.sv 3-Bit Rounded Block-Shift Identity:
 *   ((x + 2^(k-1)) >>> k) == (x >>> k) + ((x >>> (k-1)) & 1)
 * Verified over all signed 25-bit integers x in [-16777216, +16777215] and all k in [0..7].
 * Compile with -DCBMC_FAULT_DROP_RND_BIT to verify negative-control counterexample detection.
 */
#include <assert.h>
#include <stdint.h>

extern int32_t nondet_i32(void);
extern uint32_t nondet_u32(void);
extern void __CPROVER_assume(_Bool);

static int32_t arith_rshift(int32_t x, uint32_t k) {
    if (k == 0u) {
        return x;
    }
    if (x >= 0) {
        return x >> k;
    }
    return -(((-x) + (1 << k) - 1) >> k);
}

static int32_t hw_g32sh_round_shift(int32_t x, uint32_t k) {
    if (k == 0u) {
        return x;
    }
    int32_t s_sh = arith_rshift(x, k);
#ifdef CBMC_FAULT_DROP_RND_BIT
    int32_t rnd_bit = 0;
#else
    int32_t rnd_bit = (int32_t)(((uint32_t)x >> (k - 1u)) & 1u);
#endif
    return s_sh + rnd_bit;
}

static int32_t spec_g32sh_round_shift(int32_t x, uint32_t k) {
    if (k == 0u) {
        return x;
    }
    int32_t sum = x + (1 << (k - 1u));
    return arith_rshift(sum, k);
}

void proof_g32sh_identity_exhaustive(void) {
    int32_t x = nondet_i32();
    uint32_t k = nondet_u32();
    __CPROVER_assume(x >= -16777216 && x <= 16777215);
    __CPROVER_assume(k <= 7u);
    int32_t hw = hw_g32sh_round_shift(x, k);
    int32_t sp = spec_g32sh_round_shift(x, k);
    assert(hw == sp);
    assert(hw >= -16777216 && hw <= 16777215);
}
