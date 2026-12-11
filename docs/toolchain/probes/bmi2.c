/* BMI1/BMI2 probe (Haswell): pext/bextr and friends do not exist on Sandy Bridge.
 * snb_scan --self-test expects hits (pext/mulx/bextr/andn/...). */
#include <immintrin.h>
#include <stdint.h>

uint64_t probe_bmi2(uint64_t a, uint64_t mask) {
    return _pext_u64(a, mask) ^ (uint64_t) _bextr_u64(a, 3, 9);
}
