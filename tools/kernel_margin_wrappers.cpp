// Offline assembly probe for task 065; not linked into the engine.
#include "snb-q8_0-gemv.h"
#include "fa-q8_0-hc.h"
extern "C" void q8_n1(int64_t k,int64_t nrows,const uint8_t*w,const uint8_t*a,size_t ac,float*d,size_t dc,int64_t g0,int64_t g1){snb_q8_0_gemv_impl<1>(k,nrows,w,a,ac,d,dc,g0,g1);}
extern "C" void q8_n4(int64_t k,int64_t nrows,const uint8_t*w,const uint8_t*a,size_t ac,float*d,size_t dc,int64_t g0,int64_t g1){snb_q8_0_gemv_impl<4>(k,nrows,w,a,ac,d,dc,g0,g1);}
extern "C" void q8_pp(int64_t k,int64_t nrows,int64_t nc,const uint8_t*w,const uint8_t*a,size_t ac,float*d,size_t dc,int64_t g0,int64_t g1){snb_q8_0_gemm_q8(k,nrows,nc,w,a,ac,d,dc,g0,g1);}
extern "C" void fa_kq4(int64_t nb,const block_q8_0*k,const float*dk,const block_q8_0*q,const float*dq,float*out){ggml_fa_q8_0_kq_hc<4>(nb,k,dk,q,dq,out);}
extern "C" void fa_v4(int64_t nb, const ggml_fa_vrow * rows, const float * dv, float * y) {
    ggml_fa_q8_0_vmad_keys<GGML_FA_HC_V_KEYS, 4>(nb, 1, 4, 4, rows, dv, y);
}
extern "C" void fa_v8(int64_t nb, const ggml_fa_vrow * rows, const float * dv, float * y) {
    ggml_fa_q8_0_vmad_keys<GGML_FA_HC_V_KEYS, 8>(nb, 1, 8, 8, rows, dv, y);
}
