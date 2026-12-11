// Finite IEEE binary32 arithmetic on raw words, RNE, with subnormals.
// No BF16/TF32 conversion and no SFPU unpack/pack rounding. Multiplication is
// reused from existing fp32_scalar_scale_reader.cpp (not its TTNN epilogue).
#pragma once
#include <cstdint>
namespace native_embedding_fp32 {
inline uint64_t round_shift_right(uint64_t value, uint32_t shift) {
    if (shift == 0) return value;
    if (shift >= 64) return 0;
    const uint64_t truncated = value >> shift;
    const uint64_t mask = (uint64_t{1} << shift) - 1;
    const uint64_t remainder = value & mask;
    const uint64_t halfway = uint64_t{1} << (shift - 1);
    return truncated +
        (remainder > halfway ||
         (remainder == halfway && (truncated & uint64_t{1})));
}

inline void normalized_significand(
    uint32_t bits, uint32_t& significand, int32_t& exponent) {
    const uint32_t encoded_exponent = (bits >> 23) & 0xffu;
    significand = bits & 0x007fffffu;
    if (encoded_exponent != 0) {
        significand |= 0x00800000u;
        exponent = static_cast<int32_t>(encoded_exponent) - 127;
        return;
    }
    exponent = -126;
    while ((significand & 0x00800000u) == 0) {
        significand <<= 1;
        --exponent;
    }
}

inline uint32_t multiply_rne(uint32_t left, uint32_t right) {
    const uint32_t sign = (left ^ right) & 0x80000000u;
    const uint32_t left_exp = (left >> 23) & 0xffu;
    const uint32_t right_exp = (right >> 23) & 0xffu;
    const uint32_t left_fraction = left & 0x007fffffu;
    const uint32_t right_fraction = right & 0x007fffffu;

    if (left_exp == 0xffu || right_exp == 0xffu) {
        if ((left_exp == 0xffu && left_fraction != 0) ||
            (right_exp == 0xffu && right_fraction != 0))
            return 0x7fc00000u;
        if ((left_exp == 0 && left_fraction == 0) ||
            (right_exp == 0 && right_fraction == 0))
            return 0x7fc00000u;
        return sign | 0x7f800000u;
    }
    if ((left_exp == 0 && left_fraction == 0) ||
        (right_exp == 0 && right_fraction == 0))
        return sign;

    uint32_t left_sig, right_sig;
    int32_t left_unbiased, right_unbiased;
    normalized_significand(left, left_sig, left_unbiased);
    normalized_significand(right, right_sig, right_unbiased);
    const uint64_t product =
        static_cast<uint64_t>(left_sig) * static_cast<uint64_t>(right_sig);
    const bool high = (product & (uint64_t{1} << 47)) != 0;
    int32_t result_unbiased = left_unbiased + right_unbiased + (high ? 1 : 0);
    int32_t encoded = result_unbiased + 127;
    if (encoded >= 0xff) return sign | 0x7f800000u;

    if (encoded <= 0) {
        const int32_t subnormal_shift =
            -(left_unbiased + right_unbiased + 103);
        if (subnormal_shift >= 64) return sign;
        uint64_t fraction = round_shift_right(
            product, static_cast<uint32_t>(subnormal_shift));
        if (fraction >= 0x00800000u)
            return sign | 0x00800000u;
        return sign | static_cast<uint32_t>(fraction);
    }

    const uint32_t shift = high ? 24 : 23;
    uint64_t significand = round_shift_right(product, shift);
    if (significand == 0x01000000u) {
        significand >>= 1;
        ++encoded;
        if (encoded >= 0xff) return sign | 0x7f800000u;
    }
    return sign | (static_cast<uint32_t>(encoded) << 23) |
        (static_cast<uint32_t>(significand) & 0x007fffffu);
}


inline uint64_t shift_jam(uint64_t value,uint32_t shift){
 if(!shift)return value;
 if(shift>=64)return value?1:0;
 return (value>>shift)|((value&((uint64_t(1)<<shift)-1))?1:0);
}
inline uint32_t add_rne(uint32_t a,uint32_t b){
 uint32_t am=a&0x7fffffffu,bm=b&0x7fffffffu;
 if(am>0x7f800000u||bm>0x7f800000u)return 0x7fc00000u;
 if(am==0x7f800000u||bm==0x7f800000u){
  if(am==bm&&((a^b)&0x80000000u))return 0x7fc00000u;
  return am==0x7f800000u?a:b;
 }
 if(!am&&!bm)return a&b&0x80000000u;
 if(!am)return b;
 if(!bm)return a;
 if(am<bm){uint32_t t=a;a=b;b=t;t=am;am=bm;bm=t;}
 uint32_t ea=(a>>23)&255u,eb=(b>>23)&255u;
 uint64_t sa=uint64_t((a&0x7fffffu)|(ea?0x800000u:0u))<<3;
 uint64_t sb=uint64_t((b&0x7fffffu)|(eb?0x800000u:0u))<<3;
 if(!ea)ea=1;
 if(!eb)eb=1;
 sb=shift_jam(sb,ea-eb);uint64_t sum;
 if(((a^b)&0x80000000u)==0){
  sum=sa+sb;if(sum>=(uint64_t(1)<<27)){sum=shift_jam(sum,1);++ea;}
 }else{
  sum=sa-sb;if(!sum)return 0;
  while(sum<(uint64_t(1)<<26)&&ea>1){sum<<=1;--ea;}
 }
 uint32_t encoded=(ea==1&&sum<(uint64_t(1)<<26))?0:ea;
 uint32_t significand=uint32_t(sum>>3),tail=uint32_t(sum&7);
 if(tail>4||(tail==4&&(significand&1)))++significand;
 if(!encoded){if(significand>=0x800000u)encoded=1;}
 else if(significand>=0x1000000u){significand>>=1;++encoded;}
 if(encoded>=255)return (a&0x80000000u)|0x7f800000u;
 return (a&0x80000000u)|(encoded<<23)|(significand&0x7fffffu);
}
inline uint32_t reciprocal_count_rne(uint32_t n){
 if(!n)return 0x7f800000u;
 uint32_t lg=0;for(uint32_t t=n;t>1;t>>=1)++lg;
 const uint32_t ceil=lg+((n&(n-1))?1:0);
 const uint64_t numerator=uint64_t(1)<<(23+ceil);
 // Explicit unsigned long division avoids a new device-runtime libcall.
 uint64_t remainder=0,quotient=0;
 for(int bit=int(23+ceil);bit>=0;--bit){remainder=(remainder<<1)|((numerator>>bit)&1);if(remainder>=n){remainder-=n;quotient|=uint64_t(1)<<bit;}}
 if(remainder*2>n||(remainder*2==n&&(quotient&1)))++quotient;
 uint32_t exponent=127-ceil;
 if(quotient>=0x1000000u){quotient>>=1;++exponent;}
 return (exponent<<23)|(uint32_t(quotient)&0x7fffffu);
}
} // namespace native_embedding_fp32
