#pragma once

#include <metal_stdlib>

using namespace metal;

// NVFP4 pages (kv_paging.h SplashKvNvfp4, kv::Format::Nvfp4): the KV format
// Qwen4-35B-A3B was trained with, as vLLM (_store_qat_row) and SGLang
// (fp4_quant_blocks with COMPRESSED_KV) store it. Each block of 16
// consecutive dimensions of a (KV head, token) holds 16 E2M1 codes, two a
// byte, dimension 2j in the low nibble and 2j + 1 in the high one, and one
// E4M3 scale byte; no other scale. A block of values x stores:
// - scale: amax = max |x|, y = amax x (1 / 6) in fp32, clamped to 2^-9 (the
//   E4M3 byte 0x01, an all-zero block's) and 448, rounded to E4M3 to nearest
//   even; a block holding a NaN or an infinity stores 0x7F (E4M3's NaN), so
//   that it reads back non-finite as a BF16 page's would;
// - codes: |x| against the scaled midpoints of the E2M1 magnitudes 0, 0.5,
//   1, 1.5, 2, 3, 4, 6, ties to the even code (vLLM's comparisons: every
//   midpoint times the scale is exact in fp32), the count of those that hold;
//   bit 3 the sign of a code that is not zero.
// A value reads as its magnitude times its block's scale, exact in BF16 (at
// most 5 significant bits). The engine's kernels build with fast math, which
// may fold isnan and isinf away and drops NaN in max: the store tells a
// non-finite block by its values' BF16 exponent bits, takes the rounding's
// exponent from the fp32 bits, and the read makes a NaN block's values NaN by
// their bits.

// The midpoints between consecutive E2M1 magnitudes, in a scale's units.
constant float SplashNvfp4Midpoints[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
// The E4M3 byte of a NaN, a non-finite block's scale.
constant uint SplashNvfp4NanScale = 0x7Fu;
// The 2^14 a code's E2M1 magnitude lacks in half's exponent and mantissa,
// which splash_nvfp4_scaled_of folds into a block's scale.
constant float SplashNvfp4CodeScale = 0x1p14f;

// The E4M3 scale of a block's largest magnitude `amax`, rounded to nearest
// even: a multiple of its binade's quantum, 2^(e - 3) for an exponent e of
// at least -6, E4M3's smallest normal, below which the quantum is 2^-9.
inline float splash_nvfp4_scale(float amax) {
  const float y = clamp(amax * (1.0f / 6.0f), 0x1p-9f, 448.0f);
  const uint exponent = max(as_type<uint>(y) >> 23, 127u - 6u) - 3u;
  const float quantum = as_type<float>(exponent << 23), inverse = as_type<float>((254u - exponent) << 23);
  return rint(y * inverse) * quantum;
}

// The E4M3 byte of a scale splash_nvfp4_scale gives, which is exact in half
// once divided by 256 (2^-17 to 1.75): its exponent and three mantissa bits.
inline uint splash_nvfp4_scale_byte(float scale) {
  return uint(as_type<ushort>(half(scale * (1.0f / 256.0f)))) >> 7;
}

// The 4-bit code of `value` at its block's `scale`.
inline uint splash_nvfp4_code(bfloat value, float scale) {
  const float magnitude = abs(float(value));
  uint code = 0;
#pragma unroll
  for (uint m = 0; m < 7; ++m)
    code += uint(m % 2 ? magnitude >= SplashNvfp4Midpoints[m] * scale : magnitude > SplashNvfp4Midpoints[m] * scale);
  return code && (as_type<ushort>(value) & 0x8000u) ? code | 8u : code;
}

// The code of a store's lane's value and its block's scale byte, the block
// the 16 lanes of its half of the simdgroup, every lane of which takes part.
struct SplashNvfp4Lane {
  uint code;
  uint scale;
};
inline SplashNvfp4Lane splash_nvfp4_quantize_lane(bfloat value) {
  float amax = abs(float(value));
  uint nonfinite = (as_type<ushort>(value) & 0x7F80u) == 0x7F80u;
#pragma unroll
  for (ushort mask = 8; mask; mask >>= 1) {
    amax = max(amax, simd_shuffle_xor(amax, mask));
    nonfinite |= simd_shuffle_xor(nonfinite, mask);
  }
  const float scale = splash_nvfp4_scale(amax);
  return {splash_nvfp4_code(value, scale), nonfinite ? SplashNvfp4NanScale : splash_nvfp4_scale_byte(scale)};
}

// The bits a NaN block's values read as, ORed into each value's: every
// value of a 0x7F block is NaN.
inline ushort splash_nvfp4_nan_bits(uint scale_byte) {
  return scale_byte == SplashNvfp4NanScale ? ushort(0x7FC0u) : ushort(0);
}

// The scale of an E4M3 byte (splash_nvfp4_scale_byte's inverse) times
// SplashNvfp4CodeScale, folded in once per block (every finite product has at
// most 5 mantissa bits, exact in fp32 and BF16): the byte as half's bits reads
// 2^-8 of its scale, for half's exponent bias against E4M3's. 0x7F's scale is
// 480, which the read's bits turn into NaN (splash_nvfp4_nan_bits).
inline float splash_nvfp4_scaled_of(uint byte) {
  return float(as_type<half>(ushort((byte & 0x7Fu) << 7))) * (0x1p8f * SplashNvfp4CodeScale);
}

// Two packed codes in `byte` (low nibble first) at `scaled`
// (splash_nvfp4_scaled_of), as two BF16s in one uint word: every finite
// product has zero low 16 fp32 bits, so the high half-word is exact.
inline uint splash_nvfp4_pair_word(uint byte, float scaled, uint nan2) {
  const float p0 = float(as_type<half>(ushort((byte & 7u) << 9))) * scaled;
  const float p1 = float(as_type<half>(ushort((byte & 0x70u) << 5))) * scaled;
  return (as_type<uint>(p0) >> 16) | (as_type<uint>(p1) & 0xFFFF0000u) |
         ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24) | nan2;
}

// One block's 16 values: its 8 code bytes `codes` (dimension 2j in byte j's
// low nibble) at its scale byte, as 16 BF16s, the low dimensions first.
constant uint SplashNvfp4PairBits[256] = {
    0x00000000u, 0x00003f00u, 0x00003f80u, 0x00003fc0u, 0x00004000u, 0x00004040u, 0x00004080u, 0x000040c0u,
    0x00008000u, 0x0000bf00u, 0x0000bf80u, 0x0000bfc0u, 0x0000c000u, 0x0000c040u, 0x0000c080u, 0x0000c0c0u,
    0x3f000000u, 0x3f003f00u, 0x3f003f80u, 0x3f003fc0u, 0x3f004000u, 0x3f004040u, 0x3f004080u, 0x3f0040c0u,
    0x3f008000u, 0x3f00bf00u, 0x3f00bf80u, 0x3f00bfc0u, 0x3f00c000u, 0x3f00c040u, 0x3f00c080u, 0x3f00c0c0u,
    0x3f800000u, 0x3f803f00u, 0x3f803f80u, 0x3f803fc0u, 0x3f804000u, 0x3f804040u, 0x3f804080u, 0x3f8040c0u,
    0x3f808000u, 0x3f80bf00u, 0x3f80bf80u, 0x3f80bfc0u, 0x3f80c000u, 0x3f80c040u, 0x3f80c080u, 0x3f80c0c0u,
    0x3fc00000u, 0x3fc03f00u, 0x3fc03f80u, 0x3fc03fc0u, 0x3fc04000u, 0x3fc04040u, 0x3fc04080u, 0x3fc040c0u,
    0x3fc08000u, 0x3fc0bf00u, 0x3fc0bf80u, 0x3fc0bfc0u, 0x3fc0c000u, 0x3fc0c040u, 0x3fc0c080u, 0x3fc0c0c0u,
    0x40000000u, 0x40003f00u, 0x40003f80u, 0x40003fc0u, 0x40004000u, 0x40004040u, 0x40004080u, 0x400040c0u,
    0x40008000u, 0x4000bf00u, 0x4000bf80u, 0x4000bfc0u, 0x4000c000u, 0x4000c040u, 0x4000c080u, 0x4000c0c0u,
    0x40400000u, 0x40403f00u, 0x40403f80u, 0x40403fc0u, 0x40404000u, 0x40404040u, 0x40404080u, 0x404040c0u,
    0x40408000u, 0x4040bf00u, 0x4040bf80u, 0x4040bfc0u, 0x4040c000u, 0x4040c040u, 0x4040c080u, 0x4040c0c0u,
    0x40800000u, 0x40803f00u, 0x40803f80u, 0x40803fc0u, 0x40804000u, 0x40804040u, 0x40804080u, 0x408040c0u,
    0x40808000u, 0x4080bf00u, 0x4080bf80u, 0x4080bfc0u, 0x4080c000u, 0x4080c040u, 0x4080c080u, 0x4080c0c0u,
    0x40c00000u, 0x40c03f00u, 0x40c03f80u, 0x40c03fc0u, 0x40c04000u, 0x40c04040u, 0x40c04080u, 0x40c040c0u,
    0x40c08000u, 0x40c0bf00u, 0x40c0bf80u, 0x40c0bfc0u, 0x40c0c000u, 0x40c0c040u, 0x40c0c080u, 0x40c0c0c0u,
    0x80000000u, 0x80003f00u, 0x80003f80u, 0x80003fc0u, 0x80004000u, 0x80004040u, 0x80004080u, 0x800040c0u,
    0x80008000u, 0x8000bf00u, 0x8000bf80u, 0x8000bfc0u, 0x8000c000u, 0x8000c040u, 0x8000c080u, 0x8000c0c0u,
    0xbf000000u, 0xbf003f00u, 0xbf003f80u, 0xbf003fc0u, 0xbf004000u, 0xbf004040u, 0xbf004080u, 0xbf0040c0u,
    0xbf008000u, 0xbf00bf00u, 0xbf00bf80u, 0xbf00bfc0u, 0xbf00c000u, 0xbf00c040u, 0xbf00c080u, 0xbf00c0c0u,
    0xbf800000u, 0xbf803f00u, 0xbf803f80u, 0xbf803fc0u, 0xbf804000u, 0xbf804040u, 0xbf804080u, 0xbf8040c0u,
    0xbf808000u, 0xbf80bf00u, 0xbf80bf80u, 0xbf80bfc0u, 0xbf80c000u, 0xbf80c040u, 0xbf80c080u, 0xbf80c0c0u,
    0xbfc00000u, 0xbfc03f00u, 0xbfc03f80u, 0xbfc03fc0u, 0xbfc04000u, 0xbfc04040u, 0xbfc04080u, 0xbfc040c0u,
    0xbfc08000u, 0xbfc0bf00u, 0xbfc0bf80u, 0xbfc0bfc0u, 0xbfc0c000u, 0xbfc0c040u, 0xbfc0c080u, 0xbfc0c0c0u,
    0xc0000000u, 0xc0003f00u, 0xc0003f80u, 0xc0003fc0u, 0xc0004000u, 0xc0004040u, 0xc0004080u, 0xc00040c0u,
    0xc0008000u, 0xc000bf00u, 0xc000bf80u, 0xc000bfc0u, 0xc000c000u, 0xc000c040u, 0xc000c080u, 0xc000c0c0u,
    0xc0400000u, 0xc0403f00u, 0xc0403f80u, 0xc0403fc0u, 0xc0404000u, 0xc0404040u, 0xc0404080u, 0xc04040c0u,
    0xc0408000u, 0xc040bf00u, 0xc040bf80u, 0xc040bfc0u, 0xc040c000u, 0xc040c040u, 0xc040c080u, 0xc040c0c0u,
    0xc0800000u, 0xc0803f00u, 0xc0803f80u, 0xc0803fc0u, 0xc0804000u, 0xc0804040u, 0xc0804080u, 0xc08040c0u,
    0xc0808000u, 0xc080bf00u, 0xc080bf80u, 0xc080bfc0u, 0xc080c000u, 0xc080c040u, 0xc080c080u, 0xc080c0c0u,
    0xc0c00000u, 0xc0c03f00u, 0xc0c03f80u, 0xc0c03fc0u, 0xc0c04000u, 0xc0c04040u, 0xc0c04080u, 0xc0c040c0u,
    0xc0c08000u, 0xc0c0bf00u, 0xc0c0bf80u, 0xc0c0bfc0u, 0xc0c0c000u, 0xc0c0c040u, 0xc0c0c080u, 0xc0c0c0c0u,
};
inline uint splash_nvfp4_expand_byte(uint byte, bfloat2 scale2, uint nan2) {
  const uint bits = SplashNvfp4PairBits[byte];
  return as_type<uint>(as_type<bfloat2>(bits) * scale2) | (bits & 0x80008000u) | nan2;
}

// One block's 16 values: its 8 code bytes `codes` (dimension 2j in byte j's
// low nibble) at its scale byte, as 16 BF16s, the low dimensions first.
inline void splash_nvfp4_expand(uint2 codes, uint scale_byte, thread uint4 &low, thread uint4 &high) {
  const bfloat scale = bfloat(float(as_type<half>(ushort((scale_byte & 0x7Fu) << 7))) * 256.0f);
  const bfloat2 scale2 = bfloat2(scale);
  const uint nan = uint(splash_nvfp4_nan_bits(scale_byte));
  const uint nan2 = nan | (nan << 16);
  const uchar4 b0 = as_type<uchar4>(codes.x), b1 = as_type<uchar4>(codes.y);
  low = uint4(splash_nvfp4_expand_byte(b0.x, scale2, nan2),
              splash_nvfp4_expand_byte(b0.y, scale2, nan2),
              splash_nvfp4_expand_byte(b0.z, scale2, nan2),
              splash_nvfp4_expand_byte(b0.w, scale2, nan2));
  high = uint4(splash_nvfp4_expand_byte(b1.x, scale2, nan2),
               splash_nvfp4_expand_byte(b1.y, scale2, nan2),
               splash_nvfp4_expand_byte(b1.z, scale2, nan2),
               splash_nvfp4_expand_byte(b1.w, scale2, nan2));
}
