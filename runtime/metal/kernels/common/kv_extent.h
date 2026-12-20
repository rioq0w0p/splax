#pragma once

#include "metal/abi/KvExtent.h"
#include "metal/kernels/common/kv_paging.h"
#include <metal_stdlib>

using namespace metal;

// Kernels reach a KV page through its entry (abi/KvExtent.h): the GPU address
// of the extent that holds it, with the page's index in the low bits. Every
// kernel that touches KV pages forms the pointers to one KV head's slab of
// each of a page's tensors in one layer the same way, with
// SplashKvAddressing: splash_kv_offset places the layer's regions in the
// extent, whose 64-bit offsets it adds to the extent's address, and the page
// index functions of kv_paging.h place the page and the head in each region.

inline uint splash_kv_page_index(SplashKvPage page) {
  return uint(page) & SPLASH_KV_PAGE_INDEX_MASK;
}

inline device uchar *splash_kv_extent(SplashKvPage page, uint index) {
  return reinterpret_cast<device uchar *>(page - index);
}

// One page's bytes of keys (or values) and of their scales in one layer, and
// a (KV head, token)'s (kv_paging.h SplashKvFormat).
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvPageBytes {
  static constexpr constant uint TokenData = splash_kv_data_bytes<CacheElement, HeadDim>();
  static constexpr constant uint TokenScale = splash_kv_scale_bytes<CacheElement, HeadDim>();
  static constexpr constant uint Data = KVHeads * SplashKvPageTokens * TokenData;
  static constexpr constant uint Scale = KVHeads * SplashKvPageTokens * TokenScale;
};

// One KV head's slab of each tensor of a page, its format's stored elements
// and scales; a format without scales has none.
template <typename CacheElement> struct SplashKvPageTensors {
  device typename SplashKvFormat<CacheElement>::Stored *keys;
  device typename SplashKvFormat<CacheElement>::Stored *values;
  device typename SplashKvFormat<CacheElement>::Scale *key_scales;
  device typename SplashKvFormat<CacheElement>::Scale *value_scales;
};

// A page's slabs, by bytes of the format's: a head's slab of a tensor starts
// at its page's bytes and the heads' before it, a slab holding the head's
// rows of every token of the page, its scales likewise.
template <uint KVHeads, uint HeadDim, typename CacheElement> struct SplashKvAddressing {
  using Bytes = SplashKvPageBytes<KVHeads, HeadDim, CacheElement>;
  using Format = SplashKvFormat<CacheElement>;
  uint layer_offset;
  uint head;
  uint page_stride_data;
  uint page_stride_scale;
  ulong key_scales_offset;
  ulong values_offset;
  ulong value_scales_offset;

  SplashKvAddressing(SplashKvLayer kv, uint kv_head)
      : layer_offset(kv.offset), head(kv_head),
        page_stride_data((kv.extent_pages & SPLASH_KV_LAYER_PAGE_MAJOR)
                             ? (kv.extent_pages & ~SPLASH_KV_LAYER_PAGE_MAJOR)
                             : Bytes::Data),
        page_stride_scale((kv.extent_pages & SPLASH_KV_LAYER_PAGE_MAJOR)
                              ? (kv.extent_pages & ~SPLASH_KV_LAYER_PAGE_MAJOR)
                              : Bytes::Scale),
        key_scales_offset((kv.extent_pages & SPLASH_KV_LAYER_PAGE_MAJOR)
                              ? ulong(Bytes::Data)
                              : splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                                 0, SPLASH_KV_KEY_SCALES, 0)),
        values_offset((kv.extent_pages & SPLASH_KV_LAYER_PAGE_MAJOR)
                          ? ulong(Bytes::Data) + ulong(Bytes::Scale)
                          : splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                             0, SPLASH_KV_VALUES, 0)),
        value_scales_offset((kv.extent_pages & SPLASH_KV_LAYER_PAGE_MAJOR)
                                ? 2 * ulong(Bytes::Data) + ulong(Bytes::Scale)
                                : splash_kv_offset(kv.extent_pages, Bytes::Data, Bytes::Scale,
                                                   0, SPLASH_KV_VALUE_SCALES, 0)) {}

  // A format of one element a dimension (INT8, BF16) places its slabs by
  // the element index functions (kv_paging.h), whose elements are its bytes
  // a (KV head, token) over its element's; any other by those bytes.
  // Branchless across SoA (page_stride_data == Bytes::Data) and page-major
  // extents (page_stride_data == page_bytes).
  SplashKvPageTensors<CacheElement> page(SplashKvPage entry) const {
    using Stored = typename Format::Stored;
    using Scale = typename Format::Scale;
    const uint index = splash_kv_page_index(entry);
    device uchar *region = splash_kv_extent(entry, index) + layer_offset;
    const ulong data_page = ulong(index) * page_stride_data;
    const ulong scale_page = ulong(index) * page_stride_scale;
    SplashKvPageTensors<CacheElement> tensors{};
    if constexpr (splash_kv_element_per_dimension<CacheElement>()) {
      static_assert(Bytes::TokenData == HeadDim * sizeof(Stored) &&
                        (!Format::TokenScales || Bytes::TokenScale == sizeof(Scale)),
                    "an element a dimension and a scale a (KV head, token)");
      tensors.keys = reinterpret_cast<device Stored *>(region + data_page) +
                     splash_kv_key_index<KVHeads, HeadDim>(0, head, 0, 0);
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset + data_page) +
                       splash_kv_value_index<KVHeads, HeadDim>(0, head, 0, 0);
      if constexpr (Format::TokenScales) {
        const ulong scale_index = splash_q8_scale_index<KVHeads>(0, head, 0);
        tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset + scale_page) + scale_index;
        tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset + scale_page) + scale_index;
      }
    } else {
      const ulong data = data_page + ulong(head) * SplashKvPageTokens * Bytes::TokenData;
      const ulong scale = scale_page + ulong(head) * SplashKvPageTokens * Bytes::TokenScale;
      tensors.keys = reinterpret_cast<device Stored *>(region + data);
      tensors.values = reinterpret_cast<device Stored *>(region + values_offset + data);
      tensors.key_scales = reinterpret_cast<device Scale *>(region + key_scales_offset + scale);
      tensors.value_scales = reinterpret_cast<device Scale *>(region + value_scales_offset + scale);
    }
    return tensors;
  }
};
