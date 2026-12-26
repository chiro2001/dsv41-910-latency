// Out-of-tree PTO-ISA extension for the A2/A3 Cube. The int8 tiles
// contain pairs of signed int4 values, with K measured in bytes.
// Use an explicit opcode so that ordinary int8 matmul is unaffected.
#pragma once
#include "pto/pto-inst.hpp"
#if defined(__DAV_CUBE__)
namespace pto {
namespace s4_detail {
template<bool First, class C, class A, class B>
__tf__ AICORE void dot(typename C::TileDType __out__ dst, typename A::TileDType __in__ left,
                       typename B::TileDType __in__ right) {
    auto c = (__cc__ int32_t*)__cce_get_tile_ptr(dst);
    auto a = (__ca__ void*)__cce_get_tile_ptr(left);
    auto b = (__cb__ void*)__cce_get_tile_ptr(right);
    mad_s4(c,a,b,A::ValidRow,2*A::Cols,B::Cols,0,false,false,First);
}

template<bool First, class C, class A, class B>
PTO_INTERNAL void run(C& c, A& a, B& b) {
    static_assert(A::Loc == TileType::Left && B::Loc == TileType::Right && C::Loc == TileType::Acc);
    static_assert(std::is_same_v<typename A::DType, int8_t> && std::is_same_v<typename B::DType, int8_t>);
    static_assert(std::is_same_v<typename C::DType, int32_t>);
    static_assert(A::Rows==16 && C::Rows==16 && A::ValidRow>=2 && A::ValidRow<=16);
    static_assert(A::ValidRow==C::ValidRow && A::ValidCol==A::Cols && A::Cols==B::Rows);
    static_assert(B::Rows==B::ValidRow && B::ValidCol==B::Cols && B::Cols==C::Cols && C::ValidCol==C::Cols);
    static_assert(A::Cols%32==0 && B::Cols%16==0 && A::Cols*2<=4095 && B::Cols<=4095);
    static_assert(A::Numel<=65536 && B::Numel<=65536 && C::Numel*4<=131072);
    static_assert(A::BFractal==BLayout::RowMajor && A::SFractal==SLayout::RowMajor);
    static_assert(B::BFractal==BLayout::RowMajor && B::SFractal==SLayout::ColMajor);
    static_assert(C::BFractal==BLayout::ColMajor && C::SFractal==SLayout::RowMajor);
    dot<First,C,A,B>(c.data(),a.data(),b.data());
}
}
template<class C, class A, class B>
PTO_INTERNAL void TMATMUL_S4(C& c, A& a, B& b) {
    s4_detail::run<true>(c,a,b);
}
template<class C, class A, class B>
PTO_INTERNAL void TMATMUL_ACC_S4(C& c, A& a, B& b) {
    s4_detail::run<false>(c,a,b);
}
} // namespace pto
#endif
