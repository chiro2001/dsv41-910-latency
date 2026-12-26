// Bind the two 32 KiB L0 operand slots and two 64 KiB accumulator slots
// allocated by Data::init to PTO tiles. Main W1 always processes one
// sorted slot, i.e. one high and one low INT4 row, without run grouping.
#pragma once
#if defined(__DAV_CUBE__)
#include "s4.hpp"
#endif
namespace s4tiles {
template<unsigned K,unsigned W>
__aicore__ inline void issue(uint64_t a,uint64_t b,uint64_t c,bool first) {
#if defined(__DAV_CUBE__)
    using namespace pto;
    static_assert((W*K/2)<=32768 && 16*W*4<=65536 && K%64==0);
    Tile<TileType::Left,int8_t,16,K/2,BLayout::RowMajor,2,K/2,SLayout::RowMajor,512> left;
    Tile<TileType::Right,int8_t,K/2,W,BLayout::RowMajor,K/2,W,SLayout::ColMajor,512> right;
    Tile<TileType::Acc,int32_t,16,W,BLayout::ColMajor,2,W,SLayout::RowMajor,1024> dst;
    TASSIGN(left,a);
    TASSIGN(right,b);
    TASSIGN(dst,c);
    if(first) TMATMUL_S4(dst,left,right);
    else TMATMUL_ACC_S4(dst,left,right);
#endif
}
}
