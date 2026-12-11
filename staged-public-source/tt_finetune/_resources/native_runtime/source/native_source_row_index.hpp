#pragma once
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

// Exact original HOST int64 B/S row-arange initializer. Preparation only;
// original creators/conversions and device-owned reset/retirement remain.
namespace native_source_row_index {
inline constexpr const char* contract="SOURCE_HOST_INT64_ROW_ARANGE_PORTS_V1";
struct Recipe {
 uint64_t rows,columns,bytes;
 Recipe(uint64_t r,uint64_t c,uint64_t size):rows(r),columns(c),bytes(size){
  if(!rows||!columns||columns>uint64_t(INT64_MAX)||rows>UINT64_MAX/columns||
     rows*columns>UINT64_MAX/sizeof(int64_t)||bytes!=rows*columns*sizeof(int64_t))
   throw std::runtime_error("invalid source int64 row-index extent");
 }
 void fill(void* destination,uint64_t size)const{
  if(!destination||size!=bytes)throw std::runtime_error("source int64 row-index destination extent");
  auto* output=static_cast<unsigned char*>(destination);
  for(uint64_t row=0;row<rows;++row)for(uint64_t column=0;column<columns;++column){
   const int64_t word=int64_t(column);
   std::memcpy(output+(row*columns+column)*sizeof(int64_t),&word,sizeof(word));
  }
 }
};
}
