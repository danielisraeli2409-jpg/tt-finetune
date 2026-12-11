#pragma once
#include <cstddef>
#include <cstdint>
namespace tt::tt_metal {class Tensor;}
extern "C" void tt_finetune_embedding_bw_repair_observe(
 uint32_t logical,uint32_t padded,uint32_t tiles,const tt::tt_metal::Tensor*output);
extern "C" const char* tt_finetune_embedding_bw_repair_contract();
extern "C" uint64_t tt_finetune_embedding_bw_repair_snapshot(uint64_t*out,uint64_t capacity);
extern "C" int tt_finetune_embedding_bw_repair_binding();
extern "C" int tt_finetune_embedding_bw_repair_capture_next();
extern "C" int64_t tt_finetune_embedding_bw_repair_read_completed(uint8_t*out,uint64_t capacity);

extern "C" uint64_t tt_finetune_embedding_bw_repair_capture_proof(uint64_t*out,uint64_t capacity);
