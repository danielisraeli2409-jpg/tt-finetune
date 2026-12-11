// Candidate public-runtime C ABI. Does not replace existing ModularHostFrame238.
#ifndef TT_FINETUNE_NATIVE_INPUT_WINDOW_ABI_V1
#define TT_FINETUNE_NATIVE_INPUT_WINDOW_ABI_V1
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define TT_FINETUNE_INPUT_WINDOW_ABI_VERSION 1u
// Payload is a complete ORIGINAL physical input source buffer, including bank
// padding. The immutable compiler packing contract is attached to owner_id.
// HOST tokenization/masking/packing is preparation, never training arithmetic.
typedef struct {
 uint32_t owner_id;uint32_t reserved_zero;
 const uint8_t* bytes;uint64_t byte_count;
} TTNativeInputPhysicalPortV1;
typedef struct {
 uint32_t abi_version;uint32_t struct_bytes;
 uint32_t invocation_epoch;uint32_t actual_input_id_ports;
 uint64_t absolute_optimizer_step;uint64_t absolute_micro_begin;
 const uint32_t* token_ids;uint64_t token_count;
 const TTNativeInputPhysicalPortV1* ports;uint32_t port_count;uint32_t reserved_zero;
} TTNativeInputWindowFrameV1;
// Provider retains borrowed frame/port memory until its NEXT callback. Runtime must
// copy every frame before asking for the next. On failure, publish no readiness.
typedef int (*TTNativeInputWindowProviderV1)(uint32_t invocation_epoch,void* context,TTNativeInputWindowFrameV1* output);
// The receipt is delivered ONLY after real CQ completion + exact epoch check.
// Ack is a data-prefix commit, not a full optimizer-state HOST checkpoint.
typedef int (*TTNativeInputWindowCompletedV1)(uint32_t completed_invocation_updates,
 uint64_t absolute_optimizer_step,uint64_t absolute_micro_step,void* context);
#ifdef __cplusplus
}
#endif
#endif
