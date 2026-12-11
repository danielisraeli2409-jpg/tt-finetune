#pragma once
#include <cstdint>
// Borrowed provider pointers must remain valid until their owned C++ copy is
// complete (the next provider call is an acknowledgement for this prototype).
// All data is HOST data; no device addresses, hidden buffers or private objects.
struct ModularHostPort001 {
 char role[64];const void *data;
 uint64_t bytes,itemsize,data_type_enum,rank;
 uint32_t shape[8];int64_t stride[8];
};
struct ModularHostFrame001 {
 uint64_t abi_version,port_count;ModularHostPort001 ports[8];
};
using ModularHostProvider001=int(*)(uint64_t step,void *context,ModularHostFrame001 *frame);
