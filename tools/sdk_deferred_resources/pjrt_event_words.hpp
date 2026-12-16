#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <fmt/format.h>

// The PJRT journal is on the submit thread. These records have only unsigned
// integers, flags and an optional owner. Emit the canonical sorted JSON
// directly, including the existing escaped view inside the stage name.
// Arbitrary names and CB ranges still use the general JSON encoder.
namespace tt_finetune::preflight::words {
inline std::string allocate(uint64_t seq, uint64_t address, uint64_t alignment, bool bottom_up,
                            uint64_t bytes, uintptr_t device, uint64_t id, unsigned layout,
                            uint64_t page, uint64_t per_bank, unsigned pool) {
    return fmt::format(
        R"({{"address":{},"alignment":{},"bottom_up":{},"bytes":{},"device":{},)"
        R"("id":{},"layout":{},"op":"allocate","page":{},"per_bank":{},"pool":{},"seq":{}}})",
        address,alignment,bottom_up,bytes,device,id,layout,page,per_bank,pool,seq);
}
inline std::string retire(uint64_t seq, uint64_t address, uint64_t id) {
    return fmt::format(R"({{"address":{},"id":{},"op":"retire","seq":{}}})",address,id,seq);
}
inline std::string alias(uint64_t seq, uint64_t address, uint64_t alignment, bool borrowed,
                         uint64_t bytes, uint64_t id, unsigned layout, uint64_t offset,
                         std::optional<uint64_t> owner, uint64_t page, uint64_t per_bank, unsigned pool) {
    const fmt::format_int value(owner.value_or(0));
    const std::string_view parent = owner ? std::string_view(value.data(), value.size()) : "null";
    return fmt::format(
        R"({{"name":"view:{{\"address\":{},\"alignment\":{},\"borrowed\":{},\"bytes\":{},)"
        R"(\"id\":{},\"layout\":{},\"offset\":{},\"op\":\"alias\",\"owner\":{},)"
        R"(\"page\":{},\"per_bank\":{},\"pool\":{}}}","op":"stage","seq":{}}})",
        address,alignment,borrowed,bytes,id,layout,offset,parent,page,per_bank,pool,seq);
}
inline std::string end_alias(uint64_t seq, uint64_t id) {
    return fmt::format(R"({{"name":"view:{{\"id\":{},\"op\":\"end_alias\"}}","op":"stage","seq":{}}})",id,seq);
}
} // namespace tt_finetune::preflight::words
