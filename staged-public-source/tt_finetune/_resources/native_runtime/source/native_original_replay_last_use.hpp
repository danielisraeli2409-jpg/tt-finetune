// Literal SOURCE creator last-use, not value/shape/pointer alias inference.
// Called only for the separately validated same-input ordinal replay roster.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace native_original_replay_last_use {
struct Site {
    uint64_t source_call;
    size_t output_slot;
    friend bool operator==(const Site&, const Site&) = default;
};

inline bool retire_after(const std::array<Site, 2>& proved, Site current) {
    if (proved[0].source_call >= proved[1].source_call
            || proved[0].output_slot == proved[1].output_slot)
        throw std::runtime_error("Original replay backing has no exact ordered separate creator roster");
    if (current == proved[0]) return false;
    if (current == proved[1]) return true;
    throw std::runtime_error("Original replay backing consumer is not an exact proved creator");
}
} // namespace native_original_replay_last_use
