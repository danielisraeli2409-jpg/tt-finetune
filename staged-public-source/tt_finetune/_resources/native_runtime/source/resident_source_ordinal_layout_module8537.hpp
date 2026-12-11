// Experimental module adapter for the already-qualified original MT kernel.
// No RNG arithmetic, numerical kernels, reference bytes or model dispatch here.
#pragma once
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/buffer.hpp>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace resident_original_ordinal {
using namespace tt::tt_metal;
using namespace tt::tt_metal::distributed;

inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Port {
    // The opaque original Tensor owner is held through terminal completion.
    // A Buffer view or an estimated extent is not an ownership substitute.
    std::shared_ptr<const void> owner;
    Buffer* buffer;
    uint64_t config_seed;
    uint32_t ordinal, rows, columns, keep_threshold, gain_bits;
    bool row_major=false;
};

class Module {
    MeshDevice* mesh;
    std::vector<Port> ports;
    std::vector<std::unique_ptr<MeshWorkload>> workloads;
    std::vector<KernelHandle> kernels;
    std::vector<std::vector<CoreCoord>> placements;
    bool bound = false;
public:
    // Kernel text must be the pinned, component-qualified source8151 body.
    // The caller validates its identity before constructing this module.
    Module(MeshDevice* selected_mesh, const std::string& qualified_kernel,
           std::vector<Port> bindings) : mesh(selected_mesh), ports(std::move(bindings)) {
        require(mesh && !qualified_kernel.empty() && !ports.empty(), "ordinal module inputs absent");
        const auto grid = mesh->compute_with_storage_grid_size();
        const size_t capacity = uint64_t(grid.x) * grid.y;
        require(capacity > 0, "ordinal module requires actual compute cores");
        std::set<uint32_t> ordinals, addresses;
        for (const auto& port : ports) {
            require(port.owner && port.buffer, "ordinal original output owner missing");
            const uint64_t elements = uint64_t(port.rows) * port.columns;
            require(port.rows && port.columns && (port.row_major || port.rows % 32 == 0) && port.columns % 32 == 0 && port.columns <= UINT32_MAX/4
                    && elements / 1024 <= UINT32_MAX, "ordinal source tile geometry overflow");
            require(port.buffer->buffer_type() == BufferType::DRAM
                    && port.buffer->buffer_layout() == TensorMemoryLayout::INTERLEAVED
                    && port.buffer->page_size() == (port.row_major ? port.columns*4u : 4096u) && port.buffer->size() == elements * 4
                    && port.buffer->root_buffer_region().offset == 0,
                    "ordinal output must be an entire private FP32 tiled DRAM owner");
            require(port.buffer->address() <= UINT32_MAX && ordinals.insert(port.ordinal).second
                    && addresses.insert(port.buffer->address()).second,
                    "ordinal source sites or physical owners overlap");
            require(port.keep_threshold <= (1u << 24), "invalid original ordinal threshold");
        }
        for (size_t i = 0; i < ports.size(); ++i) for (size_t j = 0; j < i; ++j) {
            const auto* a = ports[i].buffer; const auto* b = ports[j].buffer;
            require(uint64_t(a->address()) >= uint64_t(b->address()) + b->aligned_size_per_bank()
                    || uint64_t(b->address()) >= uint64_t(a->address()) + a->aligned_size_per_bank(),
                    "ordinal output bank spans overlap");
        }
        for (size_t first = 0; first < ports.size(); first += capacity) {
            const size_t count = std::min(capacity, ports.size() - first);
            std::set<CoreRange> ranges;
            std::vector<CoreCoord> cores;
            for (size_t i = 0; i < count; ++i) {
                CoreCoord core{uint32_t(i % grid.x), uint32_t(i / grid.x)};
                ranges.emplace(core, core); cores.push_back(core);
            }
            const CoreRangeSet selected(ranges);
            auto program = CreateProgram();
            CreateCircularBuffer(program, selected, CircularBufferConfig(4096, {{0, tt::DataFormat::Float32}}).set_page_size(0, 4096));
            CreateCircularBuffer(program, selected, CircularBufferConfig(4096, {{1, tt::DataFormat::UInt32}}).set_page_size(1, 4096));
            kernels.push_back(CreateKernelFromString(program, qualified_kernel, selected,
                DataMovementConfig{.processor=DataMovementProcessor::RISCV_0, .noc=NOC::NOC_0}));
            auto workload = std::make_unique<MeshWorkload>();
            workload->add_program(MeshCoordinateRange(MeshCoordinate(0, 0), MeshCoordinate(0, 0)), std::move(program));
            placements.push_back(std::move(cores)); workloads.push_back(std::move(workload));
        }
    }

    // Prelaunch only. The epoch owner must outlive this module and every queued
    // use. No HOST binding, allocation, readback or decision inside a step.
    void bind_epoch(const Buffer& counter) {
        require(counter.buffer_type() == BufferType::DRAM && counter.page_size() == 4096
                && counter.buffer_layout() == TensorMemoryLayout::INTERLEAVED
                && counter.size() >= 4096 && counter.address() <= UINT32_MAX,
                "ordinal source epoch owner ABI");
        for (const auto& p : ports)
            require(uint64_t(counter.address()) >= uint64_t(p.buffer->address()) + p.buffer->aligned_size_per_bank()
                    || uint64_t(p.buffer->address()) >= uint64_t(counter.address()) + counter.aligned_size_per_bank(),
                    "ordinal output overwrites source epoch owner");
        size_t index = 0;
        for (size_t group = 0; group < workloads.size(); ++group) {
            auto& program = workloads[group]->get_programs().begin()->second;
            for (const auto& core : placements[group]) {
                const auto& p = ports.at(index++);
                SetRuntimeArgs(program, kernels[group], core,
                    {uint32_t(p.buffer->address()), uint32_t(counter.address()),
                     uint32_t(p.config_seed), uint32_t(p.config_seed >> 32),
                     p.ordinal, p.rows, p.columns, p.keep_threshold, p.gain_bits, uint32_t(p.row_major)});
            }
        }
        require(index == ports.size(), "ordinal module source coverage");
        bound = true;
    }

    void enqueue() {
        require(bound, "ordinal epoch owner not bound during preparation");
        for (const auto& workload : workloads)
            EnqueueMeshWorkload(mesh->mesh_command_queue(uint8_t(0)), *workload, false);
    }
    size_t source_sites() const { return ports.size(); }
    static constexpr uint32_t CB_bytes_per_participating_core = 8192;
};
} // namespace resident_original_ordinal
