// Public caller syntax only: no observer construction, linking, or SDK execution.
// Compile with the real SDK include/definition closure and -fno-rtti -fsyntax-only.
#include <tt-metalium/graph_tracking.hpp>
#include <tt-metalium/mesh_workload.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <type_traits>
#include <utility>

#if defined(__GXX_RTTI) || defined(_CPPRTTI)
#error "This fixture must be compiled with RTTI disabled in the caller"
#endif

using namespace tt::tt_metal;

static_assert(std::is_same_v<
    decltype(std::declval<const GraphTracker&>().resource_construction_processor()),
    IResourceConstructionProcessor*>);
static_assert(std::is_same_v<
    decltype(std::declval<distributed::MeshWorkload&>().describe_binary_storage(
        std::declval<IDevice*>(), std::declval<const PendingCompiledProgram&>())),
    std::shared_ptr<distributed::MeshBuffer>>);

void verify_public_caller_declarations(
    const GraphTracker& tracker, distributed::MeshWorkload& workload,
    IDevice* device, const PendingCompiledProgram& compiled) {
    (void)tracker.resource_construction_processor();
    (void)workload.describe_binary_storage(device, compiled);
}
