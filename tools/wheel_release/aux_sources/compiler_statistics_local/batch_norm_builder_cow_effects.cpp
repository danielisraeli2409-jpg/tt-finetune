// Isolated HOST preparation candidate for tt-mlir 9f06802f.
// Built only against its exact generated TTNN headers and LLVM4efe headers.
// This does not change any arithmetic or installed compiler/runtime binary.
#include "ttmlir/Dialect/TTNN/IR/TTNNOps.h"
#include "mlir/IR/Builders.h"
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr const char *privateStatisticsAttr = "tt_finetune.private_mutable_statistics";
std::atomic<unsigned long> privateEffectQueries{0};
}

extern "C" int tt_finetune_bn_statistics_cow_capability_version() { return 2; }
extern "C" unsigned long tt_finetune_bn_statistics_cow_private_effect_queries() {
  return privateEffectQueries.load(std::memory_order_relaxed);
}

namespace mlir::tt::ttnn {
void BatchNormTrainingOp::build(OpBuilder &builder, OperationState &state,
                               Type result, Value input, Value runningMean,
                               Value runningVar, llvm::APFloat epsilon,
                               llvm::APFloat momentum, Value weight,
                               Value bias) {
  using Original = void (*)(OpBuilder &, OperationState &, Type, Value, Value,
                            Value, llvm::APFloat, llvm::APFloat, Value, Value);
  static auto original = [] {
    constexpr const char *symbol =
        "_ZN4mlir2tt4ttnn19BatchNormTrainingOp5buildERNS_9OpBuilderERNS_14OperationStateENS_4TypeENS_5ValueES8_S8_N4llvm7APFloatESA_S8_S8_";
    auto pointer = reinterpret_cast<Original>(dlsym(RTLD_NEXT, symbol));
    if (!pointer) {
      std::fprintf(stderr, "BN_STATISTICS_COW: original builder unavailable: %s\n",
                   dlerror());
      std::abort();
    }
    Dl_info origin{};
    if (!dladdr(reinterpret_cast<void *>(pointer), &origin) || !origin.dli_fname) {
      std::fprintf(stderr, "BN_STATISTICS_COW: cannot identify original compiler\n");
      std::abort();
    }
    std::fprintf(stderr, "BN_STATISTICS_COW: original=%s\n", origin.dli_fname);
    return pointer;
  }();
  const char *enabled = std::getenv("TT_FINETUNE_EXPERIMENTAL_BN_STATISTICS_COW");
  if (enabled && std::strcmp(enabled, "1") == 0) {
    // Preserve dtype, encoded layout and all contents. Assign has a distinct
    // result owner; BN's genuine updated-stat SSA uses this result while the
    // original immutable constants retain their original meaning.
    if (runningMean) {
      auto copy = builder.create<AssignOp>(
          state.location, runningMean.getType(), runningMean);
      copy->setAttr(privateStatisticsAttr, builder.getUnitAttr());
      runningMean = copy.getResult();
    }
    if (runningVar) {
      auto copy = builder.create<AssignOp>(
          state.location, runningVar.getType(), runningVar);
      copy->setAttr(privateStatisticsAttr, builder.getUnitAttr());
      runningVar = copy.getResult();
    }
    static std::atomic<unsigned long> calls{0};
    std::fprintf(stderr, "BN_STATISTICS_COW: private-builder-call=%lu\n",
                 calls.fetch_add(1, std::memory_order_relaxed) + 1);
  }
  original(builder, state, result, input, runningMean, runningVar,
           epsilon, momentum, weight, bias);
}
// Exact original9f generated method has an empty body. Preserve that body for
// every existing unmarked Assign. Only the new semantically private allocation
// gets Read(input)+Allocate(result), matching actual SDK create_device_tensor.
// This is allocation ownership, not a mathematical operation or unique ID.
void AssignOp::getEffects(
    llvm::SmallVectorImpl<mlir::SideEffects::EffectInstance<
        mlir::MemoryEffects::Effect>> &effects) {
  if (!getOperation()->hasAttr(privateStatisticsAttr)) return;
  effects.emplace_back(mlir::MemoryEffects::Read::get(),
                       &getOperation()->getOpOperand(0), 0, false,
                       mlir::SideEffects::DefaultResource::get());
  effects.emplace_back(mlir::MemoryEffects::Allocate::get(),
                       getOperation()->getResult(0), 0, false,
                       mlir::SideEffects::DefaultResource::get());
  const auto query = privateEffectQueries.fetch_add(1, std::memory_order_relaxed);
  if (query == 0)
    std::fprintf(stderr, "BN_STATISTICS_COW: private_effect_interface_observed=1\n");
}
} // namespace mlir::tt::ttnn

