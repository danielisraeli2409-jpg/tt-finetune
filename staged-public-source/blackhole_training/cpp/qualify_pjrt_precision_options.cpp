// Exercise the actual MLIR option parser/resolver without device execution.
#include "ttmlir/Dialect/TTNN/Pipelines/TTNNPipelines.h"

#include <cassert>
#include <iostream>

int main() {
  using namespace mlir::tt::ttnn;
  int cases = 0;
  for (int level = 0; level <= 2; ++level) {
    for (int mode = 0; mode < 4; ++mode) {
      TTIRToTTNNCommonPipelineOptions options;
      options.optimizationLevel = level;
      if (mode != 0) {
        // Public hifi4, explicit false, and ttnn_default contracts.
        const char *fidelity = mode == 3 ? "undefined" : "hifi4";
        bool bad = options.computeCfgMathFidelity.addOccurrence(
            0, "compute-cfg-math-fidelity", fidelity);
        assert(!bad);
        bad = options.computeCfgFp32DestAccEn.addOccurrence(
            0, "compute-cfg-fp32-dest-acc-en", mode == 2 ? "false" : "true");
        assert(!bad);
      }
      options.resolveOptimizationLevelOptions();
      auto fidelity = options.computeCfgMathFidelity.getValue();
      auto fp32 = options.computeCfgFp32DestAccEn.getValue();
      if (mode == 0) {
        assert(fidelity == (level == 0 ? OptionalMathFidelity::HiFi4
                                     : OptionalMathFidelity::Undefined));
        assert(level == 0 ? fp32 == std::optional<bool>(true) : !fp32.has_value());
      } else {
        assert(fidelity == (mode == 3 ? OptionalMathFidelity::Undefined
                                    : OptionalMathFidelity::HiFi4));
        assert(fp32.has_value() && fp32.value() == (mode != 2));
        assert(options.computeCfgMathFidelity.getNumOccurrences() == 1);
        assert(options.computeCfgFp32DestAccEn.getNumOccurrences() == 1);
      }
      ++cases;
    }
  }
  std::cout << "precision option contract: " << cases << " cases passed\n";
}
