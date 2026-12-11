// Read exact scalar bits for value-reuse proofs. Never execute or alter a graph.
#include "qualified_schema_ordered_002.h"
#include <nlohmann/json.hpp>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: tool immutable.ttnn");
    std::ifstream input(argv[1], std::ios::binary);
    if (!input) throw std::runtime_error("image missing");
    std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(input), {});
    flatbuffers::Verifier verifier(bytes.data(), bytes.size());
    namespace nn = tt::target::ttnn;
    if (!nn::VerifySizePrefixedTTNNBinaryBuffer(verifier)) throw std::runtime_error("schema verification failed");
    auto* binary = nn::GetSizePrefixedTTNNBinary(bytes.data());
    if (binary->schema_hash()->str() != "ece7e590edb1621a326ef55fee632b351b2f6fe2984843a5ef25d2af4734d93d")
      throw std::runtime_error("qualified schema mismatch");
    auto rows = nlohmann::json::array();
    for (uint32_t pi = 0; pi < binary->programs()->size(); ++pi) {
      auto* program = binary->programs()->Get(pi);
      for (uint32_t oi = 0; oi < program->operations()->size(); ++oi) {
        auto* op = program->operations()->Get(oi);
        nlohmann::json row{{"program", pi}, {"operation", oi}};
        if (auto* x = op->type_as_ScaledDotProductAttentionOp()) {
          row["kind"] = "ScaledDotProductAttentionOp";
          row["output"] = x->out()->global_id();
          row["scale_present"] = bool(x->scale());
          row["scale_float32_bits"] = x->scale() ? nlohmann::json(std::bit_cast<uint32_t>(*x->scale())) : nlohmann::json(nullptr);
          row["attention_mask_present"] = x->attention_mask() != nullptr;
          row["attention_sink_present"] = x->attention_sink() != nullptr;
        } else if (auto* x = op->type_as_LayerNormOp()) {
          row["kind"] = "LayerNormOp";
          row["output"] = x->out()->global_id();
          row["epsilon_float32_bits"] = std::bit_cast<uint32_t>(x->epsilon());
        } else if (auto* x = op->type_as_RMSNormOp()) {
          row["kind"] = "RMSNormOp";
          row["output"] = x->out()->global_id();
          row["epsilon_float32_bits"] = std::bit_cast<uint32_t>(x->epsilon());
        } else {
          continue;
        }
        rows.push_back(row);
      }
    }
    std::cout << nlohmann::json{{"scope", "EXACT_SCALAR_BITS_FROM_IMMUTABLE_ORIGINAL_TABLES;NO_EXECUTION"},
      {"rows", rows}}.dump() << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
