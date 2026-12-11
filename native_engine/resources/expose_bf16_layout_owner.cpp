// The raw workspace export used by expose_module_workspace_777, applied to
// the output of an existing BF16 layout operation.
#include "qualified_schema_ordered_002.h"
#include "modular_raw_vector_override_3102.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

namespace nn = tt::target::ttnn;
using Json = nlohmann::json;

static void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main(int argc, char** argv) {
    try {
        require(argc == 5, "usage: export-layout input output schema proof");
        require(!std::filesystem::exists(argv[2]), "immutable output exists");
        initialize_raw_schema(argv[3]);
        std::ifstream input(argv[1], std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {});
        flatbuffers::Verifier verifier(bytes.data(), bytes.size());
        require(nn::VerifySizePrefixedTTNNBinaryBuffer(verifier), "input verification");
        const auto* binary = nn::GetSizePrefixedTTNNBinary(bytes.data());

        std::ifstream proof_file(argv[4]);
        Json proof;
        proof_file >> proof;
        require(proof.at("contract") == "EXACT_BF16_LAYOUT_EXPORT_V1", "layout ownership proof");
        const auto* program = binary->programs()->Get(0);
        auto operations = program->operations();
        const uint32_t tile_index = proof.at("to_layout_operation");
        const uint32_t release_index = proof.at("release_operation");
        require(tile_index < release_index && release_index < operations->size(), "layout lifetime");
        const auto* layout = operations->Get(tile_index)->type_as_ToLayoutOp();
        const auto* release = operations->Get(release_index)->type_as_DeallocateOp();
        require(layout && release && !release->force(), "one ordinary layout release");
        const auto* tiled = layout->out();
        const auto* memory = tiled->desc()->layout()->memory_desc();
        require(tiled->global_id() == proof.at("tiled_id") &&
                tiled->global_id() == release->in()->global_id() &&
                memory->data_type() == tt::target::DataType::BFloat16 &&
                memory->tile_shape()->x() == 32 && memory->tile_shape()->y() == 32, "tiled output");
        for (const auto* existing : *program->outputs()) {
            require(existing->global_id() != tiled->global_id(), "output already public");
        }

        flatbuffers::FlatBufferBuilder builder;
        std::vector<flatbuffers::Offset<const flatbuffers::Table*>> outputs, kept;
        for (const auto* original : *program->outputs()) {
            outputs.emplace_back(raw_copy(builder, "tt.target.ttnn.TensorRef", original).o);
        }
        outputs.emplace_back(raw_copy(builder, "tt.target.ttnn.TensorRef", tiled).o);
        for (uint32_t i = 0; i < operations->size(); ++i) {
            if (i != release_index) {
                kept.emplace_back(raw_copy(builder, "tt.target.ttnn.Operation", operations->Get(i)).o);
            }
        }
        const auto* table = reinterpret_cast<const flatbuffers::Table*>(program);
        modular_raw::vector_overrides.emplace(
            std::make_pair(table, nn::Program::VT_OUTPUTS), builder.CreateVector(outputs).o);
        modular_raw::vector_overrides.emplace(
            std::make_pair(table, nn::Program::VT_OPERATIONS), builder.CreateVector(kept).o);
        auto result = raw_copy(builder, "tt.target.ttnn.TTNNBinary", binary);
        nn::FinishSizePrefixedTTNNBinaryBuffer(builder, result);
        flatbuffers::Verifier checked(builder.GetBufferPointer(), builder.GetSize());
        require(nn::VerifySizePrefixedTTNNBinaryBuffer(checked), "output verification");
        std::ofstream output(argv[2], std::ios::binary);
        output.write(reinterpret_cast<const char*>(builder.GetBufferPointer()), builder.GetSize());
        require(bool(output), "output write");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
