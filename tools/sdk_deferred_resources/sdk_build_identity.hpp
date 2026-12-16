// Record the real SDK-selected compiler/firmware environment, not a parallel selector.
#pragma once
#include "jit_build/build_env_manager.hpp"
#include "impl/context/metal_context.hpp"
#include <nlohmann/json.hpp>
#include <fstream>

inline void save_sdk_build_identity(tt::tt_metal::IDevice& device) {
    using namespace tt::tt_metal;
    const auto& actual=BuildEnvManager::get_instance(extract_context_id(&device))
        .get_device_build_env(device.build_id());
    std::ofstream("SDK_BUILD_IDENTITY.json") << nlohmann::json{
        {"compiler_command",actual.build_env.get_gpp()},
        {"build_key",actual.build_env.get_build_key()},
        {"firmware_precompiled",actual.firmware_precompiled},
        {"firmware_root",actual.build_env.get_firmware_binary_root()},
        {"runtime_root",actual.build_env.get_root_path()},
        {"observed_from_actual_sdk",true}}.dump(2) << '\n';
}
