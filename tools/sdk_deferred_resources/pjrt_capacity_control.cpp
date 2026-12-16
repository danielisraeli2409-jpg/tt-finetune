// Device-inaccessible integration control for the actual worker observer.
#include "pjrt_worker_control.cpp"
#include <tt-metalium/mesh_buffer.hpp>
#include <iostream>
int main() {
    static_assert(!physical);
    auto point=[](const char* name){if(auto* e=resource_stage(name)) throw std::runtime_error(e);};
    point("start");
    auto mesh=ct::Mesh::create_unit_mesh(0);
    ct::require(sdk::experimental::get_mock_allocator(*mesh),"Expected mock for capacity control");
    auto domain=ct::domains(*mesh).at("dram");
    auto capacity=domain.at("capacity").get<uint64_t>();
    auto banks=domain.at("banks").get<uint64_t>();
    constexpr uint64_t page=2048;
    auto bytes=(capacity/16/page+1)*page*banks;
    {
        std::vector<std::shared_ptr<sdk::distributed::MeshBuffer>> live;
        for (size_t i=0;i<17;++i) {
            auto buffer=sdk::distributed::MeshBuffer::create(
                sdk::distributed::ReplicatedBufferConfig{.size=bytes},
                sdk::distributed::DeviceLocalBufferConfig{.page_size=page,.buffer_type=sdk::BufferType::DRAM},
                mesh.get());
            // A second-generation explicit-address wrapper has no owned
            // backing buffer. Its provenance must be the first wrapper.
            auto config = sdk::distributed::DeviceLocalBufferConfig{
                .page_size=page,.buffer_type=sdk::BufferType::DRAM};
            auto first = sdk::distributed::MeshBuffer::create_view(*buffer, config);
            auto second = sdk::distributed::MeshBuffer::create_view(*first, config);
            live.push_back(std::move(buffer));
        }
        ct::require(sdk::WorkerResourceScope::discovering_dram(mesh->allocator_impl().get()),
                    "Discovery must never consume physical storage");
        point("beyond-domain");
    }
    point("drained");
    point("finish");
    ct::require(!sdk::WorkerResourceScope::discovering_dram(mesh->allocator_impl().get()),
                "Mock discovery leaked beyond worker scope");
    mesh->close();
    std::cout<<"No device execution. Requested "<<bytes*17<<" vs "<<capacity*banks<<" available.\n";
}
