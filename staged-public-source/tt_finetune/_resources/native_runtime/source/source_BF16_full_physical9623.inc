// Source SDK Full fills its complete physical tile, including padding.
// Initialization only: every caller must run before capture/launch. The
// synchronous completion keeps the temporary HOST backing valid until consumed.
namespace source_bf16_full_physical {
inline uint64_t fill(tt::runtime::Tensor tensor,tt::tt_metal::distributed::MeshDevice*mesh,uint32_t bits){
 using namespace compact;
 need(bits<=65535&&(bits&0x7f80u)!=0x7f80u,"finite raw BF16 Full bits");
 need(tt::runtime::getTensorDataType(tensor)==tt::target::DataType::BFloat16,"Full physical fill dtype");
 auto*buffer=step_tensor_buffer(step_ttnn_tensor(tensor));
 need(buffer&&buffer->buffer_type()==tt::tt_metal::BufferType::DRAM&&buffer->buffer_layout()==tt::tt_metal::TensorMemoryLayout::INTERLEAVED&&buffer->root_buffer_region().offset==0&&buffer->page_size()==2048&&buffer->size()>0&&buffer->size()%2048==0&&buffer->size()<=(16ULL<<20),"bounded source Full physical owner/layout");
 // Drain the queued toLayout upload before immediate physical DRAM writes.
 tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
 std::vector<uint16_t>words(buffer->size()/2,uint16_t(bits));
 tt::tt_metal::detail::WriteToBuffer(*buffer,ttsl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()),buffer->size()));
 tt::tt_metal::distributed::Finish(mesh->mesh_command_queue(uint8_t(0)));
 return buffer->size();
}
}
