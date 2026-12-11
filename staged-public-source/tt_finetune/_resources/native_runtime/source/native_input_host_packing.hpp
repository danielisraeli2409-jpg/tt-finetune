// Reuse qualified SDK HOST encoding, never a new retiler/cast implementation.
#pragma once
#include "native_input_window.hpp"
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/host_buffer/functions.hpp>
#include <tt-metalium/experimental/tensor/tensor_apis.hpp>
#include <cstring>
namespace native_input_window {
// Called on an original createOwned/BorrowedHostTensor result. In particular,
// Int64->Int32 remains INSIDE original createOwnedHostTensor, not reinterpreted.
// The exact original prepared DEVICE TensorSpec supplies dtype, logical/padded
// geometry, tile and memory layout. nullptr forbids a device transfer/program.
template<class T>std::vector<uint8_t> sdk_host_pack_as(const ::ttnn::Tensor& original_host,
 const ::ttnn::TensorSpec& original_device_spec,const std::vector<uint8_t>& physical_template){
 auto logical=original_host.to_vector<T>();
 auto encoded=::ttnn::Tensor::from_vector<T>(std::move(logical),original_device_spec,nullptr);
 const auto&host=encoded.host_tensor(); // throws for device storage, never cpu()/readback
 auto storage=::tt::tt_metal::host_buffer::get_host_buffer(host);
 const auto words=storage.view_bytes();
 require(!words.empty()&&words.size()<=physical_template.size(),"original HOST SDK packing exceeds physical owner");
 auto output=physical_template;std::memcpy(output.data(),words.data(),words.size());return output;
}
inline std::vector<uint8_t> sdk_host_pack(const ::ttnn::Tensor& original_host,
 const ::ttnn::TensorSpec& original_device_spec,const std::vector<uint8_t>& physical_template){
 (void)original_host.host_tensor(); // enforce HOST input before to_vector
 switch(original_host.dtype()){
  case ::tt::tt_metal::DataType::BFLOAT16:return sdk_host_pack_as<bfloat16>(original_host,original_device_spec,physical_template);
  case ::tt::tt_metal::DataType::FLOAT32:return sdk_host_pack_as<float>(original_host,original_device_spec,physical_template);
  case ::tt::tt_metal::DataType::INT32:return sdk_host_pack_as<int32_t>(original_host,original_device_spec,physical_template);
  case ::tt::tt_metal::DataType::UINT32:return sdk_host_pack_as<uint32_t>(original_host,original_device_spec,physical_template);
  case ::tt::tt_metal::DataType::UINT16:return sdk_host_pack_as<uint16_t>(original_host,original_device_spec,physical_template);
  case ::tt::tt_metal::DataType::UINT8:return sdk_host_pack_as<uint8_t>(original_host,original_device_spec,physical_template);
  default:throw std::runtime_error("original public HOST dtype lacks its SDK packing specialization");
 }
}
}
