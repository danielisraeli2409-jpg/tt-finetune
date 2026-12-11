#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
// Component observation only. Tensor does not imply lifetime of its raw
// MeshDevice pointer; retain the verified real owner separately until read.
template<class Tensor,class Mesh>struct CompletedSourceCapture {
 bool armed=false;
 // Reverse member destruction releases Tensor before its device owner.
 std::shared_ptr<Mesh>mesh;
 std::optional<Tensor>tensor;
 uint64_t skipped_mock=0,real_captures=0;
 bool arm(){if(armed||tensor||mesh)return false;armed=true;return true;}
 void observe_mock(){if(armed)++skipped_mock;}
 void retain(const Tensor&value,std::shared_ptr<Mesh>owner){
  if(!armed||tensor||mesh||!owner)throw std::logic_error("capture is not an empty armed physical observation");
  tensor=value;mesh=std::move(owner);armed=false;++real_captures;
 }
 void release_after_completed_read(){
  if(armed||!tensor||!mesh)throw std::logic_error("capture has no completed physical read owner");
  tensor.reset();mesh.reset();
 }
};
