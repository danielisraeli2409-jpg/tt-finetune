// HOST observation of ALREADY completed Native epochs. No TT API or device calls.
#pragma once
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace native_committed_progress {
struct LossWord {uint32_t word;uint64_t itemsize,data_type_enum;};
class Log {
 int fd_=-1;uint64_t initial_,steps_,total_,interval_,last_=0,emitted_=0;
 static void require(bool value,const char* text){if(!value)throw std::runtime_error(text);}
 void append(const std::string& line){
  size_t offset=0;
  while(offset<line.size()){
   const auto n=::write(fd_,line.data()+offset,line.size()-offset);
   if(n<0&&errno==EINTR)continue;
   require(n>0,"Native completed-progress write failed");offset+=size_t(n);
  }
 }
public:
 Log(const std::string& path,uint64_t initial,uint64_t steps,uint64_t total,uint64_t interval):
  initial_(initial),steps_(steps),total_(total),interval_(interval){
  if(path.empty())return;
  require(steps_>0&&interval_>0&&initial_<=UINT64_MAX-steps_&&initial_+steps_<=total_,"Native progress horizon differs");
  fd_=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);
  require(fd_>=0,"Native completed-progress output already exists or cannot open");
 }
 Log(const Log&)=delete;Log&operator=(const Log&)=delete;
 ~Log(){if(fd_>=0)::close(fd_);}
 bool enabled()const{return fd_>=0;}
 uint64_t emitted()const{return emitted_;}
 void completed(uint64_t local,const std::vector<LossWord>& losses,double milliseconds,
                uint64_t first,uint64_t stop,bool input_window,bool source_microbatch_mean=false){
  if(!enabled())return;
  require(local==last_+1&&local<=steps_&&first<stop&&local>first&&local<=stop&&stop<=steps_,"Native progress is not a consecutive completed prefix");
  require(!losses.empty()&&std::isfinite(milliseconds)&&milliseconds>0,"Native completed-progress observations invalid");
  for(const auto&value:losses)require((value.itemsize==2&&value.data_type_enum==2)||(value.itemsize==4&&value.data_type_enum==0),"Native completed-progress source scalar precision invalid");
  last_=local;const auto absolute=initial_+local;
  if(absolute%interval_&&local!=steps_)return;
  std::ostringstream line;line.precision(17);
  line<<"{\"schema\":\"tt-native-committed-progress-v1\",\"local_step\":"<<local
   <<",\"optimizer_step\":"<<absolute<<",\"total_optimizer_steps\":"<<total_
   <<",\"completed_window_first_local_step\":"<<first+1<<",\"completed_window_last_local_step\":"<<stop
   <<",\"completion_proof\":\"EXISTING_CQ_FINISH_AND_EXACT_DEVICE_EPOCH_COUNTER\""
   <<",\"observation_boundary\":\""<<(input_window?"COMPLETED_INPUT_WINDOW":"TERMINAL_CQ_COMPLETION")<<"\""
   <<",\"additional_device_reads_or_synchronizations\":0,\"checkpoint_published\":false"
   <<",\"invocation_checkpoint_acceptance\":false,\"source_microbatch_mean\":"<<(source_microbatch_mean?"true":"false")
   <<",\"device_step_marker_ms\":"<<milliseconds
   <<",\"loss_observations\":[";
  for(size_t i=0;i<losses.size();++i){const auto&value=losses[i];if(i)line<<',';
   line<<"{\"micro\":"<<i<<",\"word\":"<<value.word<<",\"itemsize\":"<<value.itemsize<<",\"data_type_enum\":"<<value.data_type_enum<<'}';}
  line<<"]}\n";append(line.str());++emitted_;
 }
 void durable(){if(enabled()){require(last_==steps_,"Native progress lacks actual terminal update prefix");require(::fsync(fd_)==0,"Native progress fsync failed");}}
};
}
