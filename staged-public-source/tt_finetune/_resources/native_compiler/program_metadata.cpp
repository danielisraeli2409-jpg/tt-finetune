// Metadata slices only: never expand Binary.mlir/golden constants into JSON.
// The complete original Binary remains immutable and separately hash-bound.
#include "tt/runtime/runtime.h"
#include <iomanip>
#include <sstream>
#include <string>

namespace {std::string report;}
extern "C" int tt_modular_program_metadata(const char *path) {
 try {
  auto binary=tt::runtime::Binary::loadFromPath(path);
  if(!binary.checkSchemaHash())throw std::runtime_error("schema mismatch");
  std::ostringstream out;
  out<<"{\"schema_hash\":"<<std::quoted(binary.getSchemaHash())<<",\"programs\":[";
  for(uint32_t p=0;p<binary.getNumPrograms();++p){
   if(p)out<<",";
   out<<"{\"name\":"<<std::quoted(binary.getProgramName(p))
      <<",\"private\":"<<(binary.isProgramPrivate(p)?"true":"false")
      <<",\"inputs\":"<<binary.getProgramInputsAsJson(p)
      <<",\"outputs\":"<<binary.getProgramOutputsAsJson(p)
      <<",\"operations\":"<<binary.getProgramOpsAsJson(p)<<"}";
  }
  out<<"],\"mlir_and_golden_data_not_expanded\":true}";
  report=out.str();return 0;
 }catch(const std::exception &e){std::ostringstream out;out<<"{\"error\":"<<std::quoted(e.what())<<"}";report=out.str();return 1;}
}
extern "C" const char *tt_modular_program_metadata_report(){return report.c_str();}
