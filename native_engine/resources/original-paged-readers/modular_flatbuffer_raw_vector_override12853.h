// Experimental schema-driven clone: raw scalar bits + exact field presence.
// Algorithm follows Flatbuffers24.3.25 reflection CopyTable, with corrected
// fixed-struct vector alignment and fail-closed unsupported union vectors.
// No runtime headers, device APIs or numerical conversion are involved.
#include <flatbuffers/reflection.h>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <map>
#include <string>
#include <functional>
#include <utility>

namespace modular_raw {
using namespace flatbuffers;
inline std::vector<uint8_t> schema_bytes;
inline const reflection::Schema *schema = nullptr;
inline std::map<const String *, std::string> string_overrides;
inline std::map<std::pair<const Table*,voffset_t>,std::function<uoffset_t(FlatBufferBuilder&)>> vector_field_overrides;
inline void require(bool b, const char *s) { if (!b) throw std::runtime_error(s); }
inline void copy_inline(FlatBufferBuilder &b, const reflection::Field &f,
                        const Table &t, size_t align, size_t bytes) {
  b.Align(align);b.PushBytes(t.GetStruct<const uint8_t *>(f.offset()),bytes);
  b.TrackField(f.offset(),b.GetSize());
}
inline Offset<const Table *> copy_table(FlatBufferBuilder &b,
    const reflection::Object &object, const Table &table) {
  require(!object.is_struct(),"raw clone expects a table root");
  std::vector<uoffset_t> offsets;
  for (auto *f : *object.fields()) {
    if (!table.CheckField(f->offset())) continue;
    uoffset_t offset=0;
    const auto type=f->type()->base_type();
    auto override12853=vector_field_overrides.find({&table,f->offset()});
    if(override12853!=vector_field_overrides.end()){
      require(type==reflection::Vector,"only explicit vector overrides permitted");
      offsets.push_back(override12853->second(b));continue;
    }
    if (type==reflection::String) {
      const auto *text=GetFieldS(table,*f);
      auto it=string_overrides.find(text);
      offset=(it==string_overrides.end()?b.CreateString(text):b.CreateString(it->second)).o;
    } else if (type==reflection::Obj) {
      auto *o=schema->objects()->Get(f->type()->index());
      if (!o->is_struct()) offset=copy_table(b,*o,*GetFieldT(table,*f)).o;
    } else if (type==reflection::Union) {
      auto *tf=object.fields()->LookupByKey((f->name()->str()+"_type").c_str());
      require(tf!=nullptr,"missing union discriminator");
      auto *ev=schema->enums()->Get(f->type()->index())->values()->LookupByKey(GetFieldI<uint8_t>(table,*tf));
      require(ev && ev->union_type() && ev->union_type()->base_type()==reflection::Obj,
              "unsupported present NONE/string/struct union payload");
      auto *o=schema->objects()->Get(ev->union_type()->index());
      require(!o->is_struct(),"unsupported inline union struct");
      offset=copy_table(b,*o,*GetFieldT(table,*f)).o;
    } else if (type==reflection::Vector) {
      auto *v=table.GetPointer<const Vector<Offset<Table>> *>(f->offset());
      require(v!=nullptr,"present vector has no payload");
      const auto elem=f->type()->element();
      if (elem==reflection::String) {
        auto *strings=reinterpret_cast<const Vector<Offset<String>> *>(v);
        std::vector<Offset<String>> values;
        for (auto *s : *strings) values.push_back(b.CreateString(s));
        offset=b.CreateVector(values).o;
      } else if (elem==reflection::Obj && !schema->objects()->Get(f->type()->index())->is_struct()) {
        std::vector<Offset<const Table *>> values;
        auto *o=schema->objects()->Get(f->type()->index());
        for (auto *t : *v) values.push_back(copy_table(b,*o,*t));
        offset=b.CreateVector(values).o;
      } else {
        require(elem!=reflection::Union || v->size()==0,
                "nonempty union-vector requires separately qualified offset relocation");
        require(elem!=reflection::Array && elem!=reflection::Vector && elem!=reflection::Vector64,
                "unsupported nested/64-bit vector");
        size_t size=GetTypeSize(elem),alignment=size;
        if (elem==reflection::Obj) {
          auto *o=schema->objects()->Get(f->type()->index());
          size=o->bytesize();alignment=o->minalign();
        }
        require(size>0 && alignment>0,"unsupported zero-sized vector element");
        b.StartVector(v->size(),size,alignment);
        b.PushBytes(v->Data(),size*v->size());offset=b.EndVector(v->size());
      }
    } else require(IsScalar(type),"unsupported reflective field type");
    if (offset) offsets.push_back(offset);
  }
  const auto start=b.StartTable();size_t next=0;
  for (auto *f : *object.fields()) {
    if (!table.CheckField(f->offset())) continue;
    auto type=f->type()->base_type();
    if (type==reflection::Obj && schema->objects()->Get(f->type()->index())->is_struct()) {
      auto *o=schema->objects()->Get(f->type()->index());
      copy_inline(b,*f,table,o->minalign(),o->bytesize());
    } else if (IsScalar(type)) {
      const auto size=GetTypeSize(type);copy_inline(b,*f,table,size,size);
    } else {
      require(next<offsets.size(),"raw offset accounting mismatch");
      b.AddOffset(f->offset(),Offset<void>(offsets[next++]));
    }
  }
  require(next==offsets.size(),"raw offsets remain unused");
  return b.EndTable(start);
}
} // namespace modular_raw

inline void initialize_raw_schema(const char *path) {
  std::ifstream f(path,std::ios::binary);
  modular_raw::require(bool(f),"cannot read exact BFBS");
  modular_raw::schema_bytes.assign(std::istreambuf_iterator<char>(f),{});
  flatbuffers::Verifier v(modular_raw::schema_bytes.data(),modular_raw::schema_bytes.size());
  modular_raw::require(reflection::VerifySchemaBuffer(v),"BFBS verification failed");
  modular_raw::schema=reflection::GetSchema(modular_raw::schema_bytes.data());
}
template<class T> flatbuffers::Offset<T> raw_copy(flatbuffers::FlatBufferBuilder &b,
    const char *qualified_type, const T *table) {
  modular_raw::require(table!=nullptr && modular_raw::schema!=nullptr,"missing raw clone table/schema");
  auto *o=modular_raw::schema->objects()->LookupByKey(qualified_type);
  modular_raw::require(o!=nullptr,"unknown qualified table type");
  auto copied=modular_raw::copy_table(b,*o,*reinterpret_cast<const flatbuffers::Table *>(table));
  return flatbuffers::Offset<T>(copied.o);
}
