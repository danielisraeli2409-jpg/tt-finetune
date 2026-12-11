// Exercise the actual planner against simultaneous byte assignment, HOST only.
extern "C" int tt_owned_phi_HOST_regression_6333(){
 try{
  using namespace recurrent_device_phase;
  auto region=[](uint32_t a){return Physical{a,32,8,256,32,nullptr};};
  auto move=[&](uint32_t d,uint32_t s){return Transfer{region(d),{region(s)},2};};
  uint32_t cases=0;
  auto check=[&](std::vector<Transfer> input,bool acyclic){
   uint32_t temporary=0x10000000,allocations=0;
   const auto groups=parallel_phi_with_owned_temporaries(input,[&](const Physical&s){auto t=s;t.address=temporary;temporary+=4096;++allocations;return t;});
   if(acyclic){const auto old=parallel_phi(input);require(old.size()==groups.size()&&allocations==0,"acyclic grouping changed");for(size_t g=0;g<old.size();++g){require(old[g].size()==groups[g].size(),"acyclic group width changed");for(size_t i=0;i<old[g].size();++i)require(same(old[g][i].destination,groups[g][i].destination)&&same(old[g][i].sources[0],groups[g][i].sources[0]),"acyclic copy order changed");}}
   std::map<uint32_t,std::array<uint32_t,64>> memory;
   for(const auto&t:input){for(const auto&p:{t.destination,t.sources.at(0)}){auto&v=memory[p.address];for(uint32_t i=0;i<v.size();++i)v[i]=(i%5==0?0x80000000u:(i%7==0?0x7fc01234u:p.address^i*0x9e3779b9u));}}
   const auto initial=memory;
   for(const auto&group:groups){const auto before=memory;for(const auto&t:group){require(t.minimum_epoch==2,"source epoch changed");memory[t.destination.address]=before.at(t.sources.at(0).address);}}
   for(const auto&t:input)require(memory[t.destination.address]==initial.at(t.sources.at(0).address),"not simultaneous byte-exact assignment");
   ++cases;
  };
  check({move(4096,8192),move(8192,12288)},true);
  check({move(4096,4096)},true);
  check({move(4096,12288),move(8192,16384)},true);
  check({move(4096,12288),move(4096,12288)},true);
  check({move(4096,8192),move(8192,4096)},false);
  check({move(4096,8192),move(8192,12288),move(12288,4096),move(16384,4096)},false);
  std::array<uint32_t,4> permutation{0,1,2,3};do{
   std::vector<Transfer> v;bool identity=true;for(uint32_t i=0;i<4;++i){v.push_back(move(4096*(i+1),4096*(permutation[i]+1)));identity&=i==permutation[i];}
   check(v,identity);
  }while(std::next_permutation(permutation.begin(),permutation.end()));
  uint32_t rejected=0;
  for(int which=0;which<5;++which){
   try{
    auto v=std::vector<Transfer>{move(4096,8192),move(8192,4096)};
    if(which==0)v.push_back(move(4096,12288));
    if(which==1)v.at(0).sources.push_back(region(12288));
    parallel_phi_with_owned_temporaries(v,[&](const Physical&s){auto t=s;t.address=0x10000000;if(which==2)t.address=4096;if(which==3)++t.pages;return t;});
   }catch(const std::runtime_error&){++rejected;}
  }
  require(cases==30&&rejected==5,"phi HOST coverage count");return 35;
 }catch(...){return -1;}
}
