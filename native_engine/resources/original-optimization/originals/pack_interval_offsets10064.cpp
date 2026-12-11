// HOST-only offline memory planning. No device/kernel/retirement changes.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
struct Interval { uint64_t birth,death,bytes,align,offset=0; };
int main(int argc,char**argv) {
    if(argc!=5) return 2;
    std::ifstream input(argv[1]); uint64_t capacity; size_t count;
    input>>capacity>>count; std::vector<Interval> items(count);
    for(auto&x:items) input>>x.birth>>x.death>>x.bytes>>x.align;
    if(!input) return 3;
    std::string mode=argv[3]; bool high=std::string(argv[4])=="high";
    std::vector<size_t> order(count); std::iota(order.begin(),order.end(),0);
    auto key=[&](size_t i) -> long double {
        auto&x=items[i];
        if(mode=="size") return x.bytes;
        if(mode=="duration") return x.death-x.birth;
        if(mode=="area") return (long double)x.bytes*(x.death-x.birth);
        return -1;
    };
    if(mode!="size"&&mode!="duration"&&mode!="area") return 4;
    std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b) {
        if(key(a)!=key(b)) return key(a)>key(b);
        if(items[a].bytes!=items[b].bytes) return items[a].bytes>items[b].bytes;
        return items[a].birth<items[b].birth;
    });
    std::vector<size_t> placed; placed.reserve(count);
    std::vector<std::pair<uint64_t,uint64_t>> blocked; blocked.reserve(count);
    uint64_t highwater=0;
    for(size_t i:order) {
        auto&x=items[i]; blocked.clear();
        for(size_t j:placed) {
            auto&y=items[j];
            if(x.birth<y.death && y.birth<x.death)
                blocked.emplace_back(y.offset,y.offset+y.bytes);
        }
        std::sort(blocked.begin(),blocked.end());
        uint64_t cursor=0,at=0; bool found=false;
        auto gap=[&](uint64_t lo,uint64_t hi) {
            if(hi<lo || hi-lo<x.bytes) return;
            uint64_t candidate=high?(hi-x.bytes)/x.align*x.align:(lo+x.align-1)/x.align*x.align;
            if(candidate<lo || candidate+x.bytes>hi) return;
            if(!found || (high?candidate>at:candidate<at)) {at=candidate;found=true;}
        };
        for(auto[lo,hi]:blocked) { if(lo>cursor)gap(cursor,lo);cursor=std::max(cursor,hi); }
        gap(cursor,capacity);
        if(!found) {
            std::cout<<"NO_FIT "<<i+1<<" "<<placed.size()<<" "<<x.bytes<<"\n";return 1;
        }
        x.offset=at; highwater=std::max(highwater,at+x.bytes);placed.push_back(i);
    }
    std::ofstream output(argv[2]);
    for(auto&x:items)output<<x.offset<<"\n";
    if(!output) return 5;
    std::cout<<"FIT "<<count<<" "<<highwater<<"\n";
}
