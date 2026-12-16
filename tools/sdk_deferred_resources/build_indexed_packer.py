"""Build the pinned interval packer with only its exhaustive blocker lookup indexed."""
import hashlib, subprocess, sys
from pathlib import Path

def source(origin):
    data = origin.read_bytes()
    if hashlib.sha256(data).hexdigest() != "3c268c4608e79afec25eab4acab4141a2a2ae3e597f17a09ff212ba5f58b15c8":
        raise ValueError("Unknown original packer source")
    text = data.decode()
    start = text.index("        for(size_t j:placed)")
    stop = text.index("        std::sort(blocked", start)
    text = text[:start] + "        index.blocked_by(x, blocked);\n" + text[stop:]
    return (text.replace("int main(", '#include "interval_index.hpp"\nint main(')
        .replace("    uint64_t highwater", "    IntervalIndex index(items);\n    uint64_t highwater")
        .replace("placed.push_back(i);", "placed.push_back(i); index.place(x);"))

if __name__ == '__main__':
    base, dest = map(Path, sys.argv[1:])
    origin = base / 'native_engine/resources/original-optimization/originals/pack_interval_offsets10064.cpp'
    subprocess.run(['/usr/bin/g++', '-O3', '-std=c++17', '-I', str(Path(__file__).resolve().parent),
                    '-ffile-prefix-map='+str(Path(__file__).resolve().parent)+'=tt-finetune/index',
                    '-x', 'c++', '-', '-o', str(dest)], input=source(origin), text=True, check=True)
    print(hashlib.sha256(dest.read_bytes()).hexdigest())
