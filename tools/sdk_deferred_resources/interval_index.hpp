// Time index for pack_interval_offsets10064. The union of past address ranges
// intersecting a lifetime is all its gap scan observes. No allocation policy
// or order is part of this index. Lifetimes and byte spans are half open.
#include <memory>
#include <cassert>
class IntervalIndex {
    using Address = std::pair<uint64_t, uint64_t>;
    using Ranges = std::vector<Address>;
    static void add(Ranges& spans, Address block) {
        auto it = std::lower_bound(spans.begin(), spans.end(), block.first,
            [](Address a, uint64_t lo) { return a.second < lo; });
        if (it == spans.end() || it->first > block.second) {
            spans.insert(it, block);
            return;
        }
        it->first = std::min(it->first, block.first);
        it->second = std::max(it->second, block.second);
        auto end = it + 1;
        while (end != spans.end() && end->first <= it->second) {
            it->second = std::max(it->second, end->second);
            ++end;
        }
        spans.erase(it+1, end);
    }
    struct Node {
        Ranges touch, cover;
        std::unique_ptr<Node> left, right;
        std::vector<const Interval*> partial;
    };
    static void insert(std::unique_ptr<Node>& ptr, uint64_t lo, uint64_t hi, const Interval& x) {
        if (!ptr) ptr = std::make_unique<Node>();
        auto& node = *ptr;
        const Address block{x.offset, x.offset+x.bytes};
        add(node.touch, block);
        if (x.birth <= lo && x.death >= hi) {
            add(node.cover, block);
        } else if (hi-lo <= 256) {
            node.partial.push_back(&x);
        } else {
            auto mid = lo + (hi-lo)/2;
            if (x.birth < mid) insert(node.left, lo, mid, x);
            if (x.death > mid) insert(node.right, mid, hi, x);
        }
    }
    static void collect(const Node* node, uint64_t lo, uint64_t hi, const Interval& x, Ranges& out) {
        if (!node) return;
        const bool whole = x.birth <= lo && x.death >= hi;
        const auto& hit = whole ? node->touch : node->cover;
        out.insert(out.end(), hit.begin(), hit.end());
        if (whole) return;
        if (hi-lo <= 256) {
            for (auto y : node->partial)
                if (x.birth < y->death && y->birth < x.death)
                    out.emplace_back(y->offset, y->offset+y->bytes);
        } else {
            auto mid = lo + (hi-lo)/2;
            if (x.birth < mid) collect(node->left.get(), lo, mid, x, out);
            if (x.death > mid) collect(node->right.get(), mid, hi, x, out);
        }
    }
    std::unique_ptr<Node> root;
    uint64_t end = 0;
public:
    explicit IntervalIndex(const std::vector<Interval>& items) {
        for (const auto& x : items) {
            assert(x.death > x.birth && x.bytes && x.align);
            end = std::max(end, x.death);
        }
    }
    void place(const Interval& x) { insert(root, 0, end, x); }
    void blocked_by(const Interval& x, Ranges& out) const { collect(root.get(), 0, end, x, out); }
};
