// 1024 列 FP32 两两归约。枚举原始列号十个比特的消去次序。
// 仅在一组输入的结果逐位相等且候选唯一时报告成功。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
constexpr int columns = 1024;
constexpr int probes = 16;
using Order = std::array<int, 10>;
using Probe = std::array<float, probes>;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

struct Search {
    Probe expected{};
    Order candidate{}, match{};
    int count = 0;

    // v 是按列优先排列的独立探针。每层只写入半个工作区，递归复用余下区间。
    void visit(const float* v, float* work, Order axes, int depth) {
        if (depth == 10) {
            if (std::memcmp(v, expected.data(), probes * sizeof(float)) == 0) {
                match = candidate;
                ++count;
            }
            return;
        }
        const int n = (columns >> depth) * probes;
        for (int i = 0; i < 10 - depth; ++i) {
            const int distance = probes << i;
            for (int base = 0; base < n; base += 2 * distance) {
                for (int j = 0; j < distance; ++j) {
                    work[base / 2 + j] = v[base + j] + v[base + distance + j];
                }
            }
            candidate[depth] = axes[i];
            auto next = axes;
            for (int j = i; j < 9 - depth; ++j) next[j] = axes[j + 1];
            visit(work, work + n / 2, next, depth + 1);
        }
    }
};

struct Input {
    std::vector<float> data = std::vector<float>(columns * probes);
    Probe expected{};

    Search solve() const {
        Search search;
        search.expected = expected;
        std::vector<float> work(data.size());
        search.visit(data.data(), work.data(), {0,1,2,3,4,5,6,7,8,9}, 0);
        return search;
    }

    // 独立生成预期输出。保留原始列位置，每层只更新配对中较小的下标。
    void generate(const Order& order) {
        auto v = data;
        int removed = 0;
        for (auto bit : order) {
            int mask = 1 << bit;
            removed |= mask;
            for (int i = 0; i < columns; ++i) {
                if ((i & removed) != 0) continue;
                for (int j = 0; j < probes; ++j)
                    v[i * probes + j] += v[(i | mask) * probes + j];
            }
        }
        std::copy_n(v.begin(), probes, expected.begin());
    }
};

void test() {
    std::mt19937 rng(291);
    Input x;
    for (auto& a : x.data) {
        const int signed_value = int(rng() % (1u << 24)) - (1 << 23);
        a = std::ldexp(float(signed_value), int(rng() % 16) - 26);
    }
    for (const Order& order : {Order{0,1,2,3,4,5,6,7,8,9}, Order{9,8,7,6,0,1,2,3,4,5},
                               Order{3,2,0,1,8,9,5,7,4,6}}) {
        x.generate(order);
        auto r = x.solve();
        if (r.count != 1 || r.match != order) throw std::runtime_error("合成顺序未唯一恢复");
    }
    Input zero;
    if (zero.solve().count != 3628800) throw std::runtime_error("漏掉了等价次序");
    zero.expected[0] = 1;
    if (zero.solve().count != 0) throw std::runtime_error("错误匹配");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        test();
        std::cout << "三种合成顺序、无解和多解通过\n";
        return 0;
    }
    if (argc != 2 || std::strcmp(argv[1], "--stdin") != 0) return 2;
    Input x;
    std::array<float, columns + 1> row{};
    for (int i = 0; i < probes; ++i) {
        if (std::fread(row.data(), sizeof(float), row.size(), stdin) != row.size()) return 2;
        for (float v : row) if (!std::isfinite(v)) return 2;
        for (int j = 0; j < columns; ++j) x.data[j * probes + i] = row[j];
        x.expected[i] = row.back();
    }
    if (std::fgetc(stdin) != EOF || std::ferror(stdin)) return 2;
    auto result = x.solve();
    std::cout << "完全匹配的顺序数 " << result.count << '\n';
    if (result.count != 1) return 1;
    for (auto bit : result.match) std::cout << bit << ' ';
    std::cout << '\n';
    return 0;
}
