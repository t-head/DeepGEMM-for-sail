import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HEURISTICS = ROOT / "csrc/jit_kernels/heuristics"

CPP_SOURCE = r'''#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include "ppu0010/mega_moe_int8_tile.hpp"

using std::gcd;

#define DG_HOST_ASSERT(condition) assert(condition)
#define TORCH_CHECK(condition, ...) assert(condition)

namespace deep_gemm {
enum class GemmType { Normal, Batched, MGroupedContiguous, MGroupedNoPad, MegaMoE };
inline int ceil_div(int a, int b) { return (a + b - 1) / b; }
inline constexpr bool is_ppu1v5_device() { return false; }
struct Runtime { int get_mk_alignment_for_contiguous_layout() const { return 128; } };
inline Runtime runtime;
inline Runtime* heuristics_runtime = &runtime;
struct DeviceProp {
    char name[32];
    int64_t sharedMemPerMultiprocessor;
    int maxThreadsPerMultiProcessor, maxThreadsPerBlock;
};
struct DeviceRuntime {
    DeviceProp prop{"ZW810E", 262144, 1024, 1024};
    DeviceProp* get_prop() { return &prop; }
};
inline DeviceRuntime device;
inline DeviceRuntime* device_runtime = &device;
}

namespace deep_gemm_lut {
enum class RuntimeLutKind { INT8 };
inline std::optional<std::tuple<int, int, int, int, int, int>> get_runtime_config(
        int, int, int, int, deep_gemm::GemmType, RuntimeLutKind) {
    return std::nullopt;
}
}

namespace deep_gemm_int8_lut {
using Tile = std::tuple<int, int, int, int, int, int>;
inline std::optional<Tile> get_best_configs_from_lut(int, int, int, deep_gemm::GemmType) {
    return std::nullopt;
}
}

namespace deep_gemm_adaptive {
inline bool int8_adaptive_enabled(int, int, int) { return false; }
inline constexpr int WE_PER_CU = 16;
}

namespace deep_gemm_int8 {
using namespace deep_gemm;
using Config = std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>;

inline std::tuple<int, int, int> get_smem_config(int num_stages, int, int block_m,
                                                  int block_n, int block_k = 128,
                                                  int bpp = 1, int element_b_bits = 8) {
    const int output = block_m * block_n * 2;
    const int mainloop = num_stages * (block_m + block_n) * block_k * bpp * element_b_bits / 8;
    return {std::max(output, mainloop), 128, 0};
}

inline int get_smem_occ(int block_m, int block_n, int block_k, int num_stages) {
    if (block_m == 0) return 0;
    const int bytes = std::max(2 * block_m * block_n,
        num_stages * (block_m + block_n) * block_k);
    return 262144 / bytes;
}

inline Config get_best_configs_ppu1v5(int, int, int, int, int,
                                      GemmType, int, std::optional<int>, const std::vector<int>*) {
    assert(false);
    return {};
}

inline Config get_adaptive_configs_int8(int, int, int, int) {
    assert(false);
    return {};
}

REAL_GET_BEST_CONFIGS
}

namespace deep_gemm::mega {
template <class T>
inline T get_env(const char*, T default_value = T{}) { return default_value; }

struct MegaMoEPhaseConfig {
    int num_sms, block_m, block_n, block_k, warp_m, warp_n, num_stages, smem_size;
};
struct MegaMoEL1Config : MegaMoEPhaseConfig { int copy_blocks, k_tiles_per_flag; };
struct MegaMoEL2Config : MegaMoEPhaseConfig {};
struct MegaMoEConfig { MegaMoEL1Config l1; MegaMoEL2Config l2; };

inline Int8MegaMoETileResources resources{262144, 1024, 1024, deep_gemm_adaptive::WE_PER_CU};
inline auto base(int bn = 128) {
    return MegaMoEPhaseConfig{20, 128, bn, 128, 64, bn == 128 ? 32 : 64, 2, -1};
}

struct DeviceProp {
    int64_t sharedMemPerMultiprocessor;
    int maxThreadsPerMultiProcessor, maxThreadsPerBlock;
};
struct DeviceRuntime {
    DeviceProp prop{262144, 1024, 1024};
    DeviceProp* get_prop() { return &prop; }
};
inline DeviceRuntime device;
inline DeviceRuntime* device_runtime = &device;
inline auto make_phase_config(const deep_gemm_int8::Config& config) {
    const auto [num_sms, bm, bn, bk, wm, wn, stages, smem] = config;
    return MegaMoEPhaseConfig{num_sms, bm, bn, bk, wm, wn, stages, std::get<0>(smem)};
}
inline int get_int8_mega_moe_copy_threads(int requested) { return requested ? requested : 256; }
inline int aligned_copy_ktpf(int, int, int) { return 8; }
inline int select_l1_copy_blocks(int, int, int, int, const MegaMoEPhaseConfig&, int, int) { return 2; }
INTEGRATED_SELECTOR
}

using namespace deep_gemm::mega;

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string test = argv[1];
    if (test == "real_heuristic") {
        assert(int8_mega_moe_heuristic_tuned_tile("ZW810"));
        assert(int8_mega_moe_heuristic_tuned_tile("ZW810E"));
        assert(!int8_mega_moe_heuristic_tuned_tile("ZW610E"));
        assert(!int8_mega_moe_heuristic_tuned_tile("ZW-M890P"));
        auto l1 = deep_gemm_int8::get_best_configs(
            131072, 4096, 6144, 16, 20, deep_gemm::GemmType::MegaMoE,
            256, std::nullopt, nullptr, std::nullopt, nullptr, 0, false);
        assert(std::get<1>(l1) == 128 && std::get<2>(l1) == 128);
        assert(std::get<3>(l1) == 128 && std::get<4>(l1) == 32 && std::get<5>(l1) == 64);
        assert(std::get<6>(l1) == 2 && std::get<0>(std::get<7>(l1)) == 65536);

        const auto boundary = deep_gemm_int8::get_best_configs(
            127, 4096, 6144, 16, 20, deep_gemm::GemmType::MegaMoE,
            256, std::nullopt, nullptr, std::nullopt, nullptr, 0, false);
        assert(std::get<1>(boundary) == 64);

        const auto boundary_tuned = deep_gemm_int8::get_best_configs(
            128, 4096, 6144, 16, 20, deep_gemm::GemmType::MegaMoE,
            256, std::nullopt, nullptr, std::nullopt, nullptr, 0, false);
        assert(std::get<1>(boundary_tuned) == 128 && std::get<2>(boundary_tuned) == 128);
        assert(std::get<3>(boundary_tuned) == 128 && std::get<4>(boundary_tuned) == 32 &&
               std::get<5>(boundary_tuned) == 64 && std::get<6>(boundary_tuned) == 2);
        assert(std::get<0>(std::get<7>(boundary_tuned)) == 65536);

        const auto scatter = deep_gemm_int8::get_best_configs(
            131072, 6144, 2048, 16, 20, deep_gemm::GemmType::MegaMoE,
            256, std::nullopt, nullptr, std::nullopt, nullptr, 128, true);
        assert(std::get<1>(scatter) == 256 && std::get<2>(scatter) == 128);
        assert(std::get<4>(scatter) == 64 && std::get<5>(scatter) == 32);

        const auto other_budget = deep_gemm_int8::get_best_configs(
            131072, 4096, 6144, 16, 32, deep_gemm::GemmType::MegaMoE,
            256, std::nullopt, nullptr, std::nullopt, nullptr, 0, false);
        assert(std::get<1>(other_budget) == 128 && std::get<4>(other_budget) == 32 &&
               std::get<5>(other_budget) == 64);
        std::strcpy(deep_gemm::device_runtime->get_prop()->name, "ZW610E");
        const auto other_device = deep_gemm_int8::get_best_configs(
            131072, 4096, 6144, 16, 20, deep_gemm::GemmType::MegaMoE,
            256, std::nullopt, nullptr, std::nullopt, nullptr, 0, false);
        assert(std::get<1>(other_device) == 128 && std::get<4>(other_device) == 64 &&
               std::get<5>(other_device) == 64);
        std::strcpy(deep_gemm::device_runtime->get_prop()->name, "ZW810E");
    } else if (test == "short_k") {
        const auto scatter = deep_gemm_int8::get_best_configs(
            16, 2048, 256, 8, 20, deep_gemm::GemmType::MegaMoE,
            256, std::nullopt, nullptr, std::nullopt, nullptr, 128, true);
        assert(std::get<1>(scatter) > 0 && std::get<2>(scatter) == 128);
        assert(std::get<3>(scatter) == 64 && std::get<5>(scatter) == 32);
        assert(256 % std::get<3>(scatter) == 0 && std::get<6>(scatter) >= 2);
    } else if (test == "constraints") {
        auto c = base();
        assert(int8_mega_moe_tile_fits(c, 6144, false, resources));
        assert(int8_mega_moe_tile_fits(c, 6144, true, resources));
        assert(int8_mega_moe_tile_smem(c, false) == 65536);
        assert(int8_mega_moe_tile_smem(c, true) == 65536);
        c.warp_n = 0;
        assert(!int8_mega_moe_tile_fits(c, 6144, true, resources));
        c = base(64); c.warp_n = 32;
        assert(!int8_mega_moe_tile_fits(c, 6144, true, resources));
        c = base(); c.warp_m = 48;
        assert(!int8_mega_moe_tile_fits(c, 6144, false, resources));
        c = base(); c.block_k = 256;
        assert(!int8_mega_moe_tile_fits(c, 6000, false, resources));
        c = base(); c.block_m = INT_MAX;
        assert(!int8_mega_moe_tile_fits(c, 6144, false, resources));
    } else if (test == "resource_limits") {
        auto limited = resources;
        limited.threads_per_block = limited.threads_per_sm = 128;
        assert(!int8_mega_moe_tile_fits(base(), 6144, false, limited));
        limited = resources;
        limited.smem_per_sm = 32768;
        assert(!int8_mega_moe_tile_fits(base(), 6144, false, limited));
    } else if (test == "overrides") {
        auto c = base();
        assert(apply_int8_mega_moe_tile_override(c, " 0,256,0,0,64,0 \n"));
        assert(c.block_n == 256 && c.warp_n == 64);
        assert(int8_mega_moe_tile_smem(c, false) == 98304);
        assert(!apply_int8_mega_moe_tile_override(c, nullptr));
        assert(c.block_n == 256 && c.warp_n == 64);
        for (const char* value : {"", "1,2,3", "0,128,0,0,32,0junk",
                                  "0,128,0,0,32,0,1", "0,128,0,0,-1,0",
                                  "0,9999999999999999999999,0,0,32,0"}) {
            assert(!apply_int8_mega_moe_tile_override(c, value));
            assert(c.block_n == 256 && c.warp_n == 64);
        }
    } else if (test == "integration") {
        const auto c = select_int8_mega_moe(4096, 6144, 2048, 16, 20);
        assert(c.l1.block_m == 128 && c.l1.block_n == 128 && c.l1.warp_m == 32 &&
               c.l1.warp_n == 64 && c.l1.smem_size == 65536);
        assert(c.l2.block_m == 256 && c.l2.block_n == 128 && c.l2.warp_n == 32 &&
               c.l2.smem_size == 98304);
        assert(c.l1.copy_blocks == 2 && c.l1.k_tiles_per_flag == 8);
    } else {
        return 1;
    }
}
'''


class TestInt8MegaMoETile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        if not compiler or shutil.which(compiler[0]) is None:
            raise unittest.SkipTest("A C++17 host compiler is required")
        cls.build_dir = tempfile.TemporaryDirectory(prefix="mega_moe_int8_tile_")
        cls.addClassCleanup(cls.build_dir.cleanup)
        cls.binary = Path(cls.build_dir.name) / "test_tile"
        common = (HEURISTICS / "ppu0010/common_int8.hpp").read_text()
        marker = "std::tuple<int, int, int, int, int, int, int, std::tuple<int, int, int>>\nget_best_configs(int m"
        start = common.index(marker, common.index("get_adaptive_configs_int8"))
        end = common.index("\n} // namespace deep_gemm_int8", start)
        real_get_best_configs = common[start:end]
        selector = (HEURISTICS / "ppu0010/mega_moe.hpp").read_text()
        selector = selector[selector.index("static MegaMoEConfig select_int8_mega_moe("):
                            selector.index("\ninline int combine_num_threads(")]
        source = (CPP_SOURCE.replace("REAL_GET_BEST_CONFIGS", real_get_best_configs)
                  .replace("INTEGRATED_SELECTOR", selector))
        result = subprocess.run(
            compiler + [
                "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-Wno-unused-variable",
                "-fsanitize=undefined,address", "-fno-omit-frame-pointer", "-g",
                "-I", str(HEURISTICS), "-x", "c++", "-", "-o", str(cls.binary),
            ],
            input=source,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def run_case(self, name):
        environment = os.environ.copy()
        environment.pop("DG_MEGAMOE_INT8_L1_TILE", None)
        environment.pop("DG_MEGAMOE_INT8_L2_TILE", None)
        result = subprocess.run([str(self.binary), name], capture_output=True, text=True, env=environment)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_real_heuristic_selects_phase_tiles(self):
        self.run_case("real_heuristic")

    def test_short_k_scatter_keeps_bn128_candidate(self):
        self.run_case("short_k")

    def test_kernel_constraints(self):
        self.run_case("constraints")

    def test_device_resource_limits(self):
        self.run_case("resource_limits")

    def test_overrides_are_atomic(self):
        self.run_case("overrides")

    def test_selector_integration(self):
        self.run_case("integration")


if __name__ == "__main__":
    unittest.main()
