#include <deep_jit/backend/hggc/backend.hpp>
#include <cstdio>

int main() {
    deep_jit::Runtime<deep_jit::HGGC> jit(deep_jit::Config(std::filesystem::current_path(), "TEST"));
    const auto source = R"(
extern "C" __global__ void store_int(int* out, int value) {
    out[0] = value;
}
)";
    auto kernel = jit.compile("store_int", source);
    if (!kernel || kernel != jit.compile("store_int", source)) return 1;
#if HGGCRT_VERSION >= 12080 && defined(DJ_JIT_USE_RUNTIME_API)
    std::printf("PPU loader %s\n", kernel->runtime_kernel ? "runtime" : "driver fallback");
#else
    std::puts("PPU loader driver");
#endif
    kernel->set_shared_memory(1024);
    const auto resources = kernel->resources();
    const int blocks = kernel->max_active_blocks(64, 1024);
    std::printf("PPU registers %d, active blocks %d\n", resources.registers, blocks);
    if (resources.registers < 0 || blocks <= 0) return 5;
    int* ptr = nullptr;
    int result = 0;
    if (hggcMalloc(reinterpret_cast<void**>(&ptr), sizeof(int)) != hggcSuccess) return 2;
    jit.launch(kernel, {.grid_dim = dim3(1), .block_dim = dim3(1), .num_smem_bytes = 1024}, ptr, 137);
    if (hggcMemcpy(&result, ptr, sizeof(int), hggcMemcpyDeviceToHost) != hggcSuccess) return 3;
    hggcFree(ptr);
    std::printf("PPU result %d\n", result);
    return result == 137 ? 0 : 4;
}
