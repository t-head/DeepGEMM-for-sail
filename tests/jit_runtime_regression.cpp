// Standalone regressions for the host cache and PPU runtime (no Python GIL).
#include <barrier>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <future>
#include <sys/wait.h>
#include <thread>

#include "runtime/jit.hpp"

using namespace std::chrono_literals;
namespace fs = std::filesystem;

static void check_cache_race() {
    deep_jit::MemCache<int, int> cache;
    std::barrier both(2);
    auto lookup = [&] {
        return cache.get_or_create(1, [&] {
            both.arrive_and_wait();
            return std::make_shared<int>(42);
        });
    };
    auto other = std::async(std::launch::async, lookup);
    auto first = lookup();
    assert(other.get() == first);
    assert(cache.cache.at(1) == first);
}

static void check_precompiler() {
    deep_jit::Precompiler pool(2);
    int count = 0;
    pool.enqueue("same", [&] { ++count; });
    pool.enqueue("same", [] { throw std::logic_error("duplicate"); });
    pool.finish();
    pool.finish();
    assert(count == 1);

    deep_jit::Precompiler failing(1);
    failing.enqueue("err", [] { throw std::runtime_error("expected"); });
    try {
        failing.finish();
        assert(false);
    } catch (const std::runtime_error& e) {
        assert(std::string(e.what()) == "expected");
    }
    failing.finish();
}

static void check_timeout() {
    const std::string path = "/tmp/toolchain's $dir (v1) & more";
    assert(deep_jit::call_external_command(deep_jit::shell_command(
        {"printf", "[%s]", path, "", "--include-path=" + path})) ==
        "[" + path + "][][--include-path=" + path + "]");

    // A grandchild still holds the command pipe when the shell exits.
    try {
        deep_jit::call_external_command("(sleep 1; touch late) & exit 0", false, 200ms);
        assert(false);
    } catch (const deep_jit::exception::Exception& e) {
        assert(std::string(e.what()).find("timed out") != std::string::npos);
    }
    assert(waitpid(-1, nullptr, WNOHANG) == -1 && errno == ECHILD);
    std::this_thread::sleep_for(1100ms);
    assert(!fs::exists("late"));
}

static void check_contexts() {
    using namespace deep_gemm;
    DJ_HG(hgInit(0));
    assert(hggcFree(nullptr) == hggcSuccess);
    HGcontext a = nullptr, b = nullptr;
    HGdevice device;
    DJ_HG(hgCtxGetCurrent(&a));
    DJ_HG(hgCtxGetDevice(&device));
    init_jit(fs::current_path().string());
    const auto compile = [] {
        return jit->compile("context_test",
            R"(extern "C" __global__ void store(int* out, int v) { *out = v; })");
    };
    const auto execute = [](const CompiledKernel& kernel, int value) {
        int* ptr = nullptr;
        int result = 0;
        assert(hggcMalloc(reinterpret_cast<void**>(&ptr), sizeof(int)) == hggcSuccess);
        jit->launch(kernel, {.grid_dim = dim3(1), .block_dim = dim3(1)}, ptr, value);
        assert(hggcMemcpy(&result, ptr, sizeof(int), hggcMemcpyDeviceToHost) == hggcSuccess);
        assert(result == value);
        assert(hggcFree(ptr) == hggcSuccess);
    };
    const auto first = jit.get();
    const auto ka = compile();
    execute(ka, 137);
    DJ_HG(hgCtxCreate(&b, nullptr, 0, device));
    assert(a && b && a != b && first != jit.get());
    const auto kb = compile();
    assert(ka != kb);
    execute(kb, 271);
    DJ_HG(hgCtxSetCurrent(a));
    assert(first == jit.get() && ka == compile());
    execute(ka, 419);
    DJ_HG(hgCtxDestroy(b));
}

int main() {
    check_cache_race();
    check_precompiler();
    check_timeout();
    check_contexts();
}
