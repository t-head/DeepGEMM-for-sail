# DeepJIT for PPU

The headers in this tree are based on [DeepSeek DeepJIT 6e4bba8](https://github.com/deepseek-ai/DeepJIT/tree/6e4bba88ee9e73a0986714f7f6bb45590ebeb04d) under the [MIT license](LICENSE). Sail instantiates only `deep_jit::Runtime<deep_jit::PPU>`. The bundled upstream CUDA backend uses the same shell argument quoting as the PPU backend so paths containing spaces or apostrophes remain intact.

The PPU implementation lives in `include/deep_jit/backend/ppu/`. It has no dependency on DeepGEMM headers. Lazy initialization selects a runtime per PPU and context. Both `get()` and `operator->` retain a shared owner, so replacing the lazy runtime cannot invalidate a call in progress.

## Standalone smoke test

Run from this directory in a PPU SDK environment with a C++20 compiler.

```bash
sdk=${PPU_SDK:-${PPU_HOME:-/usr/local/PPU_SDK}}
build=$(mktemp -d)
g++ -std=c++20 -DDJ_DISABLE_GIL=1 -Iinclude -I"$sdk/include" -L"$sdk/lib" \
    tests/ppu_smoke.cpp -lhggc -lhggcrt1 -lhgrtc -ldl -pthread -o "$build/ppu_smoke"
TEST_JIT_CACHE_DIR="$build/cache" "$build/ppu_smoke"
TEST_JIT_CACHE_DIR="$build/cache" TEST_JIT_USE_HGRTC=1 "$build/ppu_smoke"
```

Each invocation checks in-process reuse and a device write of 137. With `DJ_DISABLE_GIL=1` the standalone caller supplies its own stream or uses the default stream. Sail gets the current stream from PyTorch.

The driver module loader is the default. With `HGGCRT_VERSION >= 12080`, the build flag `-DDG_JIT_USE_RUNTIME_API` requests the runtime library API. SDKs returning an unimplemented or unsupported load status fall back to the module loader. Other errors propagate. The smoke test prints the actual loader and checks shared memory configuration, resource queries, occupancy and launch. Resource queries and launch use the handle selected by the loader.
