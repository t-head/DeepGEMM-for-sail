# Sail JIT integration

The migration follows [DeepGEMM 66081d4](https://github.com/deepseek-ai/DeepGEMM/commit/66081d4c9c7d7c44f13fea402e5b622aa0f409c2) and the [upstream runtime layout](https://github.com/deepseek-ai/DeepGEMM/tree/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/runtime). The PPU variant of DeepJIT is distributed as source under `third-party/deep_jit`. Building Sail needs no CUDA toolkit or additional network checkout for DeepJIT.

## Code locations

| Area | Responsibility |
| --- | --- |
| `csrc/apis/config.hpp` and `csrc/python_api.cpp` | Initialize from the package path and optional SDK root, bind the runtime and preserve public configuration controls |
| `csrc/runtime/jit.hpp` | Select a lazy DeepJIT runtime by PPU device and HGGC context ID. Compatible contexts share disk artifacts only. |
| `csrc/runtime/runtime.hpp` | Manage compute budgets and acBLASLt resources |
| `csrc/jit_kernels/impls/compiler_options.hpp` | Translate operator-selected tuning settings into ordered compiler flags |
| `third-party/deep_jit/include/deep_jit/backend/hggc` | Compile with HGCC or HGRTC, load HGBIN, manage kernel lifetime, launch attributes and streams |
| DeepJIT common headers | Parse includes, compute cache keys, manage memory and disk caches, schedule precompilation |

## Calling conventions

Package import calls `_C.init(root)` and the PPU backend locates the SDK automatically.
Existing callers can still use `_C.init(root, sdk)` to select the SDK for HGCC, HGRTC headers
and hgobjdump without changing process environment variables. An explicit compiler override
(`DG_JIT_HGCC_COMPILER` or `DG_HGCC_COMPILER`) still takes precedence for HGCC.
Calling `_C.init(root)` again restores automatic SDK discovery for new runtime instances.
An in-flight compile keeps its runtime alive while the GIL is released. Reinitialization
invalidates W4A8 layout kernels, prepared plans and graph readiness for subsequent calls. Warm up again on the capture stream after reinitialization. A synchronous compile can finish on the previous runtime.

Each operator defines `generate(args)` directly. Out-of-tree C++ generators that used `generate_impl` should rename that method. Python operator signatures are unchanged. DeepJIT hashes included headers and caches the resulting kernels.

Set the grid, block and shared memory with `Jit::LaunchOptions`. Each unset field inherits the runtime default. If no stream is selected, launch uses the current stream. DeepJIT checks compile-only mode before launching. Operators still guard host work that consumes results or prepares graph capture.

```cpp
const auto owner = jit.get();
const auto kernel = owner->compile(tag, Op::generate(args), CompilerTuning{}(*owner, tag));
owner->launch(kernel, args.launch_args, args.kernel_params);
```

The standalone HGGC backend uses `DJ_JIT_USE_RUNTIME_API`. Sail accepts the existing `DG_JIT_USE_RUNTIME_API` build flag and maps it at the integration boundary. Both names select the same optional loader.

A dry run can return a null kernel. Check this before any resource query. Dry runs only compile variants reached without loading a function. For occupancy-driven fallback selection use synchronous warmup on the target device.

## Cache and warmup

- The default cache root is `~/.dj`. Override it with `DG_JIT_CACHE_DIR`. The old Sail cache format is left untouched.
- A committed entry contains `kernel.cu`, `kernel.hgbin`, `entry`, `meta.json` and `.committed` under `cache/<tag>.<digest>/`. The entry symbol is resolved before publishing the directory. A hit requires a nonempty binary and entry file, including in async precompilation. Missing artifacts trigger cache failover or an error.
- The signature covers the checked-out ACTLIZE revision, compiler versions, effective compiler and target flags, generated source and transitive `deep_gemm/` headers. If ACTLIZE has no Git metadata, the build hashes its `include/` and `tools/` trees. Rebuild after switching ACTLIZE revisions and restart after editing headers.
- For cache failover, provide colon-separated roots in `DG_JIT_CACHE_DIR`. `DJ_FS_TIMEOUT_MS` bounds each cache I/O task (default 10000 ms). A timed-out task can finish in the background while the caller tries the next root.
- `DG_JIT_USE_HGRTC=1` selects HGRTC. MegaMHC uses HGCC. PPU1.5 compressed FP8 H8 MQA logits also use HGCC because SDK 2.2 HGRTC produced incorrect values for both 64- and 128-wide heads. `DG_JIT_DISABLE_PCH=1` disables HGRTC precompiled headers.
- `deep_gemm.set_compile_mode(1)` compiles and loads synchronously while skipping JIT launches. Restore mode 0 before inference. A nonempty `HGGC_WARM_UP` also suppresses JIT launches, including the string `0`.
- `DG_JIT_DRY_RUN=1 DG_JIT_COMPILE_THREADS=4` schedules asynchronous compilation. Use a separate worker process and let it exit normally. Check the logs and published artifacts before serving.
- Operators with tested compile keys use `jit->compile_cached<Op>(tag, args, CompilerTuning{})` to skip source regeneration on a repeated specialization. This index stores weak kernel references and resets on a runtime change. `DG_JIT_DISABLE_SHORTCUT_CACHE=1` or `DG_JIT_DEBUG=1` bypasses it while keeping DeepJIT caches enabled.

## Measuring asynchronous precompilation

Run `python tests/bench_jit_precompile.py --repeats 2` to compare synchronous warmup with one and four background HGCC workers. Each trial starts with an empty cache and submits four BF16 shapes twice. The benchmark checks the published keys, replays the same inputs in a separate normal process and checks both numerical output and binary reuse.

`submit_ms` measures the eight calls after runtime initialization. In dry-run mode these calls enqueue jobs and return without loading or launching. `process_s` includes process startup, warmup, checks, draining the queue and process exit. Compare the latter for end-to-end warmup time. Both measurements exclude replay.

To compare larger worker pools, use a separate run for each workload.

```bash
python tests/bench_jit_precompile.py --workload small --modes async8 async16 async4 --repeats 2
python tests/bench_jit_precompile.py --workload extended --modes async16 async8 async4 --repeats 2
python tests/bench_jit_precompile.py --workload wide --modes async16 async8 --repeats 2
```

The extended workload uses BF16 and FP32 outputs with and without an input C for each of the four shapes. The wide workload applies the same variants to nine shapes. Check `kernels` and `peak_workers` alongside `process_s`. The scheduler can only run as many jobs as there are distinct keys. A four-kernel workload cannot exercise sixteen concurrent compilations.

## Validation

Run `bash develop.sh`, then these commands from the repository root. Choose the caselist for the installed hardware.

```bash
python tests/test_jit_compile_keys.py -v
python -m pytest -q tests/test_deepjit.py
python tests/checkin/run_checkin.py --caselist tests/checkin/checkin_890p.list --compile-workers 8
python tests/checkin/run_checkin.py --caselist tests/checkin/checkin_810e.list --compile-workers 8
```

Run `tests/test_cold_graph_capture.py` with pytest on M890. On 810E use `-k bf16`. The [standalone test](../third-party/deep_jit/README.md) exercises the backend independently of Sail.
