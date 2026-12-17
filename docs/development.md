# DeepGEMM Development and PR Acceptance Guidelines

## 1. Submission and review

### 1.1 Define requirements and acceptance criteria in an Issue

The requester describes the use case, problem to solve, supported scope and constraints in an Issue, and provides verifiable acceptance criteria, including the scenarios to cover and their expected results. The development agent uses these criteria to choose an implementation and write test cases.

### 1.2 Deliver the implementation and validation evidence in a PR

Every PR links to an Issue. An existing Issue may be reused when its goals and acceptance criteria cover the change. The development agent delivers the implementation, relevant tests and documentation against those criteria.

Limit the PR body to test methods actually executed, their results and applicable performance data. When performance validation is involved, include before-and-after measurements for representative workloads and reproduction commands. Use the requirements in the following table as applicable.

### 1.3 Acceptance requirements by PR scenario

When a PR involves multiple types of changes, apply the requirements for each relevant type.

| PR scenario | What the Issue must specify | What the PR must validate or deliver |
| --- | --- | --- |
| Performance optimization | Target operator, typical workloads, performance bottleneck or improvement goal. Include any existing performance baseline or regression constraints. | Validate correctness on affected paths and report performance comparisons under identical conditions, individual gains and the largest regression. See [Performance validation and tradeoffs](#4-performance-validation-and-tradeoffs). |
| New operator, new or changed API | Use case, actual callers, expected inputs and outputs, supported scope and compatibility requirements, plus typical scenarios and boundaries to accept. | Validate interface behavior and compatibility, add checkin UTs and update API documentation. Validate dump/replay for new APIs. For upstream-compatible entry points, record the upstream revision and contract differences in the API documentation. See [Interface contracts](#21-interface-contracts) and [Correctness validation](#3-correctness-validation). |
| Bug fix | Minimal reproducer or triggering conditions, actual behavior and expected behavior. | Demonstrate the fix with regression tests and validate related affected paths. See [Test scope and results](#31-test-scope-and-results). |
| Internal refactoring | Structural problem to solve, scope of changes and external behavior to preserve. | Validate interface and numerical behavior on affected paths. Add targeted performance comparisons for performance-sensitive paths. See [Correctness validation](#3-correctness-validation). |

For API changes, summarize user-visible changes in README and CHANGELOG, and put complex contracts in `docs/api/`. Use public product names such as M890 in README and release notes; code may retain existing architecture identifiers.

Keep local build artifacts, profiler reports, machine-specific settings, `tmp/` and unrequested examples out of the submission.

### 1.4 Development self-checks and review

- **Development agents** inspect the complete diff before submission, check the implementation, tests and interface contracts, and run available validation appropriate to the scope. After updating a PR, revalidate affected paths and update the results.
- **Review agents** assess the current commit against applicable requirements. Findings must include the requirement, code location or evidence, and actual impact. When execution evidence is missing, identify the paths awaiting validation and the materials to supply. Merging remains subject to the repository's existing human approval and CI requirements.

### 1.5 Admission to human review

Before submitting a PR, complete the linked Issue, PR description, test results and applicable performance reports according to the requirements above. Make the requirements, supported scope, acceptance criteria and validation evidence clear and complete.

The review agent checks admission against the current commit and applicable requirements:

- **When requirements are not met**, it lists specific problems and missing materials in the PR. Address the feedback and update validation results. Until the relevant problems are resolved, the PR does not enter the corresponding Owner's formal human review process.
- **Once requirements are met**, the PR is marked as having passed the mandatory criteria and awaiting Owner review, and the corresponding Owner is notified.
- **After new commits**, revalidate affected paths and update reports. Admission checks apply to the latest commit.

Passing admission means the PR meets the basic conditions for human review; it is not approval to merge. Merging still requires the repository's CI checks and maintainer approval.

```mermaid
flowchart LR
    A[Prepare Issue, PR and validation reports] --> B{Admission requirements met?}
    B -- No --> C[Address feedback and update evidence]
    C --> B
    B -- Yes --> D[Mark ready and notify Owner]
    D --> E[Owner review and required CI]
```

## 2. Interfaces and implementation

### 2.1 Interface contracts

- **Upstream compatibility.** Align interface signatures, parameter semantics, validation and output contracts with upstream DeepGEMM wherever possible. For changes to upstream-compatible entry points, record the upstream revision and check return dtype, shape and their determining factors, as well as buffer ownership and lifetime. For each deviation, explain the PPU architectural basis, feasibility of alignment, and changes or validation required of callers. Record user-visible differences in API documentation.
- **Supported scope.** Specify input formats, scale, layout, output order, alignment, dimensions and masking. Distinguish allocated capacity, valid row count and expected-work hints for masked inputs. New paths must preserve existing scalar options and output semantics, explicitly reject unsupported combinations and have their support boundaries reviewed.
- **Interface evolution.** If an option changes the meaning, requiredness, validity, alignment or output semantics of other arguments, use a separate entry point and preserve the contract of the existing signature. Keep operator naming consistent across APIs, bindings, C++ runtime and types, generated kernels, filenames and include paths, profiling and tests.

### 2.2 Layering and reuse

- The API layer handles validation and registration. The heuristics layer selects tiles and configurations and calculates resource requirements. The runtime orchestrates execution, and the kernel uses the selected configuration. Share one plan across selection, resource calculation, routing preparation and execution.
- Prefer resolving operator-specific needs in that operator's runtime. Keep dtype-specific configurations separate and place shared parameter types in a common location. Reuse existing copy primitives, schedulers, preprocessing and helpers when they meet semantic and code-generation requirements. Custom primitives must explain the differences and provide generated-code or measurement evidence.
- Keep one implementation of shared computation. Place differences in routing indices, operand loading and fragment lifetime at the relevant locations, using small policies or helpers where appropriate. Avoid duplicating mainloops, adding redundant public wrappers or controlling multiple independent optimizations with one switch. Do not repeat contracts already determined by the operator type in profiling or test workload schemas.
- Validate expensive static properties during preprocessing where possible, preserving existing contracts. Device and stream selection belongs to the caller, and resource checks follow the same convention. Automatic device switching requires repository-wide review. Shared workspaces and internal streams must preserve concurrency safety, execution dependencies and resource lifetimes.

### 2.3 Production dispatch and JIT

- Configuration selection must be deterministic, based on host-known shapes, documented hints, configured compute resources and device capabilities. Buffer capacity, addresses or extra padding that do not change valid work must not change selection. If capacity affects selection, explain the semantic reason and compare adjacent capacities with identical valid inputs.
- Resolve the kernel, tile and schedule before requesting JIT compilation. Production paths compile only the selected configuration. Compiled register counts, stack size and occupancy must not be used to reselect a configuration; the runtime may use occupancy to set the selected kernel's launch grid.
- Keep candidate kernel trials and timing calibration in offline tuning. Production dispatch must avoid device-to-host synchronization or caching measured cost coefficients for this purpose. Tuning tables must coexist with a maintained general path; kernel and heuristic changes must also cover workloads absent from the table.

## 3. Correctness validation

### 3.1 Test scope and results

- **Test methods.** Provide the commands actually executed, test cases or CI links that identify those cases. Include the parameters and environment conditions needed to reproduce them alongside the commands.
- **Test results.** Summarize passes, failures and coverage gaps in relevant paths. Coverage claims must be based on cases actually executed and confirmed to exercise the target paths.
- **Contracts and boundaries.** Add corresponding UTs to checkin when adding or changing APIs. Update relevant tests for behavior changes. Choose a small set of representative cases covering relevant strategies, tails and resource boundaries. For MoE changes, check nonuniform or empty experts, repeated tokens, routing changes and invalid output regions as applicable. Remove redundant cases when implementations are consolidated while retaining each distinct coverage requirement.
- **Numerics and layouts.** Derive reference values from the actual quantized inputs and declared scale semantics. Preserve existing numerical order, rounding and tolerances; any changes require explicit review. Use basis vectors or structured inputs to check permutations and output order after layout changes.
- **Real callers and graph replay.** For preallocated buffers, validate capacity calculation, result writes or copies, and downstream consumption using actual calling patterns. Confirm consistent interpretation of shared data across stages. For graph replay, preserve the captured shapes, supply updated inputs, and verify that all results depending on input contents update correctly.

### 3.2 Checkin, dump/replay and logging

- Integrate new operator types into both the checkin runner and profiling/replay, using one workload schema. Reuse existing helpers and device-capability checks; avoid parallel pytest wrappers or exact-device-name checks that narrow coverage.
- Integrate new APIs with the existing tools through `DgProfParam` and `ProfilingInterface::instrument`. Export cases with `PPU_LIB_SHOW_PARAMS=1` and replay common paths with `tests/run_deep_gemm.py --format`. Record the replay scope and parameters that cannot be dumped in the validation record. See [profiling_interface.cuh](../deep_gemm/include/deep_gemm/common/profiling_interface.cuh) and [run_deep_gemm.py](../tests/run_deep_gemm.py).
- When `show_log` is enabled, new APIs follow existing conventions to report the selected kernel path, tile and applicable resource information.

### 3.3 Compilation and device-side errors

- Rebuild the host extension after changes to `csrc/`. For device-side changes, verify the actual source and configuration used by JIT. For remote validation, also verify the loaded package and synchronized source.
- Compile and execute new JIT paths on each supported backend and configuration. Where applicable, cover HGRTC with precompiled headers both enabled and disabled, and verify that host-only headers do not enter the device-side include graph. At least one tail case must actually exercise the affected code.
- Run each expected device-side failure in a fresh subprocess, capture asynchronous errors at synchronization points and verify a normal worker exit. If platform limitations require `os._exit`, document the reason and have it reviewed separately.

## 4. Performance validation and tradeoffs

### 4.1 Measurement and reporting

- Confirm functional and numerical correctness before measuring on idle devices. Provide baseline and post-change measurements and the amount of change for representative workloads, with reproduction commands. Keep comparison conditions consistent and document conditions affecting reproducibility or interpretation alongside the measurement method.
- Use controlled comparisons to explain each optimization's gain or regression, and report the overall gain, largest regression and affected workloads. Distinguish useful GEMM utilization, actual tensor work issued and profiler counters.
- For tuning-table changes, independently validate the general path with lookup overrides disabled. Compare the general strategy against precisely tuned configurations on representative workloads, report typical and worst-case gaps, and explain whether those gaps are acceptable.

### 4.2 Which strategies should be merged

- Specialization predicates require support from real calling scenarios or representative traces. Synthetic data may be used for boundary validation. Cyclic routing or evenly spaced token IDs in fused-gather tests require independent production evidence; balanced expert loads alone do not justify that assumption.
- Decide which strategies to retain based on measured benefit, coverage and maintenance cost. When performance is similar, prefer general implementations with fewer branches, clear constraints and lower resource requirements. Small regressions resulting from simplification may be submitted for review; report their scope according to section 4.1.
- Each retained implementation must have a validated use case that other implementations do not adequately cover. Explain selection boundaries and additional code and validation costs. If the general path is correct and extra JIT and launch overhead is negligible, adding a runtime, early-out or specialized implementation for a rare shape requires measured benefit or a concrete correctness reason.
- Exploration may use temporary strategies and offline tools. Before submission, consolidate experiments into a small number of strategies with distinct data flows or resource requirements, and remove rejected switches, configurations, helpers, dedicated tests and documentation.

## Open-source references

- FlashInfer's PR template separates test cases from execution conditions, and its review guide lists risks agents should check. [PR template](https://github.com/flashinfer-ai/flashinfer/blob/main/.github/pull_request_template.md) | [Agent review guide](https://github.com/flashinfer-ai/flashinfer/blob/main/docs/code_review_guidance.md)
- vLLM Ascend's operator guide organizes acceptance by functionality, accuracy, performance and implementation; its AI review process records reviewed commits and items awaiting validation. [Triton operator contribution guide](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/contribution/triton_operators.html) | [AI review process](https://docs.vllm.ai/projects/ascend/en/latest/community/ai-review.html#review-rounds)
