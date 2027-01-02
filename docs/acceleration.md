# Numerical acceleration

Polystat keeps one Python API across deployment environments. The package does not compile programs on import, execute code from a notebook or connect to a remote computation service. The default `python` policy uses ordinary Python and the existing NumPy, SciPy and pandas stack. Those dependencies can already use native code such as BLAS.

## Choose a policy

```python
import polystat as ps

print(ps.get_config())
print(ps.available_engines(probe_cuda=False))
ps.configure(engine="python")

loss = [0.10, 0.35, 0.35, 0.62]
prediction = [0.18, 0.24, 0.41, 0.56]
exposure = [10., 50., 20., 15.]
with ps.use_engine("auto", validate_results=True, audit_trail=True, n_jobs=2):
    task = ps.somers_d(loss, prediction, weights=exposure, lazy=True)
    value = task.collect()
    print(value, ps.acceleration_log(clear=True))
```

A per-call `engine=` overrides the active policy. `ps.use_engine` restores the previous settings on exit, including when a calculation fails. `ps.configure` changes the defaults for the current Python context until changed again. Independent operating-system threads and worker processes should set their own policy. A deferred call without an explicit engine uses the context active when it is collected. An explicit engine on a deferred task travels with that task. Persisted plans retain already computed results. Clear the cache before comparing two engines.

| Choice | Requirements and behavior |
| --- | --- |
| `python` | Always available with the core dependencies. No Polystat JIT or loadable plugin is required. |
| `auto` | Prefer an available local CPU library for large rank, resampling, permutation or EWMA kernels. Keep NumPy for dense algebra, GBM and one-step updates. CUDA is opt-in. |
| `native` | Search for a compatible C, C++ or Rust library in that order. Fail if none is present. |
| `c` | Portable C11 implementation. |
| `cpp`, `c++` | C++17 implementation with a blocked product and shared C-compatible scalar routines. |
| `rust` | Standard-library Rust implementation through the same ABI. |
| `numba` | Compile typed Python loops on first use with Numba. Specializations stay in process memory. |
| `blas` | Use SciPy DGEMM for eligible dense matrix products. Other operations retain the Python implementation. |
| `cuda`, `gpu` | Execute supported array operations with CuPy on the active NVIDIA CUDA device. Requires a driver, matching runtime and sufficient device memory. |

The default thresholds for considering a native library are 2,048 observations for ranks, 32,768 sampled elements for a batch of bootstrap sums or contrasts, and 8,192 observations for EWMA. If no CPU library is available, automatic ranking considers Numba from 8,192 observations. These heuristics are conservative and hardware dependent. A missing explicit implementation raises `EngineUnavailable` when a relevant kernel is reached. A numerical failure or memory error is propagated. A requested engine does not replace third-party estimators, RNG, optimizers or data loaders.

### Scope

| Numerical operation | Consumers | Main optimization |
| --- | --- | --- |
| Rank statistics | Survival, credit discrimination, paired competition bootstrap and Somers intervals | Fenwick tree on CPU, ordered prefix queries on GPU. Reuse fixed rank order across weight changes. |
| Dense products | Screening, regression, survival, IFRS 9, transition PD, market forecasts, ESG, portfolios, inference and PRIIPs calibration | Route eligible dense products through one operator. Keep label alignment and sparse operations in their native libraries. |
| GBM | Black-Scholes simulation, European, Asian and monitored barrier options | Fused path evolution with fixed Gaussian draws on CPU, cumulative sums on GPU. |
| Log-price increments | Independent autocall valuations | Combine net carry, path-dependent volatility, Brownian increments and compensated jumps. |
| Bootstrap sums | Credit conservatism and PRIIPs scenario resampling | Use bounded batches. Compiled CPU implementations avoid a second sampled matrix. |
| Permutation contrast | Conditional-inference tree binning | Evaluate admissible numeric splits in bounded batches. Reorder categorical groups separately under each permutation. |
| EWMA | Conditional volatility and Wilder smoothing in market indicators | Ordered recurrence on CPU, parallel composition of the affine updates on GPU. |

The numerical kernels operate on float64 values and int64 indices. The public `ps.matmul(left, right)` accepts positional real vectors and matrices, including lists, and promotes them to float64. Internal products preserve the operators of pandas, sparse and custom objects. Higher-dimensional, empty and non-double internal products keep their original semantics. Numerical acceleration does not collect remote Spark partitions or change the execution policy of SQL, DuckDB or Polars. It applies to local computations after any explicit data conversion.

Additional algorithmic improvements include order-preserving sampling of comparable pairs, one-pass risk-set moments for Cox inference, a covariance-based VIF calculation for well-conditioned full-rank designs, grouped shrinkage with vectorized norms and reuse of fixed imputation masks. File access, report generation, estimator fitting and chronological updates still follow their original constraints. Only independent numerical work can be partitioned.

## Local setup

Select the matching optional dependencies from an authorized local directory. Replace the sample path with a directory containing packages compatible with the host Python. Only one CuPy distribution should be installed in an environment.

```bash
python -m pip install --no-index --find-links=/local/wheels "polystat[fast]"
# For CUDA 12 or CUDA 13, choose exactly one matching alternative.
# python -m pip install --no-index --find-links=/local/wheels "polystat[cuda12]"
# python -m pip install --no-index --find-links=/local/wheels "polystat[cuda13]"
```

A portable wheel includes the CPU source files. A user with a local compiler can add native libraries to the active Python environment. For Windows, install the local packaging tools from the `native-build` extra and the MSVC C++ build tools with a Windows SDK. On Unix-like hosts the compiler defaults are `cc` and `c++`. Use `CC` and `CXX` for alternative toolchains. Rust requires a working local `rustc` with its standard library and linker, and uses no Cargo packages.

```bash
python -m polystat.acceleration.build --engine c cpp
# Build Rust separately when the toolchain is installed.
# python -m polystat.acceleration.build --engine rust
python -c "import polystat as ps; print(ps.available_engines(probe_cuda=False))"
```

The default build destination is `<sys.prefix>/polystat-native/<platform>`. Use `--output` for a separate, writable directory. To switch to those binaries, set `POLYSTAT_NATIVE_DIR` to its **absolute** path before starting Python. This override replaces the entire search path. Otherwise bundled libraries take precedence over prefix-local builds. Load only trusted binaries. Restart Python after rebuilding loaded libraries, particularly on Windows. The loader checks the ABI number, signatures and contiguous buffer types. A positive detection does not validate all calculations on the current hardware.

## Platform builds

Build the portable distribution with the native build variables unset. The build front end, setuptools and wheel must already be installed for these offline commands. Use an isolated build tree per release or architecture.

```bash
python -m build --no-isolation --outdir artifacts/engines/portable
```

To bundle native libraries, use setuptools 70.1 or later. Run the following in a shell configured for the target operating system. Select only the installed compilers.

```bash
# Linux, macOS or another supported Unix toolchain
POLYSTAT_BUILD_NATIVE=c,cpp,rust python -m build --no-isolation --wheel --outdir artifacts/engines/native
```

```powershell
# Windows host build
$env:POLYSTAT_BUILD_NATIVE = "c,cpp"
python -m build --no-isolation --wheel --outdir artifacts/engines/native
# With the matching MSVC cross toolchain installed, select one target.
# $env:POLYSTAT_MSVC_TARGET = "x86"
# $env:POLYSTAT_MSVC_TARGET = "arm64"
# python -m build --no-isolation --wheel --outdir artifacts/engines/native
Remove-Item Env:POLYSTAT_BUILD_NATIVE
# Remove-Item Env:POLYSTAT_MSVC_TARGET
```

| Target | Packaging and verification |
| --- | --- |
| Any supported Python 3.10+ host | The `py3-none-any` wheel contains source and no CPU libraries. All core dependencies must be installable on that target. |
| Windows x86 and x64 | Use the matching Python and MSVC tools or select an MSVC cross target. The build checks the DLL machine field before packaging. The Python process must match the binary architecture. |
| Windows ARM and ARM64 | Use an installed MSVC ARM or ARM64 toolchain with the matching target. Check Python, OS and dependency availability first. |
| Linux x86, x86-64, ARM, AArch64 and other CPUs | Compile on the intended architecture with its C runtime. Use separate builds per architecture and libc. A local Linux wheel needs a policy check and suitable repair before public manylinux or musllinux distribution. |
| macOS Intel and Apple Silicon | Build separately for x86-64 and arm64 with the matching Python and deployment target. Use single-architecture builds for Rust. |
| Other operating systems | Start with the portable wheel. Verify compilers, shared-library conventions and numerical dependencies separately. |

Platform wheels carry a platform tag and use a Python-independent C ABI. Never rename a binary wheel to claim a different architecture. Windows cross-target builds apply to C and C++ only. Rust builds use the host Rust target. A GPU is independent of CPU architecture support. Compatibility on one host is not evidence that the whole scientific stack exists on every 32-bit or ARM target.

Inspect the archives before deployment. The local checker reads the wheel metadata, verifies the source inventory, compares common PE, ELF and Mach-O headers with the declared target and computes SHA-256 hashes. It never imports a binary from the archive. Run the numerical tests separately on a host matching the intended CPU, operating system and runtime.

```bash
python scripts/check_acceleration_builds.py artifacts/engines/portable artifacts/engines/native --json artifacts/engines/manifest.json
```

## Validation and performance

`validate_results=True` recomputes each accelerated kernel on the same host inputs. The comparison uses `rtol=1e-10`, `atol=1e-12` and allows matching NaNs for undefined statistics. A mismatch raises an exception. Numerical comparisons are not a statistical validation of the model. In particular, a tiny floating-point difference close to a contractual barrier, a split threshold or a decision cutoff can change a discrete result. Reconcile those decisions independently before relying on them.

`audit_trail=True` retains at most 512 kernel records per context. Fields include the requested and actual implementations, version, host machine, operation size, output shape, number of Polystat workers, seed when available, total elapsed time, Numba compilation time, validation time, maximum absolute difference, completion time and status. No input arrays are logged. Persist records with the analysis for longer runs. Timings include overhead and transfers. A GPU library may initialize or compile on its first call.

`n_jobs` controls independent row blocks of C, C++, Rust or Numba products, resampling, permutation tests and log-price updates from 32,768 input elements. Minus one uses available CPUs, capped at 32 workers and the number of rows. The default is one. BLAS, external estimators and GPU libraries have their own threading models. Ordered recurrences and RNG generation remain sequential where required. Float64, deterministic ordering within the supplied CPU kernels and disabled fast math are the supported settings. Identical seeds do not ensure bitwise equality across processors or libraries.

Run the offline checks on every target, using the same interpreter intended for deployment. The benchmark reports first calls and warm medians separately. The test module automatically includes detected engines. Explicitly requesting each intended engine in the benchmark prevents an absent dependency from being overlooked.

```bash
python examples/acceleration.py
python -m unittest discover -s tests -p test_acceleration.py
python scripts/benchmark_acceleration.py --engines auto blas --size 20000 --repeats 9
# python scripts/benchmark_acceleration.py --engines c cpp rust numba cuda --json results.json
```
