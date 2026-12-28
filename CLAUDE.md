# CLAUDE.md

SymForce: symbolic computation and code generation for robotics. This replication covers only
**Caspar** (`symforce/caspar`), which generates CUDA kernels and a GPU nonlinear solver from
symbolic residuals (ICRA 2026 paper).

## Layout
- `symforce/caspar/code_formulation`: expression graph and reordering; `code_generation`: kernels,
  factors, solver, `CasparLibrary`; `memory`: accessors; `source/runtime`, `source/templates`: CUDA
  runtime and Jinja templates (generated `CMakeLists.txt` asks for sm_75 or newer).
- `symforce/caspar/examples`: `bal`, `bal_deployed`, `kernel_example`, `multiple_factors`.
- Tests: `test/symforce_caspar_codegen_test.py`, `test/caspar_*_cuda_test.cc`.

## Docker (replication files)
- Build: `docker build -t osrr/symforce-org__symforce:demo .` (default `CUDA_ARCHS=61`, Pascal;
  `--build-arg CUDA_ARCHS=86` for an RTX 30xx, which compiles the kernels without the fallback).
- Demo: `docker run --rm --init --gpus all osrr/symforce-org__symforce:demo`
- The compiled symengine and cc_sym come from the `symforce==0.12.0` wheel, the Python code from
  this checkout. `docker/build_libs.py` generates and compiles the authors' examples.
- `docker/pascal_labeled_partition.patch`: replaces `cg::labeled_partition` below sm_70 (in the image).
- `docker/bal_common.py` converts BAL files and recomputes the error; `docker/run_bal.py` runs
  Caspar or the Ceres baseline (`docker/bal_ceres.cc`); `docker/check_kernel.py` checks a kernel.
