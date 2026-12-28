# Caspar (symforce/caspar): CUDA kernels and GPU solver generated from SymForce expressions.
# Build:  docker build -t osrr/symforce-org__symforce:demo .
# Run:    docker run --rm --init --gpus all osrr/symforce-org__symforce:demo
# The demo runs the authors' Caspar tests, the kernel example (checked against numpy) and bundle
# adjustment on BAL Trafalgar-257 (small download). Other problems and the Ceres baseline:
# see docker/run_bal.py and docker/bal_common.py.
# CUDA_ARCHS=61 (Pascal, with PTX for newer GPUs); use e.g. 86 for an RTX 30xx,
# which compiles the authors' kernels without the Pascal fallback of docker/*.patch.
FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04 AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake curl git python3-dev python3-pip \
      cuda-nvcc-12-2 cuda-cccl-12-2 cuda-cudart-dev-12-2 libeigen3-dev libgoogle-glog-dev \
    && rm -rf /var/lib/apt/lists/*
ENV PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc

# Baseline: Ceres with CUDA_SPARSE (CGNR on the GPU)
FROM base AS ceres
RUN apt-get update && apt-get install -y --no-install-recommends \
      libcublas-dev-12-2=12.2.1.16-1 libcusolver-dev-12-2=11.5.2.141-1 \
      libcusparse-dev-12-2=12.1.1.53-1 \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 -b 2.2.0 https://github.com/ceres-solver/ceres-solver.git /src/ceres \
    && cmake -S /src/ceres -B /src/build -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON \
      -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
      -DSUITESPARSE=OFF -DLAPACK=OFF -DCMAKE_INSTALL_PREFIX=/opt/ceres \
    && cmake --build /src/build -j2 --target install
COPY docker/bal_ceres.cc /src/bal/
COPY docker/ceres_baseline.cmake.txt /src/bal/CMakeLists.txt
RUN cmake -S /src/bal -B /src/bal/build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH=/opt/ceres -DCMAKE_INSTALL_PREFIX=/opt/ceres \
      -DCMAKE_INSTALL_RPATH=/opt/ceres/lib \
    && cmake --build /src/bal/build -j2 --target install

FROM base AS caspar
ARG CUDA_ARCHS=61
# The wheel supplies the compiled symengine and cc_sym; the Python code comes from this checkout.
RUN pip3 install --no-cache-dir symforce==0.12.0 numpy==1.26.4 pybind11==2.13.6 cupy-cuda12x==13.3.0
RUN git clone --depth 1 -b v3.7.1 https://github.com/catchorg/Catch2.git /tmp/catch2 \
    && cmake -S /tmp/catch2 -B /tmp/catch2/build -DBUILD_TESTING=OFF \
    && cmake --build /tmp/catch2/build -j2 --target install && rm -rf /tmp/catch2
COPY symforce /opt/symforce/symforce
COPY test /opt/symforce/test
# cg::labeled_partition does not exist below sm_70; newer architectures keep the original call.
COPY docker/pascal_labeled_partition.patch /opt/docker/
RUN cd /opt/symforce && git apply --verbose /opt/docker/pascal_labeled_partition.patch
ENV PYTHONPATH=/opt/symforce
COPY docker/build_libs.py /opt/docker/
RUN export CMAKE_PREFIX_PATH="$(python3 -m pybind11 --cmakedir)" \
    && ex=/opt/symforce/symforce/caspar/examples \
    && python3 /opt/docker/build_libs.py $ex/bal_deployed/generate.py /opt/bal/generated "$CUDA_ARCHS" \
    && python3 /opt/docker/build_libs.py $ex/kernel_example/gen_and_run.py /opt/kernel/generated "$CUDA_ARCHS"
COPY docker/cuda_tests.cmake.txt /opt/tests_src/CMakeLists.txt
RUN cmake -S /opt/tests_src -B /opt/caspar_tests -DCMAKE_BUILD_TYPE=Release \
      -DSYMFORCE_DIR=/opt/symforce -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    && cmake --build /opt/caspar_tests -j2

FROM caspar
COPY --from=ceres /opt/ceres /opt/ceres
ENV PATH=/opt/ceres/bin:$PATH
COPY docker/ /opt/docker/
RUN useradd -m demo && chown -R demo /opt/symforce
COPY .clang-format /opt/symforce/
USER demo
CMD ["bash", "/opt/docker/run_demo.sh"]
