NVCC ?= nvcc
BLOCK_SIZE ?= 128
NVCCFLAGS ?= -O2 -std=c++17 -lineinfo
# Keep the numerical contract and ptxas diagnostics even when NVCCFLAGS is overridden.
CUDA_REQUIRED_FLAGS = --fmad=false -Xptxas=-v
BLOCK_FLAG = -DTAM_BLOQUE=$(BLOCK_SIZE)

CUDA_DIR = cuda
COMMON_HEADERS = $(CUDA_DIR)/octree_cuda.cuh $(CUDA_DIR)/barnes_hut_cuda.cuh $(CUDA_DIR)/integrador_cuda.cuh
BINARIES = validar_cuda octree_cuda barnes_hut_cuda integrador_cuda benchmark_cuda

.PHONY: all test test-validar test-octree test-barnes-hut test-integrador test-benchmark clean sanitize

all: $(BINARIES)

validar_cuda: $(CUDA_DIR)/validar_cuda.cu $(COMMON_HEADERS)
	$(NVCC) $(NVCCFLAGS) $(CUDA_REQUIRED_FLAGS) $(BLOCK_FLAG) $< -o $@

octree_cuda: $(CUDA_DIR)/octree_cuda.cu $(CUDA_DIR)/octree_cuda.cuh
	$(NVCC) $(NVCCFLAGS) $(CUDA_REQUIRED_FLAGS) $(BLOCK_FLAG) $< -o $@

barnes_hut_cuda: $(CUDA_DIR)/barnes_hut_cuda.cu $(CUDA_DIR)/barnes_hut_cuda.cuh $(CUDA_DIR)/octree_cuda.cuh
	$(NVCC) $(NVCCFLAGS) $(CUDA_REQUIRED_FLAGS) $(BLOCK_FLAG) $< -o $@

integrador_cuda: $(CUDA_DIR)/integrador_cuda.cu $(COMMON_HEADERS)
	$(NVCC) $(NVCCFLAGS) $(CUDA_REQUIRED_FLAGS) $(BLOCK_FLAG) $< -o $@

benchmark_cuda: $(CUDA_DIR)/benchmark_cuda.cu $(COMMON_HEADERS)
	$(NVCC) $(NVCCFLAGS) $(CUDA_REQUIRED_FLAGS) $(BLOCK_FLAG) $< -o $@

test: all
	./validar_cuda 2000 10 0.5
	./octree_cuda
	./barnes_hut_cuda
	./integrador_cuda

test-validar: validar_cuda
	./validar_cuda 2000 10 0.5

test-octree: octree_cuda
	./octree_cuda

test-barnes-hut: barnes_hut_cuda
	./barnes_hut_cuda

test-integrador: integrador_cuda
	./integrador_cuda

test-benchmark: benchmark_cuda
	./benchmark_cuda 2000 10 0.5 10

sanitize: validar_cuda
	compute-sanitizer --error-exitcode 99 --tool memcheck ./validar_cuda 20000 10 0.5

clean:
	rm -f $(BINARIES)
