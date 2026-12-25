#ifndef ABACUS_FOLD_RUNTIME_H
#define ABACUS_FOLD_RUNTIME_H

#include <cstddef>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace hamilt
{
namespace FoldHip
{
#if defined(__HIPCC__)
using gpuError_t = hipError_t;
constexpr gpuError_t gpuSuccess = hipSuccess;
constexpr hipMemcpyKind gpuMemcpyHostToDevice = hipMemcpyHostToDevice;
constexpr hipMemcpyKind gpuMemcpyDeviceToHost = hipMemcpyDeviceToHost;
constexpr decltype(&hipFree) gpuFree = &hipFree;
constexpr decltype(&hipGetErrorString) gpuGetErrorString = &hipGetErrorString;
constexpr decltype(&hipGetLastError) gpuGetLastError = &hipGetLastError;
constexpr decltype(&hipMemset) gpuMemset = &hipMemset;
constexpr decltype(&hipMemGetInfo) gpuMemGetInfo = &hipMemGetInfo;
constexpr decltype(&hipMemcpy) gpuMemcpy = &hipMemcpy;
inline gpuError_t gpuMalloc(void** ptr, std::size_t bytes)
{
    return hipMalloc(ptr, bytes);
}
#else
using gpuError_t = cudaError_t;
constexpr gpuError_t gpuSuccess = cudaSuccess;
constexpr cudaMemcpyKind gpuMemcpyHostToDevice = cudaMemcpyHostToDevice;
constexpr cudaMemcpyKind gpuMemcpyDeviceToHost = cudaMemcpyDeviceToHost;
constexpr decltype(&cudaFree) gpuFree = &cudaFree;
constexpr decltype(&cudaGetErrorString) gpuGetErrorString = &cudaGetErrorString;
constexpr decltype(&cudaGetLastError) gpuGetLastError = &cudaGetLastError;
constexpr decltype(&cudaMemset) gpuMemset = &cudaMemset;
constexpr decltype(&cudaMemGetInfo) gpuMemGetInfo = &cudaMemGetInfo;
constexpr decltype(&cudaMemcpy) gpuMemcpy = &cudaMemcpy;
inline gpuError_t gpuMalloc(void** ptr, std::size_t bytes)
{
    return cudaMalloc(ptr, bytes);
}
#endif
}
}
#endif
