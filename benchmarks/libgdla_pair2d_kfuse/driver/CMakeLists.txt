cmake_minimum_required(VERSION 3.18)
project(gdla_replay LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(GDLA_ROOT "" CACHE PATH "LibGDLA source root")
set(GDLA_LIB "" CACHE FILEPATH "libgdla.a from the LibGDLA build tree")
set(LIBRI_INCLUDE_DIR "" CACHE PATH "LibRI include dir providing RI/global/Tensor.h")
set(CEREAL_INCLUDE_DIR "" CACHE PATH "cereal include dir")

find_package(MPI REQUIRED COMPONENTS CXX)
find_package(LibDDLA CONFIG REQUIRED)
find_package(BLAS REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_executable(gdla_replay gdla_replay.cpp)
target_compile_definitions(gdla_replay PRIVATE GDLA_HAS_ATOM_PAIR_KERNELS=1)
target_include_directories(gdla_replay PRIVATE
    "${GDLA_ROOT}/include"
    "${LIBRI_INCLUDE_DIR}"
    "${CEREAL_INCLUDE_DIR}")
target_link_libraries(gdla_replay PRIVATE
    "${GDLA_LIB}"
    BLAS::BLAS
    ddla::ddla
    MPI::MPI_CXX
    OpenMP::OpenMP_CXX)
