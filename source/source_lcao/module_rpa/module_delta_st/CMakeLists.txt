set(DELTA_ST_OBJECTS
  sternheimer_abacus_dft_reference.cpp
  sternheimer_abacus_dft_zero_order.cpp
  sternheimer_abacus_fd_adapter.cpp
  sternheimer_abacus_fd_bindings.cpp
  sternheimer_abacus_fd_nonlocal.cpp
  sternheimer_abacus_fd_smoke.cpp
  sternheimer_abacus_st_smoke.cpp
  sternheimer_abfs_perturbation.cpp
  sternheimer_abfs_strict2d.cpp
  sternheimer_channel_resources.cpp
  sternheimer_chi0_mpi.cpp
  sternheimer_coulomb_whitening.cpp
  sternheimer_delta.cpp
  sternheimer_dft_zero_order.cpp
  sternheimer_fd_hamiltonian.cpp
  sternheimer_fd_nonlocal_projector.cpp
  sternheimer_fd_preconditioner.cpp
  sternheimer_fd_projector_sampler.cpp
  sternheimer_fd_solver.cpp
  sternheimer_fe_basis.cpp
  sternheimer_fe_mesh.cpp
  sternheimer_fe_assembly.cpp
  sternheimer_fe_transfer.cpp
  sternheimer_fe_hamiltonian.cpp
  sternheimer_fe_delta.cpp
  sternheimer_fe_chi0.cpp
  sternheimer_fe_gw.cpp
  sternheimer_fe_molecular_driver.cpp
  sternheimer_fe_abacus_nonlocal.cpp
  sternheimer_galerkin_audit.cpp
  sternheimer_galerkin_operator.cpp
  sternheimer_grid_diagnostics.cpp
  sternheimer_grid_transfer.cpp
  sternheimer_kq.cpp
  sternheimer_periodic_solver.cpp
  sternheimer_response_grid.cpp
  sternheimer_rpa.cpp
  sternheimer_runtime_options.cpp
  sternheimer_siab_memory.cpp
  sternheimer_siab_mpi.cpp
  sternheimer_siab_overlap.cpp
  sternheimer_siab_provenance.cpp
  sternheimer_siab_writer.cpp
  sternheimer_supercell_perturbation.cpp
  sternheimer_supercell_sector.cpp
  sternheimer_wavefunction_diagnostic.cpp
  sternheimer_weak_augmented.cpp
  sternheimer_weak_grid.cpp
  sternheimer_weak_preconditioner.cpp
  sternheimer_weak_q_reference.cpp
)

if(ENABLE_GREENX_MINIMAX)
  list(APPEND DELTA_ST_OBJECTS greenx_minimax_adapter.f90)
endif()

add_library(delta_st OBJECT ${DELTA_ST_OBJECTS})
target_include_directories(delta_st
  PRIVATE
    ${ABACUS_SOURCE_DIR}
    ${ABACUS_SOURCE_DIR}/source_lcao/module_ri
    ${ABACUS_SOURCE_DIR}/source_lcao/module_rpa
    ${ABACUS_SOURCE_DIR}/source_lcao/module_rpa/module_delta_st
    ${ABACUS_SOURCE_DIR}/source_lcao/module_rpa/module_librpa_io
)
target_link_libraries(delta_st PRIVATE ri rpa)

if(ENABLE_GREENX_MINIMAX)
  target_compile_definitions(delta_st PRIVATE __GREENX_MINIMAX)
  target_link_libraries(delta_st PRIVATE GreenX::MiniMax)
endif()

if(ENABLE_DELTA_ST_HIP)
  if(NOT DEFINED ROCM_PATH OR "${ROCM_PATH}" STREQUAL "")
    if(DEFINED ENV{ROCM_PATH})
      set(ROCM_PATH "$ENV{ROCM_PATH}")
    else()
      set(ROCM_PATH "/opt/rocm")
    endif()
  endif()
  find_program(DELTA_ST_HIPCC hipcc HINTS "${ROCM_PATH}/bin" REQUIRED)
  find_library(DELTA_ST_AMDHIP64_LIB amdhip64 HINTS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64" REQUIRED)
  find_library(DELTA_ST_HIPBLAS_LIB hipblas HINTS "${ROCM_PATH}/lib" "${ROCM_PATH}/lib64" REQUIRED)
  set(_delta_st_hip_src "${CMAKE_CURRENT_SOURCE_DIR}/sternheimer_fe_hip.hip")
  set(_delta_st_hip_obj "${CMAKE_CURRENT_BINARY_DIR}/sternheimer_fe_hip.hip.o")
  set(_delta_st_hip_extra_flags "")
  if(NOT "${DELTA_ST_HIP_FLAGS}" STREQUAL "")
    separate_arguments(_delta_st_hip_extra_flags UNIX_COMMAND "${DELTA_ST_HIP_FLAGS}")
  endif()
  add_custom_command(
    OUTPUT "${_delta_st_hip_obj}"
    COMMAND "${DELTA_ST_HIPCC}"
      -x hip -O3 -std=c++17 -fPIC
      "--offload-arch=${DELTA_ST_HIP_ARCH}"
      -D__HIP_PLATFORM_AMD__
      ${_delta_st_hip_extra_flags}
      -I "${ABACUS_SOURCE_DIR}"
      -I "${ABACUS_SOURCE_DIR}/source_lcao/module_rpa/module_delta_st"
      -c "${_delta_st_hip_src}"
      -o "${_delta_st_hip_obj}"
    DEPENDS
      "${_delta_st_hip_src}"
      "${CMAKE_CURRENT_SOURCE_DIR}/sternheimer_fe_hip.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/sternheimer_fe_delta.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/sternheimer_fe_hamiltonian.h"
    COMMENT "Compiling FE Delta-Sternheimer HIP kernel (arch=${DELTA_ST_HIP_ARCH})"
    VERBATIM
  )
  add_library(delta_st_hip STATIC "${_delta_st_hip_obj}")
  set_target_properties(delta_st_hip PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(delta_st_hip INTERFACE
    "${DELTA_ST_HIPBLAS_LIB}"
    "${DELTA_ST_AMDHIP64_LIB}"
    "-Wl,-rpath,${ROCM_PATH}/lib"
    "-Wl,--allow-shlib-undefined"
  )
  target_compile_definitions(delta_st PRIVATE __DELTA_ST_HIP)
  target_link_libraries(delta_st PRIVATE delta_st_hip)
endif()

if(ENABLE_COVERAGE)
  add_coverage(delta_st)
endif()

if(BUILD_TESTING AND ENABLE_MPI)
  add_subdirectory(test)
endif()
