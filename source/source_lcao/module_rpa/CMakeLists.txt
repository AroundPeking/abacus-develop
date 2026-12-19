if(NOT ENABLE_LIBRI)
  return()
endif()

add_library(rpa OBJECT
  rpa_abfs_preorthogonalization.cpp
  rpa_overlap.cpp
  rpa_overlap_solver.cpp
  rpa_overlap_writer.cpp
)
target_include_directories(rpa
  PRIVATE
    ${ABACUS_SOURCE_DIR}
    ${ABACUS_SOURCE_DIR}/source_lcao/module_ri
    ${ABACUS_SOURCE_DIR}/source_lcao/module_rpa
    ${ABACUS_SOURCE_DIR}/source_lcao/module_rpa/module_librpa_io
)
target_link_libraries(rpa PRIVATE ri)
if(ENABLE_ELPA)
  target_include_directories(rpa PRIVATE ${ELPA_INCLUDE_DIR})
  target_link_libraries(rpa PRIVATE ELPA::ELPA)
endif()
if(ENABLE_DDLA)
  target_link_libraries(rpa PRIVATE ddla::ddla)
endif()
if(USE_ROCM)
  find_package(hip REQUIRED CONFIG)
  target_link_libraries(rpa PRIVATE hip::host)
endif()
if(ENABLE_RPA_ELPA_GPU)
  # Keep HIP host headers and compiler flags local to the projection backend.
  find_package(hip REQUIRED CONFIG)
  find_package(hipblas REQUIRED CONFIG)
  target_sources(rpa PRIVATE rpa_gamma_elpa.cpp)
  target_link_libraries(rpa PRIVATE hip::host roc::hipblas ELPA::ELPA)
endif()

add_subdirectory(module_delta_st)
add_subdirectory(module_librpa_io)

if(BUILD_TESTING AND ENABLE_MPI)
  add_subdirectory(test)
endif()

if(ENABLE_COVERAGE)
  add_coverage(rpa)
endif()
