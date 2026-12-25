abacus_disable_feature_definitions(__MLALGO)
abacus_disable_feature_definitions(__CUDA)
abacus_disable_feature_definitions(__ROCM)

if(ENABLE_RPA_ELPA_GPU)
  AddTest(
    TARGET MODULE_RPA_gamma_elpa_test
    LIBS parameter base device MPI::MPI_CXX hip::host roc::hipblas ELPA::ELPA ${math_libs}
    SOURCES test_rpa_gamma_elpa.cpp
            ../rpa_gamma_elpa.cpp
            ../../../source_base/test/mpi_test_main.cpp
  )
endif()

AddTest(
  TARGET MODULE_RPA_rpa_abfs_preorthogonalization_test
  LIBS parameter base ${math_libs} device
  SOURCES rpa_abfs_preorthogonalization_test.cpp
          ../rpa_abfs_preorthogonalization.cpp
          ../../../source_basis/module_ao/orb_atomic_lm.cpp
)

AddTest(
  TARGET MODULE_RPA_overlap_test
  LIBS parameter base ${math_libs} device MPI::MPI_CXX
  SOURCES test_rpa_overlap.cpp
          test_rpa_overlap_writer.cpp
          ../../../source_base/test/mpi_test_main.cpp
          ../rpa_overlap.cpp
          ../rpa_overlap_solver.cpp
          ../rpa_overlap_writer.cpp
          ../../module_ri/abfs_construct_pca.cpp
)
if(ENABLE_ELPA)
  target_link_libraries(MODULE_RPA_overlap_test PRIVATE ELPA::ELPA)
endif()
if(ENABLE_DDLA)
  target_link_libraries(MODULE_RPA_overlap_test PRIVATE ddla::ddla)
endif()
# Only the production tensor eigensolver is needed from the PCA translation unit.
if(APPLE)
  target_link_options(MODULE_RPA_overlap_test PRIVATE -Wl,-dead_strip)
elseif(UNIX)
  target_compile_options(MODULE_RPA_overlap_test PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(MODULE_RPA_overlap_test PRIVATE -Wl,--gc-sections)
endif()

# CTest can run different rank counts concurrently. Keep output shards separate.
# Seven process columns are more than the 64-wide blocks of the 259-row matrix.
foreach(ranks IN ITEMS 2 3 4 7)
  set(name MODULE_RPA_overlap_mpi_${ranks})
  if(ranks EQUAL 3)
    set(name MODULE_RPA_overlap_mpi)
  endif()
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${name}")
  add_test(NAME ${name}
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:MODULE_RPA_overlap_test> ${MPIEXEC_POSTFLAGS}
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${name}")
  set_tests_properties(${name} PROPERTIES PROCESSORS ${ranks} TIMEOUT 90)
endforeach()

if(ENABLE_OPENMP)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/serialized")
  add_test(NAME MODULE_RPA_overlap_serialized
    COMMAND $<TARGET_FILE:MODULE_RPA_overlap_test>
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/serialized")
  # Threaded BLAS-3 calls can wait for a team that is never started here.
  set_tests_properties(MODULE_RPA_overlap_serialized PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=4;OMP_MAX_ACTIVE_LEVELS=0;GTEST_FILTER=-*DistributedGamma*" TIMEOUT 90)
endif()
