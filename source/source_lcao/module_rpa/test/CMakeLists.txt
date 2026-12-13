abacus_disable_feature_definitions(__MLALGO)
abacus_disable_feature_definitions(__CUDA)
abacus_disable_feature_definitions(__ROCM)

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
          ../../../source_base/test/mpi_test_main.cpp
          ../rpa_overlap.cpp
          ../../module_ri/abfs_construct_pca.cpp
)
# Only the production tensor eigensolver is needed from the PCA translation unit.
if(APPLE)
  target_link_options(MODULE_RPA_overlap_test PRIVATE -Wl,-dead_strip)
elseif(UNIX)
  target_compile_options(MODULE_RPA_overlap_test PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(MODULE_RPA_overlap_test PRIVATE -Wl,--gc-sections)
endif()

add_test(NAME MODULE_RPA_overlap_mpi
  COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
          $<TARGET_FILE:MODULE_RPA_overlap_test> ${MPIEXEC_POSTFLAGS}
          --gtest_filter=RpaOverlap.RepeatedCoordinatesHaveRankIndependentProjection:RpaOverlap.AgreesOnLocalErrorsBeforeReducingBlocks)
set_tests_properties(MODULE_RPA_overlap_mpi PROPERTIES PROCESSORS 3 TIMEOUT 90)

if(ENABLE_OPENMP)
  add_test(NAME MODULE_RPA_overlap_serialized
    COMMAND $<TARGET_FILE:MODULE_RPA_overlap_test>)
  set_tests_properties(MODULE_RPA_overlap_serialized PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=4;OMP_MAX_ACTIVE_LEVELS=0" TIMEOUT 90)
endif()
