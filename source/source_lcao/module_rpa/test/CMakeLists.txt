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
