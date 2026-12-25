abacus_disable_feature_definitions(__MPI)
abacus_disable_feature_definitions(__CUDA)
abacus_disable_feature_definitions(__UT_USE_CUDA)
abacus_disable_feature_definitions(__UT_USE_ROCM)
abacus_disable_feature_definitions(__ROCM)

if(ENABLE_LCAO)

if(USE_ROCM)
  add_executable(test_gint_hip test_gint_hip.cpp)
  target_link_libraries(test_gint_hip PRIVATE device_rocm hip::host roc::hipblas)
  add_test(NAME MODULE_LCAO_gint_hip COMMAND test_gint_hip)
endif()

AddTest(
  TARGET MODULE_LCAO_gint_grid_partition
  LIBS base device
  SOURCES test_grid_partition.cpp ../grid_partition.cpp)

if(ENABLE_MPI)
  AddTest(
    TARGET MODULE_LCAO_gint_grid_redistribution
    LIBS parameter base device MPI::MPI_CXX
    SOURCES test_grid_redistribution.cpp ../grid_redistribution.cpp
            ../grid_partition.cpp)
  # This directory turns __MPI off, but these two tests share communicators with the base library.
  target_compile_definitions(MODULE_LCAO_gint_grid_redistribution PRIVATE __MPI)
  add_test(
    NAME MODULE_LCAO_gint_grid_redistribution_np4
    COMMAND mpirun -np 4
            "$<TARGET_FILE:MODULE_LCAO_gint_grid_redistribution>")

  AddTest(
    TARGET MODULE_LCAO_gint_divide_info
    LIBS parameter base device MPI::MPI_CXX
    SOURCES test_divide_info.cpp
            ../divide_info.cpp
            ../grid_redistribution.cpp
            ../grid_partition.cpp
            ../localcell_info.cpp
            ../unitcell_info.cpp
            ../biggrid_info.cpp)
  target_compile_definitions(MODULE_LCAO_gint_divide_info PRIVATE __MPI)
  add_test(NAME MODULE_LCAO_gint_divide_info_np4
           COMMAND mpirun -np 4 "$<TARGET_FILE:MODULE_LCAO_gint_divide_info>")
endif()

AddTest(
  TARGET MODULE_LCAO_gint_common_test
  LIBS parameter psi base device
  SOURCES test_gint_common.cpp
    tmp_mocks.cpp
    ../gint_common.cpp
    ../../../source_hamilt/module_hcontainer/base_matrix.cpp
    ../../../source_hamilt/module_hcontainer/hcontainer.cpp
    ../../../source_hamilt/module_hcontainer/atom_pair.cpp
    ../../../source_basis/module_ao/parallel_orbitals.cpp
)

AddTest(
  TARGET MODULE_LCAO_gint_precision_test
  LIBS parameter base device
  SOURCES test_gint_precision.cpp
    tmp_mocks.cpp
)

AddTest(
  TARGET MODULE_LCAO_gint_prec_ctrl_test
  LIBS parameter base device
  SOURCES test_gint_prec_ctrl.cpp
    ../gint_prec_ctrl.cpp
)

endif()
