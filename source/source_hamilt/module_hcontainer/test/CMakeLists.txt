
if(ENABLE_LCAO)
AddTest(
  TARGET MODULE_LCAO_hcontainer_test
  LIBS parameter psi base device
  SOURCES test_hcontainer.cpp ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp  
  ../../../source_basis/module_ao/parallel_orbitals.cpp tmp_mocks.cpp
)

AddTest(
  TARGET MODULE_LCAO_hcontainer_complex_test
  LIBS parameter psi base device
  SOURCES test_hcontainer_complex.cpp ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp  
  ../../../source_basis/module_ao/parallel_orbitals.cpp tmp_mocks.cpp
)

AddTest(
  TARGET MODULE_LCAO_hcontainer_cost_test
  LIBS parameter psi base device
  SOURCES test_hcontainer_time.cpp ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp  
  ../../../source_basis/module_ao/parallel_orbitals.cpp tmp_mocks.cpp
)

AddTest(
  TARGET MODULE_LCAO_hcontainer_folding_test
  LIBS parameter psi base device
  SOURCES test_func_folding.cpp ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp  
  ../func_folding.cpp ../../../source_basis/module_ao/parallel_orbitals.cpp tmp_mocks.cpp
)

AddTest(
  TARGET MODULE_LCAO_hcontainer_transfer_test
  LIBS parameter psi base device
  SOURCES test_transfer.cpp ../func_transfer.cpp ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp  
  ../transfer.cpp ../../../source_basis/module_ao/parallel_orbitals.cpp tmp_mocks.cpp
)

install(FILES parallel_hcontainer_tests.sh DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
find_program(BASH bash)
add_test(NAME MODULE_LCAO_hcontainer_para_test
      COMMAND ${BASH} parallel_hcontainer_tests.sh
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

AddTest(
  TARGET MODULE_LCAO_hcontainer_output_test
  LIBS parameter base device
  SOURCES test_hcontainer_output.cpp
    tmp_mocks.cpp
    ../output_hcontainer.cpp
    ../base_matrix.cpp
    ../hcontainer.cpp
    ../atom_pair.cpp
    ../../../source_basis/module_ao/parallel_orbitals.cpp
)

install(DIRECTORY support DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

AddTest(
  TARGET MODULE_LCAO_hcontainer_add_value_test
  LIBS parameter ${math_libs} psi base device
  SOURCES test_add_value.cpp ../base_matrix.cpp ../hcontainer.cpp ../atom_pair.cpp
  ../../../source_basis/module_ao/parallel_orbitals.cpp tmp_mocks.cpp
)

endif() 

if(USE_ROCM AND ENABLE_LCAO)
  add_executable(test_density_fold_hip test_density_fold_hip.cpp)
  target_link_libraries(test_density_fold_hip PRIVATE device_rocm hip::host)
  add_test(NAME MODULE_LCAO_density_fold_hip COMMAND test_density_fold_hip)
endif()

if(USE_CUDA AND ENABLE_LCAO)
  add_executable(test_density_fold_cuda test_density_fold_hip.cpp
                                        ../kernel/fold_hip.hip.cu)
  target_link_libraries(test_density_fold_cuda PRIVATE CUDA::cudart)
  add_test(NAME MODULE_LCAO_density_fold_cuda COMMAND test_density_fold_cuda)
  set_tests_properties(MODULE_LCAO_density_fold_cuda PROPERTIES LABELS gpu)
endif()
