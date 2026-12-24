abacus_disable_feature_definitions(__MLALGO)
abacus_disable_feature_definitions(__CUDA)
abacus_disable_feature_definitions(__ROCM)
AddTest(
  TARGET MODULE_RI_dm_mixing_test
  LIBS parameter base device
  SOURCES dm_mixing_test.cpp ../mix_dmk_2d.cpp
)
AddTest(
  TARGET MODULE_RI_ri_cv_io_test
  LIBS base device parameter
  SOURCES ri_cv_io_test.cpp
)
add_executable(MODULE_RI_ewald_tail_utils_test ewald_tail_utils_test.cpp)
install(TARGETS MODULE_RI_ewald_tail_utils_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
add_test(
  NAME MODULE_RI_ewald_tail_utils_test
  COMMAND ./MODULE_RI_ewald_tail_utils_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
add_executable(MODULE_RI_gaussian_abfs_cutoff_test gaussian_abfs_cutoff_test.cpp)
install(TARGETS MODULE_RI_gaussian_abfs_cutoff_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
add_test(
  NAME MODULE_RI_gaussian_abfs_cutoff_test
  COMMAND ./MODULE_RI_gaussian_abfs_cutoff_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
add_executable(MODULE_RI_gaussian_abfs_2d_integrals_test gaussian_abfs_2d_integrals_test.cpp)
install(TARGETS MODULE_RI_gaussian_abfs_2d_integrals_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
add_test(
  NAME MODULE_RI_gaussian_abfs_2d_integrals_test
  COMMAND ./MODULE_RI_gaussian_abfs_2d_integrals_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
add_executable(MODULE_RI_ewald_gaussian_cutoff_test ewald_gaussian_cutoff_test.cpp)
install(TARGETS MODULE_RI_ewald_gaussian_cutoff_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
add_test(
  NAME MODULE_RI_ewald_gaussian_cutoff_test
  COMMAND ./MODULE_RI_ewald_gaussian_cutoff_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
add_executable(
  MODULE_RI_direct_2d_coulomb_test
  direct_2d_coulomb_test.cpp
  ../direct_2d_coulomb.cpp
)
target_include_directories(MODULE_RI_direct_2d_coulomb_test PRIVATE ${CMAKE_SOURCE_DIR}/source)
target_link_libraries(MODULE_RI_direct_2d_coulomb_test PRIVATE base abacus::linalg_libs device parameter)
install(TARGETS MODULE_RI_direct_2d_coulomb_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
add_test(
  NAME MODULE_RI_direct_2d_coulomb_test
  COMMAND ./MODULE_RI_direct_2d_coulomb_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
add_executable(
  MODULE_RI_direct_3d_coulomb_test
  direct_3d_coulomb_test.cpp
  ../direct_2d_coulomb.cpp
)
target_include_directories(MODULE_RI_direct_3d_coulomb_test PRIVATE ${CMAKE_SOURCE_DIR}/source)
target_link_libraries(MODULE_RI_direct_3d_coulomb_test PRIVATE base abacus::linalg_libs device parameter)
install(TARGETS MODULE_RI_direct_3d_coulomb_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
add_test(
  NAME MODULE_RI_direct_3d_coulomb_test
  COMMAND ./MODULE_RI_direct_3d_coulomb_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)
if(ENABLE_MPI)
  add_executable(MODULE_RI_ewald_mpi_distribution_test ewald_mpi_distribution_test.cpp)
  target_link_libraries(MODULE_RI_ewald_mpi_distribution_test PRIVATE MPI::MPI_CXX)
  install(TARGETS MODULE_RI_ewald_mpi_distribution_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
  add_test(
    NAME MODULE_RI_ewald_mpi_distribution_test_parallel
    COMMAND mpirun -np 4 ./MODULE_RI_ewald_mpi_distribution_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )

  add_executable(
    MODULE_RI_direct_coulomb_mpi_test
    direct_coulomb_mpi_test.cpp
    ../direct_2d_coulomb.cpp
  )
  target_include_directories(MODULE_RI_direct_coulomb_mpi_test PRIVATE ${CMAKE_SOURCE_DIR}/source)
  target_link_libraries(MODULE_RI_direct_coulomb_mpi_test PRIVATE base abacus::linalg_libs device parameter)
  install(TARGETS MODULE_RI_direct_coulomb_mpi_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
  add_test(
    NAME MODULE_RI_direct_coulomb_mpi_test_np1
    COMMAND mpirun -np 1 ./MODULE_RI_direct_coulomb_mpi_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  add_test(
    NAME MODULE_RI_direct_coulomb_mpi_test_np2
    COMMAND mpirun -np 2 ./MODULE_RI_direct_coulomb_mpi_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
  add_test(
    NAME MODULE_RI_direct_coulomb_mpi_test_np4
    COMMAND mpirun -np 4 ./MODULE_RI_direct_coulomb_mpi_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  )
endif()

add_executable(MODULE_RI_exx_abfs_ctor_orbs_test exx_abfs_ctor_orbs_test.cpp)
target_include_directories(MODULE_RI_exx_abfs_ctor_orbs_test PRIVATE ${CMAKE_SOURCE_DIR})
install(TARGETS MODULE_RI_exx_abfs_ctor_orbs_test DESTINATION ${CMAKE_BINARY_DIR}/tests)
add_test(
  NAME MODULE_RI_exx_abfs_ctor_orbs_test
  COMMAND ./MODULE_RI_exx_abfs_ctor_orbs_test
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

add_executable(MODULE_RI_exx_k2r_test test_exx_k2r.cpp ../exx_k2r.cpp)
target_link_libraries(MODULE_RI_exx_k2r_test PRIVATE abacus_linalg_libs)
add_test(NAME MODULE_RI_exx_k2r_test COMMAND MODULE_RI_exx_k2r_test)

AddTest(
  TARGET MODULE_RI_exx_afm_spin_flip
  LIBS base parameter device
  SOURCES test_exx_afm_spin_flip.cpp ../exx_lri_detail.cpp
)
# The test calls the block helpers of exx_lri.hpp only; drop the integral assembly.
target_compile_options(MODULE_RI_exx_afm_spin_flip PRIVATE -ffunction-sections -fdata-sections)
target_link_options(MODULE_RI_exx_afm_spin_flip PRIVATE -Wl,--gc-sections)

if(ENABLE_GDLA)
  add_executable(MODULE_RI_gdla_exchange_test test_gdla_exchange.cpp ../gdla_exchange.cpp)
  target_link_libraries(MODULE_RI_gdla_exchange_test PRIVATE base device gdla::gdla abacus::link_libs)
  add_test(NAME MODULE_RI_gdla_exchange_test COMMAND MODULE_RI_gdla_exchange_test)
endif()

add_executable(test_ri_radial_batch test_ri_radial_batch.cpp)
add_test(NAME MODULE_RI_radial_batch COMMAND test_ri_radial_batch)
