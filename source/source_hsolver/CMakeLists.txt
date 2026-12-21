list(APPEND objects
    diag_const_nums.cpp
    diago_cg.cpp
    diago_david.cpp
    diago_dav_subspace.cpp
    diago_bpcg.cpp
    para_lin_tf.cpp
    hsolver_pw.cpp
    hsolver_pw_tddft.cpp
    hsolver_lcaopw.cpp
    diago_iter_assist.cpp
    hsolver.cpp
    diago_pxxxgvx.cpp
    diag_hs_para.cpp
    diago_params.cpp
    linear_bicgstab.cpp
    linear_cgs.cpp
    linear_workspace.cpp
    hsolver_linear.cpp
)

if(ENABLE_LCAO)
  if (ENABLE_MPI)
    list(APPEND objects
        hsolver_lcao.cpp
        diago_scalapack.cpp
        parallel_k2d.cpp
        diago_lapack.cpp
    )
  else ()
    list(APPEND objects
        hsolver_lcao.cpp
        diago_lapack.cpp
    )
  endif ()
  if (ENABLE_ELPA)
    list(APPEND objects
        diago_elpa.cpp
        diago_elpa_native.cpp
    )
  endif ()

  if(USE_CUDA)
      set(cuda_objects
          ./kernels/hegvd_op.cpp
          ./kernels/cuda/diag_cusolver.cu
          diago_cusolver.cpp
          diago_cusolver.h
      )
      if(ENABLE_CUSOLVERMP)
        list(APPEND cuda_objects
            ./kernels/cuda/diag_cusolvermp.cu
            diago_cusolvermp.cpp
            diago_cusolvermp.h
        )
      endif()
    add_library(
        diag_cusolver
        OBJECT
        ${cuda_objects}
    )
    if(ENABLE_COVERAGE)
      add_coverage(diag_cusolver)
    endif()
  endif()

  if(ENABLE_PEXSI)
  list(APPEND objects
      diago_pexsi.cpp
    )
    add_subdirectory(module_pexsi)
  endif()

endif()

add_library(
    hsolver
    OBJECT
    ${objects}
)

if(ENABLE_ROCSOLVER_K_BATCH OR ENABLE_DDLA_K_BATCH)
  target_sources(hsolver PRIVATE k_batch.cpp k_batch_check.cpp)
endif()
if(ENABLE_DDLA_K_BATCH)
  target_sources(hsolver PRIVATE k_batch_ddla.cpp)
  target_compile_definitions(hsolver PRIVATE ABACUS_DDLA_K_BATCH)
  if(BUILD_TESTING)
    add_executable(test_k_batch_ddla test/test_k_batch_ddla.cpp
                                     k_batch_ddla.cpp k_batch_check.cpp)
    target_link_libraries(test_k_batch_ddla PRIVATE base device container
                                                    ddla::ddla)
    add_test(NAME MODULE_HSOLVER_k_batch_ddla COMMAND test_k_batch_ddla)
    set_tests_properties(MODULE_HSOLVER_k_batch_ddla PROPERTIES LABELS gpu)
  endif()
endif()
if(ENABLE_ROCSOLVER_K_BATCH)
  target_compile_definitions(hsolver PRIVATE ABACUS_ROCSOLVER_K_BATCH)
  target_link_libraries(hsolver PRIVATE roc::rocsolver roc::rocblas)
endif()

if(ENABLE_DDLA)
  target_sources(hsolver PRIVATE diago_ddla.cpp)
  target_link_libraries(hsolver PRIVATE ddla::ddla)
  if(BUILD_TESTING)
    AddTest(TARGET MODULE_HSOLVER_diago_ddla
      LIBS parameter base device container psi ddla::ddla
      SOURCES test/test_diago_ddla.cpp diago_ddla.cpp diago_lapack.cpp)
  endif()
endif()

if(ENABLE_COVERAGE)
  add_coverage(hsolver)
endif()

if(ENABLE_ELPA)
  add_subdirectory(module_genelpa)
endif()

if(BUILD_TESTING)
  add_subdirectory(test)
  if(ENABLE_MPI)
    add_subdirectory(kernels/test)
  endif()
  message(STATUS "Building tests")
endif()
