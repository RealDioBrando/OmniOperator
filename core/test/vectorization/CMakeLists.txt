aux_source_directory(${CMAKE_CURRENT_LIST_DIR} VECTORIZATION__TESTS_LIST)
list(REMOVE_ITEM VECTORIZATION__TESTS_LIST
    ${CMAKE_CURRENT_LIST_DIR}/Md5SubOpRuntimeSmoke.cpp)
set(VECTORIZATION_TEST_TARGET vectorizationTest)
add_library(${VECTORIZATION_TEST_TARGET} ${VECTORIZATION__TESTS_LIST})

# dependent library
target_link_libraries(${VECTORIZATION_TEST_TARGET} vectorization memory util type ${OMNI_OPERATOR_SO} ${OMNI_VECTOR_SO})
if(OMNI_SUBOP_ENABLED)
    target_link_libraries(${VECTORIZATION_TEST_TARGET} omni_subop::omni_subop)
endif()
target_include_directories(${VECTORIZATION_TEST_TARGET} PUBLIC ${SOURCE_ROOT}/test)
target_include_directories(${VECTORIZATION_TEST_TARGET} PUBLIC ${SOURCE_ROOT}/src/util)

if(OMNI_BUILD_MD5_SUBOP_SMOKE)
    if(NOT OMNI_SUBOP_ENABLED)
        message(FATAL_ERROR "MD5 SubOp runtime smoke requires OMNI_SUBOP_ENABLED=ON")
    endif()
    target_compile_definitions(vectorization PUBLIC OMNI_SUBOP_TEST_INJECTION=1)
    add_executable(
        Md5SubOpRuntimeSmoke
        ${CMAKE_CURRENT_SOURCE_DIR}/Md5SubOpRuntimeSmoke.cpp
        ${SOURCE_ROOT}/src/operator/aggregation/container_vector.cpp
        ${SOURCE_ROOT}/src/vectorization/Status.cpp)
    target_link_libraries(
        Md5SubOpRuntimeSmoke
        PRIVATE vectorization memory util type ${OMNI_CODEGEN_SO} ${OMNI_VECTOR_SO})
    target_include_directories(
        Md5SubOpRuntimeSmoke
        PRIVATE ${SOURCE_ROOT}/src ${SOURCE_ROOT}/test)
    target_link_libraries(
        Md5SubOpRuntimeSmoke
        PRIVATE omni_subop::omni_subop)
endif()
