aux_source_directory(${CMAKE_CURRENT_LIST_DIR} OP_TESTS_LIST)

# test of aggregator will spend too much time especially link stage
SET(ENABLE_AGG_TEST ON)
if(ENABLE_AGG_TEST)
aux_source_directory(${CMAKE_CURRENT_LIST_DIR}/aggregator OP_AGG_TEST_TARGET)
endif()

set(OP_TEST_TARGET optest)
add_library(${OP_TEST_TARGET} ${OP_TESTS_LIST} ${OP_AGG_TEST_TARGET})

# dependent library
target_link_libraries(${OP_TEST_TARGET} memory type ${OMNI_CODEGEN_SO} ${OMNI_OPERATOR_SO} ${OMNI_VECTOR_SO})
target_include_directories(${OP_TEST_TARGET} PRIVATE ${SOURCE_ROOT}/src/util ${SOURCE_ROOT}/src/operator/algorithm ${SOURCE_ROOT}/test)
if(OMNI_SUBOP_ENABLED)
    target_include_directories(${OP_TEST_TARGET} PRIVATE ${OMNI_SUBOP_ROOT}/include)
endif()

if(OMNI_SUBOP_ENABLED)
    add_executable(omni_subop_v3_test
        ${CMAKE_CURRENT_LIST_DIR}/aggregator/omni_subop_aggregate_v3_test.cpp)
    target_link_libraries(omni_subop_v3_test
        ${GTEST_BOTH_LIBRARIES}
        memory type ${OMNI_CODEGEN_SO} ${OMNI_OPERATOR_SO} ${OMNI_VECTOR_SO}
        gtest_main gtest gmock pthread stdc++ dl LLVM-15)
    target_include_directories(omni_subop_v3_test PRIVATE
        ${SOURCE_ROOT}/src/util
        ${SOURCE_ROOT}/src/operator/algorithm
        ${SOURCE_ROOT}/test
        ${OMNI_SUBOP_ROOT}/include)
    target_compile_definitions(omni_subop_v3_test PRIVATE OMNI_SUBOP_ENABLED=1)
    add_test(NAME OmniSubOpAggregateV3Test COMMAND omni_subop_v3_test)
endif()

if(NOT OMNI_SUBOP_ENABLED)
    add_executable(omni_subop_off_test
        ${CMAKE_CURRENT_LIST_DIR}/aggregator/omni_subop_aggregate_v3_test.cpp)
    target_link_libraries(omni_subop_off_test
        ${GTEST_BOTH_LIBRARIES}
        memory type ${OMNI_CODEGEN_SO} ${OMNI_OPERATOR_SO} ${OMNI_VECTOR_SO}
        gtest_main gtest gmock pthread stdc++ dl LLVM-15)
    target_include_directories(omni_subop_off_test PRIVATE
        ${SOURCE_ROOT}/src/util
        ${SOURCE_ROOT}/src/operator/algorithm
        ${SOURCE_ROOT}/test)
    add_test(NAME OmniSubOpAggregateV3OffTest COMMAND omni_subop_off_test)
endif()
