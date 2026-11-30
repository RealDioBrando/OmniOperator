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

add_executable(
  omni_count_column_aggregator_test
  aggregator/count_column_aggregator_test.cpp
  common/aggregate_test_main.cpp)
target_link_libraries(
  omni_count_column_aggregator_test
  ${GTEST_BOTH_LIBRARIES}
  ${OMNI_OPERATOR_SO}
  ${OMNI_VECTOR_SO}
  ${OMNI_CODEGEN_SO}
  gtest
  gmock
  pthread
  stdc++
  dl
  LLVM-15
  re2::re2)
target_include_directories(omni_count_column_aggregator_test PRIVATE ${SOURCE_ROOT}/test)
if(OMNI_SUBOP_ENABLED)
  target_compile_definitions(omni_count_column_aggregator_test PRIVATE OMNI_SUBOP_ENABLED=1)
endif()
target_compile_options(omni_count_column_aggregator_test PRIVATE -g -O2 -fPIC)
add_test(NAME omni_count_column_aggregator_test COMMAND omni_count_column_aggregator_test)

add_executable(
  omni_sum_long_hash_agg_test
  aggregator/spark_sum_long_hash_agg_test.cpp
  common/aggregate_test_main.cpp)
target_link_libraries(
  omni_sum_long_hash_agg_test
  ${GTEST_BOTH_LIBRARIES}
  ${OMNI_OPERATOR_SO}
  ${OMNI_VECTOR_SO}
  ${OMNI_CODEGEN_SO}
  gtest
  gmock
  pthread
  stdc++
  dl
  LLVM-15
  re2::re2)
target_include_directories(omni_sum_long_hash_agg_test PRIVATE ${SOURCE_ROOT}/test)
if(OMNI_SUBOP_ENABLED)
  target_compile_definitions(omni_sum_long_hash_agg_test PRIVATE OMNI_SUBOP_ENABLED=1)
endif()
target_compile_options(omni_sum_long_hash_agg_test PRIVATE -g -O2 -fPIC)
add_test(NAME omni_sum_long_hash_agg_test COMMAND omni_sum_long_hash_agg_test)
add_executable(
  omni_sum_decimal_hash_agg_test
  aggregator/spark_sum_decimal_hash_agg_test.cpp
  common/aggregate_test_main.cpp)
target_link_libraries(
  omni_sum_decimal_hash_agg_test
  ${GTEST_BOTH_LIBRARIES}
  ${OMNI_OPERATOR_SO}
  ${OMNI_VECTOR_SO}
  ${OMNI_CODEGEN_SO}
  gtest
  gmock
  pthread
  stdc++
  dl
  LLVM-15
  re2::re2)
target_include_directories(omni_sum_decimal_hash_agg_test PRIVATE ${SOURCE_ROOT}/test)
if(OMNI_SUBOP_ENABLED)
  target_compile_definitions(omni_sum_decimal_hash_agg_test PRIVATE OMNI_SUBOP_ENABLED=1)
endif()
target_compile_options(omni_sum_decimal_hash_agg_test PRIVATE -g -O2 -fPIC)
add_test(NAME omni_sum_decimal_hash_agg_test COMMAND omni_sum_decimal_hash_agg_test)
add_executable(
  omni_minmax_long_hash_agg_test
  aggregator/spark_minmax_hash_agg_test.cpp
  common/aggregate_test_main.cpp)
target_link_libraries(
  omni_minmax_long_hash_agg_test
  ${GTEST_BOTH_LIBRARIES}
  ${OMNI_OPERATOR_SO}
  ${OMNI_VECTOR_SO}
  ${OMNI_CODEGEN_SO}
  gtest
  gmock
  pthread
  stdc++
  dl
  LLVM-15
  re2::re2)
target_include_directories(omni_minmax_long_hash_agg_test PRIVATE ${SOURCE_ROOT}/test)
if(OMNI_SUBOP_ENABLED)
  target_compile_definitions(omni_minmax_long_hash_agg_test PRIVATE OMNI_SUBOP_ENABLED=1)
endif()
target_compile_options(omni_minmax_long_hash_agg_test PRIVATE -g -O2 -fPIC)
add_test(NAME omni_minmax_long_hash_agg_test COMMAND omni_minmax_long_hash_agg_test)
