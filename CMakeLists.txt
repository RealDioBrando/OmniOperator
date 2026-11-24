# required cmake version
cmake_minimum_required(VERSION 3.14.1)

#project name
project(omni-runtime)

message(STATUS "Now processor is ${CMAKE_HOST_SYSTEM_PROCESSOR}")

# omniruntime version
set(OMNI_RUNTIME_VERSION 2.2.0)
set(OS_ARCHITECTURES "${CMAKE_HOST_SYSTEM_PROCESSOR}")
set(OMNI_CODEGEN_SO boostkit-omniop-codegen-${OMNI_RUNTIME_VERSION}-${OS_ARCHITECTURES})
set(OMNI_OPERATOR_SO boostkit-omniop-operator-${OMNI_RUNTIME_VERSION}-${OS_ARCHITECTURES})
set(OMNI_RUNTIME_SO boostkit-omniop-runtime-${OMNI_RUNTIME_VERSION}-${OS_ARCHITECTURES})
set(OMNI_VECTOR_SO boostkit-omniop-vector-${OMNI_RUNTIME_VERSION}-${OS_ARCHITECTURES})
set(OMNI_READER_SO boostkit-omniop-reader-${OMNI_RUNTIME_VERSION}-${OS_ARCHITECTURES})

# configure cmake
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_COMPILER "g++")

# this is used to generate LLVM IR for jitting
set(IR_COMPILER "clang++-15")
message(STATUS "IR_COMPILER : ${IR_COMPILER}")

if (DEFINED COVERAGE)
    if (${COVERAGE} STREQUAL "ON")
        set(DEBUG_COMPILE_LEVEL "-O2 -fsanitize=address -fsanitize-recover=address,all -static-libasan")
        if (DEFINED ENABLE_DT AND ENABLE_DT STREQUAL "ON")
            set(DEBUG_COMPILE_LEVEL "-fsanitize=address -fsanitize-coverage=trace-pc")
        endif ()
    else ()
        set(DEBUG_COMPILE_LEVEL "-O0")
    endif ()
elseif(DEFINED TRACE)
    set(DEBUG_COMPILE_LEVEL "-O3 -s")
else ()
    set(DEBUG_COMPILE_LEVEL "-O0")
endif ()

find_program(CCACHE_FOUND ccache)
if (CCACHE_FOUND)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ccache)
    set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK ccache)
endif (CCACHE_FOUND)

find_package(re2 REQUIRED)
find_package(fmt REQUIRED)

option(SVEHT "Enable SVE32 vectorized join hash tables" ON)
option(OMNI_SVEHT32_HASH_AGG "Enable SVE32 vectorized hash table-based hash aggregation" ON)
option(SVEHTMISSES "Enable SVE hash aggregation miss optimization" ON)
option(OMNI_SUBOP_ENABLED "Enable OmniSubOperator micro-operators" OFF)
message(STATUS "Option Enable SVEHT: ${SVEHT}")
message(STATUS "Option Enable OMNI_SVEHT32_HASH_AGG: ${OMNI_SVEHT32_HASH_AGG}")
message(STATUS "Option Enable SVEHTMISSES: ${SVEHTMISSES}")
message(STATUS "Option Enable OMNI_SUBOP: ${OMNI_SUBOP_ENABLED}")

if (OMNI_SUBOP_ENABLED)
    add_definitions(-DOMNI_SUBOP_ENABLED)
    # OmniSubOperator keyHasher micro-operator (design doc §6.6, Block 3):
    # consumed as a prebuilt install — build & install the OmniSubOperator
    # repo first (./build.sh: cmake && make && ctest && install).
    set(OMNI_SUBOP_ROOT "" CACHE PATH "OmniSubOperator install prefix (lib/libomni_subop.so + include/)")
    if (NOT OMNI_SUBOP_ROOT)
        message(FATAL_ERROR "OMNI_SUBOP_ENABLED=ON requires OMNI_SUBOP_ROOT=<OmniSubOperator install prefix>")
    endif ()
    if (NOT EXISTS "${OMNI_SUBOP_ROOT}/lib/libomni_subop.so")
        message(FATAL_ERROR "${OMNI_SUBOP_ROOT}/lib/libomni_subop.so not found — build and install OmniSubOperator first (./build.sh)")
    endif ()
    add_library(omni_subop SHARED IMPORTED GLOBAL)
    set_target_properties(omni_subop PROPERTIES
        IMPORTED_LOCATION "${OMNI_SUBOP_ROOT}/lib/libomni_subop.so"
        INTERFACE_INCLUDE_DIRECTORIES "${OMNI_SUBOP_ROOT}/include")
endif ()

set(IS_COVERAGE_BUILD FALSE)
if (DEFINED COVERAGE AND COVERAGE STREQUAL "ON")
    set(IS_COVERAGE_BUILD TRUE)
endif ()

if (IS_COVERAGE_BUILD)
    add_definitions(-DCOVERAGE)
    set(SIMD_COMPILE_LEVEL "-march=armv8-a+crc -fpermissive")
elseif (SVEHT OR OMNI_SVEHT32_HASH_AGG)
    set(SIMD_COMPILE_LEVEL "-march=armv8-a+crc+sve -fpermissive")
else ()
    # Detect SVE/SVE2 support on ARM
    if(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "aarch64")
        file(READ "/proc/cpuinfo" CPUINFO)
        string(FIND "${CPUINFO}" "sve2" SVE2_FOUND)
        string(FIND "${CPUINFO}" "sve " SVE_FOUND)
        if(SVE2_FOUND GREATER -1)
            message(STATUS "SVE2 is supported")
            set(SIMD_COMPILE_LEVEL "-march=armv8.3-a+crc+sve2 -fpermissive")
        elseif(SVE_FOUND GREATER -1)
            message(STATUS "SVE is supported")
            set(SIMD_COMPILE_LEVEL "-march=armv8.3-a+crc+sve -fpermissive")
        else()
            message(STATUS "SVE is not supported")
            set(SIMD_COMPILE_LEVEL "-march=armv8-a+crc -fpermissive")
        endif()
    else()
        set(SIMD_COMPILE_LEVEL "-march=armv8-a+crc+sve -fpermissive")
    endif()
endif ()

# SVEHT: SVE32 vectorized hash table-based inner join for single INT keys
# OMNI_SVEHT32_HASH_AGG: SVE32 vectorized hash table-based hash agg for single and dual INT keys
# SVEHTMISSES: optimize SVE agg miss handling with known miss slots
# OMNI_SVEHT32_JOIN_KEY_REWRITE: convert eligible CAST(INT AS LONG) join keys back to INT
if (NOT IS_COVERAGE_BUILD)
    if (SVEHT)
        add_definitions(-DSVEHT)
        #add_definitions(-DOMNI_SVEHT32_JOIN_KEY_REWRITE)
    endif ()

    if (OMNI_SVEHT32_HASH_AGG)
        add_definitions(-DOMNI_SVEHT32_HASH_AGG)
        if (SVEHTMISSES)
            add_definitions(-DSVEHTMISSES)
        endif ()
    elseif (SVEHTMISSES)
        message(FATAL_ERROR "SVEHTMISSES requires OMNI_SVEHT32_HASH_AGG")
    endif ()
endif ()

option(TAPER "Enable taper hash table" ON)
message(STATUS "Option Enable TAPER: ${TAPER}")
if (TAPER)
    # OMNI_USE_TAPER_JOIN: use taper hash table for join
    add_definitions(-DOMNI_USE_TAPER_JOIN)
endif ()

#-ffast-math
#-fopt-info-vec-optimized
set(CMAKE_CXX_FLAGS_DEBUG "${DEBUG_COMPILE_LEVEL} ${SIMD_COMPILE_LEVEL} -fno-var-tracking-assignments -pipe -g -Wall -fPIC -fno-omit-frame-pointer -fno-common -fno-stack-protector -ftest-coverage -fprofile-arcs")
if(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 ${SIMD_COMPILE_LEVEL} -fno-var-tracking-assignments -pipe -Wall -Wtrampolines -D_FORTIFY_SOURCE=2 -fPIC -finline-functions -fstack-protector-strong -s -Wl,-z,noexecstack -Wl,-z,relro,-z,now")
else()
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -fno-var-tracking-assignments -pipe -Wall -Wtrampolines -D_FORTIFY_SOURCE=2 -fPIC -finline-functions -fstack-protector-strong -s -Wl,-z,noexecstack -Wl,-z,relro,-z,now")
endif()
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -finline-limit=6000 --param inline-unit-growth=300")

if(ENABLE_COMPILE_TIME_REPORT)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ftime-report")
endif()

set(CMAKE_VERBOSE_MAKEFILE OFF)

if (EXISTS $ENV{OMNI_HOME})
    set(CMAKE_INSTALL_PREFIX $ENV{OMNI_HOME}/lib)
else ()
    set(CMAKE_INSTALL_PREFIX /opt/lib)
endif ()

message(STATUS "Build by ${CMAKE_BUILD_TYPE}")
message(STATUS "OMNI_HOME is $ENV{OMNI_HOME}")
message(STATUS "JAVA_HOME is $ENV{JAVA_HOME}")

# clean all target
set(target_generated ${CMAKE_INSTALL_PREFIX}/lib${OMNI_VECTOR_SO}.so)
if(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(target_generated ${CMAKE_INSTALL_PREFIX}/lib${OMNI_RUNTIME_SO}.so
            ${CMAKE_INSTALL_PREFIX}/lib${OMNI_CODEGEN_SO}.so
            ${CMAKE_INSTALL_PREFIX}/ir
            ${CMAKE_INSTALL_PREFIX}/lib${OMNI_OPERATOR_SO}.so
            ${CMAKE_INSTALL_PREFIX}/lib${OMNI_READER_SO}.so
            )
endif ()
foreach (file ${target_generated})
    if (EXISTS ${file})
        file(REMOVE_RECURSE ${file})
        message(STATUS "Delete file or directory:${file}")
    endif ()
endforeach (file)

include_directories(SYSTEM core/src)
include_directories(SYSTEM core)
include_directories(${CMAKE_INSTALL_PREFIX}/lib/APL/include)

# compile library
add_subdirectory(core)

add_subdirectory(bindings/java/src/main/cpp EXCLUDE_FROM_ALL)


# options
option(DEBUG "Debug" OFF)
message(STATUS "Option DEBUG: ${DEBUG}")

option(TRACE "Trace" OFF)
message(STATUS "Option TRACE: ${TRACE}")

option(DEBUG_OPERATOR "Using for debug into native operator code" OFF)
message(STATUS "Option DEBUG_OPERATOR: ${DEBUG_OPERATOR}")

option(DEBUG_VECTOR "Using for debug into native vector code" OFF)
message(STATUS "Option DEBUG_VECTOR: ${DEBUG_VECTOR}")

option(DEBUG_LLVM "Using for debug into JIT and codegen code" OFF)
message(STATUS "Option DEBUG_LLVM: ${DEBUG_LLVM}")

option(DISABLE_JIT "Disable OmniJit to optimize operator" OFF)
message(STATUS "Option DISABLE_JIT: ${DISABLE_JIT}")

option(COVERAGE "Enable coverage to optimize operator" OFF)
message(STATUS "Option Enable COVERAGE: ${COVERAGE}")

option(ENABLE_DT "Enable DT" OFF)
message(STATUS "Option Enable DT: ${ENABLE_DT}")

option(ENABLE_BENCHMARK "Enable Benchmark" OFF)
message(STATUS "Option Enable Benchmark: ${ENABLE_BENCHMARK}")
