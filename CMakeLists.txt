cmake_minimum_required(VERSION 3.16)
project(stream-bsgs CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_STATIC "Link against the static OpenFHE libraries" OFF)

find_package(OpenFHE CONFIG REQUIRED)
message(STATUS "Found OpenFHE ${BASE_OPENFHE_VERSION} (shared libs: ${OpenFHE_SHARED})")
find_package(Threads REQUIRED)

set(CMAKE_CXX_FLAGS ${OpenFHE_CXX_FLAGS})

include_directories(${OPENMP_INCLUDES})
include_directories(${OpenFHE_INCLUDE})
include_directories(${OpenFHE_INCLUDE}/third-party/include)
include_directories(${OpenFHE_INCLUDE}/core)
include_directories(${OpenFHE_INCLUDE}/pke)
include_directories(${OpenFHE_INCLUDE}/binfhe)

link_directories(${OpenFHE_LIBDIR})
link_directories(${OPENMP_LIBRARIES})
if(BUILD_STATIC)
    set(CMAKE_EXE_LINKER_FLAGS "${OpenFHE_EXE_LINKER_FLAGS} -static")
    link_libraries(${OpenFHE_STATIC_LIBRARIES})
else()
    set(CMAKE_EXE_LINKER_FLAGS ${OpenFHE_EXE_LINKER_FLAGS})
    link_libraries(${OpenFHE_SHARED_LIBRARIES})
endif()
link_libraries(Threads::Threads)

# End-to-end benchmarks (paper Sec. 5.2, Table 5 / Fig. 1)
add_executable(ps_bfv           src/ps_bfv.cpp)
add_executable(ps_bgv           src/ps_bgv.cpp)
add_executable(ps_ckks          src/ps_ckks.cpp)
add_executable(stream_bsgs_bfv  src/stream_bsgs_bfv.cpp)
add_executable(stream_bsgs_bgv  src/stream_bsgs_bgv.cpp)
add_executable(stream_bsgs_ckks src/stream_bsgs_ckks.cpp)

# Ablation baseline: standard tree-BSGS, H(0) (Sec. 5.3, Tables 6-7 / Fig. 2)
add_executable(tree_bsgs_bfv    src/tree_bsgs_bfv.cpp)
add_executable(tree_bsgs_bgv    src/tree_bsgs_bgv.cpp)
add_executable(tree_bsgs_ckks   src/tree_bsgs_ckks.cpp)

# Relinearization-scheduling validation (Sec. 5.1, Tables 3-4)
add_executable(chebyshev_scheduling_partial src/chebyshev_scheduling_partial.cpp)
add_executable(chebyshev_scheduling_full    src/chebyshev_scheduling_full.cpp)

# Supporting microbenchmarks (Sec. 3: cost asymmetry / noise probes)
add_executable(op_microbench    microbench/op_microbench.cpp)
add_executable(noise_microbench microbench/noise_microbench.cpp)

# Sanity tests
add_executable(partial_relin_test_ckks tests/partial_relin_test_ckks.cpp)