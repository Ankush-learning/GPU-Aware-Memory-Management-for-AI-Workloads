cmake_minimum_required(VERSION 3.18)
project(gpu_aware_allocator LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

find_package(Threads REQUIRED)
include(CTest)

add_library(gpu_aware_cuda_loader STATIC
    src/cuda_runtime_loader.cpp
)
target_include_directories(gpu_aware_cuda_loader
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(NOT WIN32)
    set_target_properties(gpu_aware_cuda_loader PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

add_library(gpu_aware_core STATIC
    src/size_buckets.cpp
    src/fragmentation.cpp
    src/block_manager.cpp
    src/adaptive_controller.cpp
)
target_include_directories(gpu_aware_core
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(NOT WIN32)
    set_target_properties(gpu_aware_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

add_library(gpu_aware_runtime STATIC
    src/memory_pool.cpp
    src/allocator.cpp
)
target_include_directories(gpu_aware_runtime
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(gpu_aware_runtime
    PUBLIC gpu_aware_core gpu_aware_cuda_loader
)
if(NOT WIN32)
    set_target_properties(gpu_aware_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# Production shared library for PyTorch CUDAPluggableAllocator + MemPool + Python ctypes
add_library(gpu_aware_allocator SHARED
    src/cuda_runtime_loader.cpp
    src/size_buckets.cpp
    src/fragmentation.cpp
    src/block_manager.cpp
    src/adaptive_controller.cpp
    src/memory_pool.cpp
    src/allocator.cpp
)
target_include_directories(gpu_aware_allocator
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_definitions(gpu_aware_allocator PRIVATE GPU_AWARE_EXPORTS)
if(WIN32)
    set_target_properties(gpu_aware_allocator PROPERTIES PREFIX "")
endif()
if(MINGW)
    target_link_options(gpu_aware_allocator PRIVATE
        -static
        -static-libgcc
        -static-libstdc++
    )
elseif(UNIX AND NOT APPLE)
    target_link_libraries(gpu_aware_allocator PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
else()
    target_link_libraries(gpu_aware_allocator PRIVATE Threads::Threads)
endif()

# Milestone 1: PyTorch CUDAPluggableAllocator ABI smoke test shared library
add_library(gpu_aware_abi_smoke SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_env_smoke.cpp"
)
target_link_libraries(gpu_aware_abi_smoke
    PRIVATE gpu_aware_cuda_loader
)
target_compile_definitions(gpu_aware_abi_smoke PRIVATE GPU_AWARE_EXPORTS)
if(WIN32)
    set_target_properties(gpu_aware_abi_smoke PROPERTIES PREFIX "")
endif()
if(MINGW)
    target_link_options(gpu_aware_abi_smoke PRIVATE
        -static
        -static-libgcc
        -static-libstdc++
    )
elseif(UNIX AND NOT APPLE)
    target_link_libraries(gpu_aware_abi_smoke PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
else()
    target_link_libraries(gpu_aware_abi_smoke PRIVATE Threads::Threads)
endif()

# Milestone 2: Core Allocator Unit Tests (SizeBuckets, BlockManager, Fragmentation)
add_executable(test_block_manager
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_block_manager.cpp"
)
target_link_libraries(test_block_manager
    PRIVATE gpu_aware_core
)
if(MINGW)
    target_link_options(test_block_manager PRIVATE -static -static-libgcc -static-libstdc++)
endif()
add_test(NAME block_manager_unit_tests COMMAND test_block_manager)

add_executable(test_adaptive_engine
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_adaptive_engine.cpp"
)
target_link_libraries(test_adaptive_engine
    PRIVATE gpu_aware_core
)
if(MINGW)
    target_link_options(test_adaptive_engine PRIVATE -static -static-libgcc -static-libstdc++)
endif()
add_test(NAME adaptive_engine_unit_tests COMMAND test_adaptive_engine)

# Milestone 3: Real-GPU Integration Tests (DeviceMemoryPool & GpuAwareAllocator C-ABI)
add_executable(test_memory_pool
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_memory_pool.cpp"
)
target_link_libraries(test_memory_pool
    PRIVATE gpu_aware_runtime
)
if(MINGW)
    target_link_options(test_memory_pool PRIVATE -static -static-libgcc -static-libstdc++)
elseif(UNIX AND NOT APPLE)
    target_link_libraries(test_memory_pool PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
else()
    target_link_libraries(test_memory_pool PRIVATE Threads::Threads)
endif()

add_executable(test_allocator
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_allocator.cpp"
)
target_link_libraries(test_allocator
    PRIVATE gpu_aware_runtime
)
if(MINGW)
    target_link_options(test_allocator PRIVATE -static -static-libgcc -static-libstdc++)
elseif(UNIX AND NOT APPLE)
    target_link_libraries(test_allocator PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
else()
    target_link_libraries(test_allocator PRIVATE Threads::Threads)
endif()

add_executable(test_safety_regression
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_safety_regression.cpp"
)
target_link_libraries(test_safety_regression
    PRIVATE gpu_aware_runtime
)
if(MINGW)
    target_link_options(test_safety_regression PRIVATE -static -static-libgcc -static-libstdc++)
elseif(UNIX AND NOT APPLE)
    target_link_libraries(test_safety_regression PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
else()
    target_link_libraries(test_safety_regression PRIVATE Threads::Threads)
endif()

# Auto-detect PyTorch's bundled cudart library so CTest works out-of-the-box
find_program(GPU_AWARE_PY_BIN NAMES python python3)
set(GPU_AWARE_DETECTED_CUDART "")
if(GPU_AWARE_PY_BIN)
    execute_process(
        COMMAND "${GPU_AWARE_PY_BIN}" -c "import pathlib, torch; d = pathlib.Path(torch.__file__).resolve().parent / 'lib'; hits = list(d.glob('cudart64_*.dll')) or list(d.glob('libcudart.so*')); print(hits[0].as_posix() if hits else '', end='')"
        OUTPUT_VARIABLE GPU_AWARE_DETECTED_CUDART
        ERROR_QUIET
    )
endif()
message(STATUS "Detected PyTorch cudart for CTest: ${GPU_AWARE_DETECTED_CUDART}")

add_test(NAME memory_pool_gpu_tests COMMAND test_memory_pool)
add_test(NAME allocator_gpu_tests COMMAND test_allocator)
add_test(NAME safety_regression_tests COMMAND test_safety_regression)
if(GPU_AWARE_DETECTED_CUDART)
    set_tests_properties(memory_pool_gpu_tests allocator_gpu_tests safety_regression_tests PROPERTIES
        ENVIRONMENT "GPU_AWARE_CUDART_PATH=${GPU_AWARE_DETECTED_CUDART}"
    )
endif()

if(MSVC)
    foreach(t gpu_aware_cuda_loader gpu_aware_core gpu_aware_runtime gpu_aware_allocator gpu_aware_abi_smoke test_block_manager test_memory_pool test_allocator)
        target_compile_options(${t} PRIVATE /W4)
    endforeach()
else()
    foreach(t gpu_aware_cuda_loader gpu_aware_core gpu_aware_runtime gpu_aware_allocator gpu_aware_abi_smoke test_block_manager test_memory_pool test_allocator)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic)
    endforeach()
endif()
