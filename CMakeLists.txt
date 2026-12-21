cmake_minimum_required(VERSION 3.15)
project(mdarray VERSION 1.0.0 LANGUAGES CXX)

# 基础配置
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 包含自定义模块
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(PlatformSetting)
include(CompilerOption)
include(SelectSimd)

# 定义辅助函数以避免重复链接库
function(add_mingw_link target)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND WIN32)
        target_link_libraries(${target} PRIVATE "-lstdc++exp")
    endif()
endfunction()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# 创建 INTERFACE 库（纯头文件）
add_library(mdarray INTERFACE)
add_library(mdarray::mdarray ALIAS mdarray)
target_include_directories(mdarray 
    INTERFACE 
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

# 编译开关
option(MDARRAY_USE_MKL "Expose the optional sequential oneMKL VML batch backend" OFF)
if(MDARRAY_USE_MKL)
    set(MKL_THREADING sequential)
    find_package(MKL CONFIG REQUIRED)
    target_link_libraries(mdarray INTERFACE MKL::MKL)
    target_compile_definitions(mdarray INTERFACE MDARRAY_USE_MKL=1)
endif()

option(BUILD_MD_WAVE_BENCHMARK "Build the standalone spectral math benchmark" OFF)
if(BUILD_MD_WAVE_BENCHMARK)
    add_executable(benchmark_wave_math test/benchmark/wave_math.cc)
    target_link_libraries(benchmark_wave_math PRIVATE mdarray::mdarray)
endif()

option(BUILD_MD_DEMO "" ON)
option(BUILD_MD_UTEST "" ON)
option(BUILD_MD_BENCHMARK "" ON)


if(BUILD_MD_DEMO)
    add_subdirectory(test/demo)
endif()

if(BUILD_MD_UTEST)
    enable_testing()
    add_subdirectory(test/unit_test)
    get_property(md_tests DIRECTORY test/unit_test PROPERTY BUILDSYSTEM_TARGETS)
    foreach(md_test IN LISTS md_tests)
        if(md_test MATCHES "^unit_test_")
            add_test(NAME ${md_test} COMMAND ${md_test})
        endif()
    endforeach()
endif()

if(BUILD_MD_BENCHMARK)
    set(INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/include")
    message(STATUS "include dir: ${INCLUDE_DIR}")
    # eigen在C++23下警告处理
    add_compile_definitions(_SILENCE_CXX23_DENORM_DEPRECATION_WARNING)
    # 处理 Apple Clang 的特殊情况
    if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        add_compile_options(-Wno-deprecated-declarations)
    endif()

    include_directories(
        "${INCLUDE_DIR}/eigen"
        "${INCLUDE_DIR}/highway"
        "${INCLUDE_DIR}/xtensor/include"
        "${INCLUDE_DIR}/xtl/include"
    )
    include_directories(${PROJECT_SOURCE_DIR}/test)
    add_subdirectory(test/benchmark)
endif()
