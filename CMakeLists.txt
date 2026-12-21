cmake_minimum_required(VERSION 3.16)
project(sig_extract VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SIG_EXTRACT_PORTABLE_X64 "Build portable x86-64 binary (safe for older CPUs like WS2016; relies on VOLK/FFTW runtime SIMD)" ON)
option(SIG_EXTRACT_BUILD_TESTS "Build unit tests" ON)

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(VOLK REQUIRED IMPORTED_TARGET volk)
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)

# Generate embedded Web UI header from web/index.html
set(WEB_INDEX_HTML "${CMAKE_CURRENT_SOURCE_DIR}/web/index.html")
set(WEB_EMBED_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/web_ui_assets.hpp")
add_custom_command(
    OUTPUT "${WEB_EMBED_HEADER}"
    COMMAND ${CMAKE_COMMAND}
        -DINPUT_FILE=${WEB_INDEX_HTML}
        -DOUTPUT_FILE=${WEB_EMBED_HEADER}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web.cmake"
    DEPENDS "${WEB_INDEX_HTML}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_web.cmake"
    COMMENT "Embedding web/index.html into C++ header"
)
add_custom_target(embed_web_ui DEPENDS "${WEB_EMBED_HEADER}")

add_library(sig_extract_core STATIC
    src/chunk_reader.cpp
    src/dsp_pipeline.cpp
    src/channelizer.cpp
    src/output_writer.cpp
    src/spectrum.cpp
)

target_include_directories(sig_extract_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(sig_extract_core PUBLIC
    PkgConfig::VOLK
    PkgConfig::FFTW3F
    Threads::Threads
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sig_extract_core PRIVATE -Wall -Wextra -Wpedantic)
    if(SIG_EXTRACT_PORTABLE_X64 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64"))
        target_compile_options(sig_extract_core PRIVATE -msse4.2)
    endif()
endif()

add_executable(sig_extract
    src/main.cpp
    src/web_server.cpp
)
add_dependencies(sig_extract embed_web_ui)
target_include_directories(sig_extract PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(sig_extract PRIVATE sig_extract_core)

if(WIN32)
    target_link_libraries(sig_extract PRIVATE ws2_32)
    if(MINGW)
        # Statically link libgcc/libstdc++/winpthread so no MinGW runtime DLLs or VC++ redist are needed
        target_link_options(sig_extract PRIVATE -static-libgcc -static-libstdc++)
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sig_extract PRIVATE -Wall -Wextra -Wpedantic)
    if(SIG_EXTRACT_PORTABLE_X64 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64"))
        target_compile_options(sig_extract PRIVATE -msse4.2)
    endif()
endif()

if(SIG_EXTRACT_BUILD_TESTS)
    enable_testing()
    add_executable(test_dsp tests/test_dsp.cpp)
    target_link_libraries(test_dsp PRIVATE sig_extract_core)
    if(WIN32 AND MINGW)
        target_link_options(test_dsp PRIVATE -static-libgcc -static-libstdc++)
    endif()
    add_test(NAME dsp_verification COMMAND test_dsp)
endif()
