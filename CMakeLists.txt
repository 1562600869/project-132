cmake_minimum_required(VERSION 3.10)
project(onnx_tensor_parser LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Source files
set(SOURCES
    src/main.cpp
    src/tensor_proto_parser.cpp
    src/onnx_model_parser.cpp
)

# Create executable
add_executable(onnx_parser ${SOURCES})
target_include_directories(onnx_parser PRIVATE src)

# Test executable
add_executable(test_parser src/test_parser.cpp src/tensor_proto_parser.cpp src/onnx_model_parser.cpp)
target_include_directories(test_parser PRIVATE src)

# Compiler warnings
if(MSVC)
    target_compile_options(onnx_parser PRIVATE /W4)
    target_compile_options(test_parser PRIVATE /W4)
else()
    target_compile_options(onnx_parser PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(test_parser PRIVATE -Wall -Wextra -Wpedantic)
endif()
