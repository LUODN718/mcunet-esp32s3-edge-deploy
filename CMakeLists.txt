cmake_minimum_required(VERSION 3.16)
project(mcunet_cpp_deploy LANGUAGES CXX)

# 1. 指定使用现代 C++17 标准（工程和面试主流）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 2. 开启常用编译警告，帮你第一时间发现低级 bug
add_compile_options(-Wall -Wextra)

# 3. 告诉编译器头文件去 include/ 目录里找（对应 gcc/clang 的 -Iinclude）
include_directories(${CMAKE_SOURCE_DIR}/include)

# 4. 把 src/main.cpp 编译成可执行程序 mcunet_demo
add_executable(mcunet_demo
    src/main.cpp
    src/preprocess.cpp
    src/postprocess.cpp
)
