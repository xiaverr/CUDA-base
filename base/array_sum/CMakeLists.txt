# 首先使用 cmake_minimum_required() 指定使用的 CMake 最低版本号
cmake_minimum_required(VERSION 3.26)
# 使用 project() 创建项目
project(array_sum-cuda)
# enable_language() 用以添加构建项目使用的语言
enable_language(CXX)
enable_language(CUDA)
# 也可以简化在 project() 项目名后添加, 例如: project(array_sum-cuda CUDA CXX)
# find_package() 用于添加外部库或软件包
find_package(CUDAToolkit REQUIRED)

# 设置项目中 C 源文件使用的 C 标准
set(CMAKE_C_STANDARD 99)

# 设置 CUDA 源文件(.cu)使用的 C 标准. 
set(CMAKE_CUDA_STANDARD 11)

# 指定编译 CUDA 代码时支持的 GPU 架构
set(CMAKE_CUDA_ARCHITECTURES 70)

# 设置常用路径的变量
set(INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include")
set(SRC_DIR "${CMAKE_SOURCE_DIR}/src")

# 添加头文件搜索路径
include_directories (${INCLUDE_DIR})

# 向项目中添加要构建的可执行目标
add_executable(array_sum ${SRC_DIR}/array_sum.cu)