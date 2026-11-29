cmake_minimum_required(VERSION 3.24)
project(brokernel_cpp_example LANGUAGES CXX)

find_package(brokernel CONFIG REQUIRED)

add_executable(cpp_compute main.cpp)
target_link_libraries(cpp_compute PRIVATE brokernel::brokernel)
target_compile_features(cpp_compute PRIVATE cxx_std_20)
