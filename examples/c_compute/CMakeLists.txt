cmake_minimum_required(VERSION 3.24)
project(brokernel_c_example LANGUAGES C)

find_package(brokernel CONFIG REQUIRED)

add_executable(c_compute main.c)
if(TARGET brokernel::shared)
    target_link_libraries(c_compute PRIVATE brokernel::shared)
else()
    target_link_libraries(c_compute PRIVATE brokernel::brokernel)
endif()
set_target_properties(c_compute PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)
