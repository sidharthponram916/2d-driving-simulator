cmake_minimum_required(VERSION 3.16)

project(AutoEval VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)  # training is much faster with optimizations
endif()

# Shared simulator + ML code
add_library(autoeval_core
    src/Vehicle.cpp
    src/Simulation.cpp
    src/ExpertController.cpp
    src/NeuralNet.cpp
    src/NeuralController.cpp
)
target_include_directories(autoeval_core PUBLIC include)

add_executable(autoeval src/main.cpp)
target_link_libraries(autoeval PRIVATE autoeval_core)

add_executable(train src/train.cpp)
target_link_libraries(train PRIVATE autoeval_core)

enable_testing()

add_executable(test_vehicle tests/test_vehicle.cpp)
target_link_libraries(test_vehicle PRIVATE autoeval_core)
add_test(NAME test_vehicle COMMAND test_vehicle)

add_executable(test_ml tests/test_ml.cpp)
target_link_libraries(test_ml PRIVATE autoeval_core)
add_test(NAME test_ml COMMAND test_ml)

add_executable(visualize src/visualize.cpp)
target_link_libraries(visualize PRIVATE autoeval_core)
