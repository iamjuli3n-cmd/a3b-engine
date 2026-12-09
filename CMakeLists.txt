cmake_minimum_required(VERSION 3.24)

project(a3b-engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Cible unique : RTX 4060 Ti (Ada, sm_89). Le portable de préparation est aussi en sm_89.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Les sous-projets (engine/, kernels/) seront ajoutés ici au fil des tranches :
# add_subdirectory(kernels)
# add_subdirectory(engine)
