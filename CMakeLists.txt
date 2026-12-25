cmake_minimum_required(VERSION 3.24)

project(a3b-engine LANGUAGES CXX)

# Sans CUDA : seulement le chargeur et ses tests (portable, intégration continue).
option(A3B_CUDA "Compiler les kernels CUDA" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(A3B_CUDA)
    # Cible : RTX 5060 Ti (Blackwell, sm_120, CUDA >= 12.8). Le portable de préparation est en sm_89 (Ada) :
    # on compile les deux pour y lancer les tests de correction (les perfs ne comptent que sur la tour). D-024.
    # 120a-real comme llama.cpp (ggml/src/ggml-cuda/CMakeLists.txt), qui fonctionne avec toute version de CMake.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 89-real 120a-real)
    endif()
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    enable_language(CUDA)
endif()

add_subdirectory(engine)
# add_subdirectory(kernels) : avec le premier kernel
