cmake_minimum_required(VERSION 3.16)

project(hmmcma LANGUAGES CXX)

set(SEGMENTATION_SOURCES
    cpp/segmentation/AugRBTree.cpp
    cpp/segmentation/brownian_criterion.cpp
    cpp/segmentation/csv_segmentation.cpp
    cpp/segmentation/dynamic_range.cpp
    cpp/segmentation/dynamic_smallest_encl_disk.cpp
    cpp/segmentation/inw_monotone_crit.cpp
    cpp/segmentation/maxtree.cpp
    cpp/segmentation/outw_monotone_crit.cpp
    cpp/segmentation/parsecrit.cpp
    cpp/segmentation/patternfinder.cpp
    cpp/segmentation/reader.cpp
    cpp/segmentation/segmentation.cpp
    cpp/segmentation/smallestcircle.cpp
    cpp/segmentation/solver.cpp
    cpp/segmentation/startstop.cpp
    cpp/segmentation/trajectory.cpp
    cpp/segmentation/trajectoryfunction.cpp
    cpp/segmentation/transforms.cpp
    cpp/segmentation/vec2.cpp
    cpp/segmentation/window_algo.cpp
    cpp/segmentation/wrap.cpp
)

add_library(criteria_segmentation STATIC ${SEGMENTATION_SOURCES})
target_include_directories(
    criteria_segmentation
    PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/segmentation>
)
target_compile_features(criteria_segmentation PUBLIC cxx_std_17)
set_target_properties(criteria_segmentation PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_segmentation_core bindings/segmentation_bindings.cpp)
target_link_libraries(_segmentation_core PRIVATE criteria_segmentation)
target_compile_features(_segmentation_core PRIVATE cxx_std_17)

install(
    TARGETS _segmentation_core
    LIBRARY DESTINATION hmmcma
    RUNTIME DESTINATION hmmcma
)

install(
    FILES
        __init__.py
        annotation.py
        BCPA.py
        configuration.py
        criteria.py
        hybrid_annotation.py
        models.py
        movement_hmm.py
        plot.py
        preprocessing.py
        state_annotation.py
    DESTINATION hmmcma
)

install(
    FILES segmentationcma/__init__.py
    DESTINATION segmentationcma
)
