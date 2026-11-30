cmake_minimum_required(VERSION 3.15)
project(recon LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CGAL REQUIRED)
find_package(Eigen3 REQUIRED)

add_executable(recon main.cpp)
target_link_libraries(recon PRIVATE CGAL::CGAL Eigen3::Eigen)

# MIP solver for Polygonal reconstruction
find_package(GLPK QUIET)
if(GLPK_FOUND)
  include(CGAL_GLPK_support)
  target_link_libraries(recon PRIVATE CGAL::GLPK_support)
else()
  message(WARNING "GLPK not found: Polygonal reconstruction disabled")
endif()