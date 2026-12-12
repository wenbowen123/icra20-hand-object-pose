#!/bin/bash
# Build the catkin workspace inside the image. Only the in-image copy is
# patched; upstream tracked files on the host are untouched.
set -e
source /opt/ros/melodic/setup.bash
cd /ws
# src/CMakeLists.txt is a symlink to ROS Kinetic's toplevel.cmake
rm -f src/CMakeLists.txt
ln -s /opt/ros/melodic/share/catkin/cmake/toplevel.cmake src/CMakeLists.txt
# Melodic ships PCL 1.8.1; upstream asks for PCL 1.9 (two 1.9-only uses patched below)
sed -i 's/find_package(PCL 1.9/find_package(PCL 1.8/' src/perception/CMakeLists.txt src/depth_sim/CMakeLists.txt
# MovingLeastSquares::setNumberOfThreads is PCL >= 1.9 (OpenMP MLS); on 1.8 MLS runs single-threaded
sed -i '/mls.setNumberOfThreads(NUM_CPU);/d' src/perception/src/Utils.cpp
# PCL 1.8 does not precompile MovingLeastSquares<PointSurfel,...> (PCL 1.9 does): pull in the template impl
sed -i '0,/#include/s//#include <pcl\/surface\/mls.h>\n#include <pcl\/surface\/impl\/mls.hpp>\n#include/' src/perception/src/Utils.cpp
rm -rf build devel
# depth_sim must be built first: perception links devel/lib/libbowen_depth_sim.so by path
catkin_make -DCMAKE_BUILD_TYPE=Release --pkg bowen_depth_sim -j"$(nproc)" || true
catkin_make -DCMAKE_BUILD_TYPE=Release -j"$(nproc)" -k
ls -la devel/lib/icra20_manipulation_pose/
