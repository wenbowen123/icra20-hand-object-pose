# Replication image for "Robust, Occlusion-aware Pose Estimation for Objects
# Grasped by Adaptive Hands" (Wen et al., ICRA 2020).
#
# Upstream was tested on Ubuntu 16.04 / ROS Kinetic / PCL 1.9 (from source).
# This image uses ROS Melodic (Ubuntu 18.04, PCL 1.8.1, OpenCV 3.2) from apt;
# the PCL 1.9 version check is relaxed inside the image (docker/build_ws.sh).
#
# Build:
#   docker build --progress=plain -t osrr/wenbowen123__icra20-hand-object-pose:demo .
# Data (CAD models + PPF features, 168 MB; optional real-world dataset, 420 MB):
#   bash docker/fetch_data.sh <data>          # meshes only
#   bash docker/fetch_data.sh <data> --real   # meshes + auto_collect (with GT)
# Run (CPU only; OpenGL rendering goes through Xvfb + Mesa):
#   docker run --rm --name osrr_icra20hop -e NVIDIA_VISIBLE_DEVICES=void \
#     -v <data>:/data osrr/wenbowen123__icra20-hand-object-pose:demo
# Default command runs docker/run_demo.sh: the bundled example (ellipse) and,
# if /data/auto_collect exists, N real samples scored with the paper's ADI
# metric (recall at 5 mm). Env: N_PER_OBJECT (default 10), OBJECTS.
FROM ros:melodic-perception-bionic

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git \
      libglew-dev freeglut3-dev libgl1-mesa-dev libgl1-mesa-dri mesa-utils xvfb xauth \
      libyaml-cpp-dev libblas-dev libtinyxml2-dev libboost-all-dev \
      python-numpy curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY . /ws
WORKDIR /ws
RUN bash docker/build_ws.sh

# The code writes debug files to hard-coded /home/bowen/debug paths.
RUN mkdir -p /home/bowen/debug/handmesh /out
CMD ["bash", "/ws/docker/run_demo.sh"]
