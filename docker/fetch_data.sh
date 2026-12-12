#!/bin/bash
# Download the authors' data into <data>:
#   <data>/meshes        object + Yale T42 hand models, precomputed PPF features (168 MB)
#   <data>/auto_collect  real-world dataset, 986 samples with refined GT (420 MB) [--real]
# usage: bash docker/fetch_data.sh <data> [--real]
set -e
D=${1:?usage: fetch_data.sh <data_dir> [--real]}
BASE=https://archive.cs.rutgers.edu/archive/a/2020/pracsys/Bowen/icra2020
mkdir -p "$D"
if [ ! -f "$D/meshes/hand_T42b.urdf" ]; then
  curl -fL "$BASE/meshes.tar.gz" -o "$D/meshes.tar.gz"
  tar xzf "$D/meshes.tar.gz" -C "$D" && rm "$D/meshes.tar.gz"
fi
if [ "${2:-}" = "--real" ] && [ ! -d "$D/auto_collect" ]; then
  curl -fL "$BASE/auto_collect.tar.gz" -o "$D/auto_collect.tar.gz"
  tar xzf "$D/auto_collect.tar.gz" -C "$D" && rm "$D/auto_collect.tar.gz"
fi
ls "$D"
