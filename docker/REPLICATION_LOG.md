---
venue: ICRA
year: 2020
repo: wenbowen123__icra20-hand-object-pose
url: https://github.com/wenbowen123/icra20-hand-object-pose
commit: da59809
paper: Robust, Occlusion-aware Pose Estimation for Objects Grasped by Adaptive Hands
languages: C++
ros: ROS 1 Melodic (upstream Kinetic)
upstream_docker: none
replication_files: Dockerfile, docker/build_ws.sh, docker/run_demo.sh, docker/adi_eval.py, docker/fetch_data.sh
base_image: ros:melodic-perception-bionic
gpu_required: "no"
data: downloaded (meshes + PPF features 168 MB; real-world dataset auto_collect 420 MB, 986 frames with GT)
demo: main_realdata_auto on the bundled example frame, then on 10 real frames per object (40) scored with the paper's ADI recall at 5 mm against refined GT
run_command: docker build --progress=plain -t osrr/wenbowen123__icra20-hand-object-pose:demo . && bash docker/fetch_data.sh <data> --real && docker run --rm --name osrr_icra20hop -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data osrr/wenbowen123__icra20-hand-object-pose:demo
result: success
result_detail: "Full real dataset (986 frames): ADI recall@5mm 86.4% (paper 83.52%): cylinder 86.4 (87.12), cuboid 77.0 (72.19), ellipse 87.4 (80.82), tless3 92.1 (93.96); 2.6 s/frame on CPU; default 40-frame demo 85.0%"
fixes: relink src/CMakeLists.txt (symlink to Kinetic toplevel.cmake); PCL 1.9 -> 1.8 version check; drop MLS setNumberOfThreads (PCL>=1.9 API); include pcl/surface/impl/mls.hpp (MLS<PointSurfel> not precompiled in PCL 1.8); start roscore (ConfigParser uses rosparam/NodeHandle); Xvfb+Mesa for GLUT renderer; identity file for simulation-only cam_in_world path; stdbuf + output-file check because of segfault at exit in freeglut/Mesa teardown; create hard-coded /home/bowen/debug
image_size: 2.4 GB
build_minutes: 3
work_minutes: 85
date: "2026-12-12"
---

## Summary

The paper's depth-only pipeline (PSO hand-state estimation of the Yale T42 adaptive hand,
hand-point removal, Super4PCS+PPF hypothesis generation, clustering, ICP, physics-based and
render-based pruning, LCP selection) builds in a ROS Melodic image after four small in-image
patches for PCL 1.8 vs 1.9, and runs headless on CPU with Xvfb/Mesa for the OpenGL depth
renderer. The authors' real-world dataset (986 frames with refined ground-truth poses) is
publicly downloadable. Running the method on all 986 frames and scoring with the paper's
metric (ADI < 5 mm) gave 86.4% average recall, against 83.52% in the paper's Table I (per
object within -1.9 to +6.6 points). The default demo runs the bundled example and 40 frames
(10 per object) in about 2 minutes: 85.0% recall, `[demo] RESULT: PASS`.

## Repository

- `src/perception` (catkin package `icra20_manipulation_pose`): `Hand.cpp` (URDF hand model,
  PSO finger matching), `PoseEstimator.cpp` (Super4PCS hypotheses, clustering, ICP,
  collision/non-touching and render pruning, selection), apps `main_realdata_auto` (one frame),
  `run_real_all` (dataset loop with hard-coded paths), `computePPF`.
- `src/depth_sim` (`bowen_depth_sim`): GLUT/GLEW OpenGL depth renderer.
- `src/OpenGR_4pcs`: vendored OpenGR/Super4PCS (headers only used).
- `config_autodataset.yaml`: parameters plus absolute paths of the author's machine;
  `example/`: one real frame (ellipse, no GT); `scripts/eval_all.py`: ADI recall (open3d).
- No Dockerfile, no tests. Build with `catkin_make` on Kinetic + PCL 1.9.

## Steps

1. Checked the data links on archive.cs.rutgers.edu: meshes (168 MB), real data (420 MB) and
   synthetic data (3.4 GB) are all still online. Downloaded meshes and real data.
2. Chose `ros:melodic-perception-bionic` (PCL 1.8.1 from apt, pcl_ros consistent) instead of
   Kinetic + PCL 1.9 from source. `docker/build_ws.sh` patches only the in-image copy:
   relinks `src/CMakeLists.txt` (tracked symlink to `/opt/ros/kinetic/.../toplevel.cmake`),
   `find_package(PCL 1.9` -> `1.8`.
3. Build error: `MovingLeastSquares ... has no member named 'setNumberOfThreads'` (PCL 1.9 API)
   -> line removed (MLS runs single-threaded). Then link error `undefined reference to
   pcl::MovingLeastSquares<pcl::PointSurfel, pcl::PointSurfel>::process` -> include
   `pcl/surface/impl/mls.hpp` in Utils.cpp. Build then succeeds (~1 min compile).
4. First run hung: `ConfigParser` holds a `ros::NodeHandle` and calls `rosparam load` ->
   start `roscore` in the demo script. Then `opening failed: .../simulation_data/.../cam_in_world_pose.txt`
   (read and required even for real data) -> point it to an identity matrix file.
5. GLUT needs an X display: Xvfb with a 24-bit screen (a default Xvfb screen gives
   `freeglut ERROR: FBConfig with necessary capabilities not found`); Mesa 20 software GL 3.1.
6. Every run ends with SIGSEGV (or `corrupted size vs. prev_size` abort). gdb backtrace:
   `fgDeinitialize -> XCloseDisplay -> swrast_dri.so` from `__run_exit_handlers`, i.e. after
   `main` returned and all outputs were written. The demo runs the binary under `stdbuf -oL`
   (so "best tf" reaches the log) and judges success from `model2scene.txt`/`best.obj`.
7. Wrote `docker/adi_eval.py` (numpy-only port of `eval_all.py`/`eval_utils.adi`: 1 mm voxel
   downsampled model points, mean nearest-neighbour distance, recall at 5 mm) and
   `docker/run_demo.sh` (per-frame config generation from `config_autodataset.yaml`, example
   + evenly spaced frames per object, PASS if overall recall >= 0.5).
8. Ran the default demo (40 frames) and the full dataset (`N_PER_OBJECT=0`, 986 frames, ~42 min
   on 16 cores including evaluation).

## Result

Default demo (`docker run ...`, ~2 min):

```
[demo] example: pose found in 1.7 s (exit code 139); outputs best.obj hand.ply scene_normals.ply model2scene.txt
[demo] cylinder/recorded0/0: ok (2.3 s, exit code 139)
...
[eval] object=cuboid total=10 recall@5mm=0.800 mean_ADI=3.86 mm
[eval] object=cylinder total=10 recall@5mm=0.700 mean_ADI=4.26 mm
[eval] object=ellipse total=10 recall@5mm=0.900 mean_ADI=2.49 mm
[eval] object=tless3 total=10 recall@5mm=1.000 mean_ADI=2.68 mm
[eval] ALL total=40 recall@5mm=0.850
[demo] RESULT: PASS
```

Full real dataset (`-e N_PER_OBJECT=0 -e SKIP_EXAMPLE=1`), all 986 frames produced a pose,
mean 2.57 s per frame (process start to exit, CPU):

```
[eval] object=cuboid total=187 recall@5mm=0.770 mean_ADI=3.58 mm
[eval] object=cylinder total=295 recall@5mm=0.864 mean_ADI=2.75 mm
[eval] object=ellipse total=239 recall@5mm=0.874 mean_ADI=3.16 mm
[eval] object=tless3 total=265 recall@5mm=0.921 mean_ADI=2.39 mm
[eval] ALL total=986 recall@5mm=0.864
[demo] RESULT: PASS
```

| object | frames | paper (Table I, OURS) | replication |
|---|---|---|---|
| cylinder | 295 | 87.12 | 86.4 |
| cuboid | 187 | 72.19 | 77.0 |
| ellipse | 239 | 80.82 | 87.4 |
| tless3 | 265 | 93.96 | 92.1 |
| avg | 986 | 83.52 | 86.4 (frame-weighted) / 85.7 (object mean) |

The README notes that results vary between runs (randomness, parallelism) and can exceed the
paper because of the current sampling settings; our numbers match that.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/wenbowen123__icra20-hand-object-pose.git
cd wenbowen123__icra20-hand-object-pose
docker build --progress=plain -t osrr/wenbowen123__icra20-hand-object-pose:demo .
bash docker/fetch_data.sh <data> --real          # 168 MB + 420 MB
docker run --rm --name osrr_icra20hop -e NVIDIA_VISIBLE_DEVICES=void \
  -v <data>:/data -v <out>:/out osrr/wenbowen123__icra20-hand-object-pose:demo
# whole dataset (~40 min on 16 cores):
docker run --rm --name osrr_icra20hop -e NVIDIA_VISIBLE_DEVICES=void -e N_PER_OBJECT=0 -e SKIP_EXAMPLE=1 \
  -v <data>:/data -v <out>:/out osrr/wenbowen123__icra20-hand-object-pose:demo
```

Outputs per frame in `<out>/real/<object>/<recording>/<index>/` (`best.obj`, `hand.ply`,
`scene_normals.ply`, `model2scene.txt`, `log.txt`); `<out>/eval.txt` has the ADI scores.

## Limitations / notes

- CPU only: the renderer is GLUT/GLX, so it uses Xvfb + Mesa llvmpipe/swrast; the GPU is not
  used (no CUDA code). The paper's ~580 ms per frame (Table III) is not comparable with our
  2.6 s, which includes process start, model/PPF loading and software rendering per frame.
- PCL 1.8.1 instead of 1.9: MLS normal estimation runs single-threaded and its template is
  compiled from the header; no algorithmic change.
- Exit-time segfault in freeglut/Mesa teardown on every run (after outputs are written); it
  is an environment issue (software GL), not in the method, but makes the exit code useless.
- Only `main_realdata_auto` is used; `run_real_all` (hard-coded paths, same steps) and the
  synthetic dataset (3.4 GB, > 2 GB limit) were not run. `computePPF` not exercised (PPF files
  are shipped with the meshes).
- `adi_eval.py` reimplements `eval_all.py` without open3d/scipy; the voxel grid origin may
  differ slightly from open3d's, negligible for a mean-distance metric.
