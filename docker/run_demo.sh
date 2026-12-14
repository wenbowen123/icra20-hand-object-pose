#!/bin/bash
# Headless demo for icra20-hand-object-pose.
#  1. Runs main_realdata_auto on the bundled example (example/*7*, ellipse
#     grasped by a Yale T42 hand) and checks that best.obj/model2scene.txt
#     are written.
#  2. If /data/auto_collect exists (real-world dataset with refined GT),
#     runs N_PER_OBJECT samples per object and scores them with the paper's
#     ADI metric (recall at 5 mm, as scripts/eval_all.py).
# Needs /data/meshes (docker/fetch_data.sh). Outputs go to /out.
# Env: N_PER_OBJECT (default 10; 0 = all 986 samples), MIN_RECALL (default 0.5), OBJECTS (default "cylinder cuboid ellipse tless3"),
#      SKIP_EXAMPLE=1, TIMEOUT_PER_SAMPLE (s, default 300).
set -u
source /ws/devel/setup.bash
DATA=${DATA:-/data}
OUT=${OUT:-/out}
N_PER_OBJECT=${N_PER_OBJECT:-10}
OBJECTS=${OBJECTS:-"cylinder cuboid ellipse tless3"}
MIN_RECALL=${MIN_RECALL:-0.5}
TMO=${TMO:-${TIMEOUT_PER_SAMPLE:-300}}
BIN=/ws/devel/lib/icra20_manipulation_pose/main_realdata_auto
MEDIA=/media/bowen/e25c9489-2f57-42dd-b076-021c59369fec

if [ ! -f "$DATA/meshes/hand_T42b.urdf" ]; then
  echo "[demo] ERROR: $DATA/meshes not found; run docker/fetch_data.sh <data> and mount it at /data"
  echo "[demo] RESULT: FAIL"; exit 1
fi
mkdir -p "$OUT"

# ConfigParser uses ros::NodeHandle + 'rosparam load': needs a ROS master
roscore >"$OUT/roscore.log" 2>&1 &
for i in $(seq 30); do rosparam list >/dev/null 2>&1 && break; sleep 1; done

# Xvfb for the GLUT/GLEW depth renderer (Mesa software GL)
Xvfb :77 -screen 0 1024x768x24 >"$OUT/xvfb.log" 2>&1 &
export DISPLAY=:77
sleep 2

# The real-data path still reads the simulation-only cam_in_world file: give it identity
printf '1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n' > "$OUT/identity.txt"

ppf_name() { [ "$1" = cuboid ] && echo ppf_cuboid || echo "ppf_$1"; }

# make_cfg <out_dir> <rgb> <depth> <palm_in_base> <arm_left> <object>
make_cfg() {
  local od=$1 ob=$6
  mkdir -p "$od"
  sed -e "s#$MEDIA/catkin_ws/src/icra20_manipulation_pose/meshes/#$DATA/meshes/#g" \
      -e "s#^out_dir:.*#out_dir: $od#" \
      -e "s#^rgb_path:.*#rgb_path: $2#" \
      -e "s#^depth_path:.*#depth_path: $3#" \
      -e "s#^palm_in_baselink:.*#palm_in_baselink: $4#" \
      -e "s#^leftarm_in_base:.*#leftarm_in_base: $5#" \
      -e "s#^model_name:.*#model_name: $ob#" \
      -e "s#^object_model_path:.*#object_model_path: $DATA/meshes/$ob.ply#" \
      -e "s#^object_mesh_path:.*#object_mesh_path: $DATA/meshes/raw/$ob.obj#" \
      -e "s#^ppf_path:.*#ppf_path: $DATA/meshes/$(ppf_name $ob)#" \
      -e "s#^cam_in_world:.*#cam_in_world: $OUT/identity.txt#" \
      -e "s#^handbase_in_world:.*#handbase_in_world: $OUT/identity.txt#" \
      /ws/config_autodataset.yaml > "$od/config.yaml"
}

run_one() {  # run_one <out_dir>; returns 0 if the pose and the output files were written
  # Note: the binary segfaults during process teardown (after all outputs are
  # written); so success is judged by the output files, and the exit code is logged.
  local od=$1 t0 t1 rc
  rm -f "$od/model2scene.txt" "$od/best.obj"
  t0=$(date +%s%N)
  timeout "$TMO" stdbuf -oL -eL "$BIN" "$od/config.yaml" > "$od/log.txt" 2>&1
  rc=$?
  t1=$(date +%s%N)
  echo "$(( (t1 - t0) / 1000000 ))" > "$od/time_ms.txt"
  echo "$rc" > "$od/exit_code.txt"
  [ $rc -ne 124 ] && [ -s "$od/model2scene.txt" ] && [ -s "$od/best.obj" ] && grep -q "best tf" "$od/log.txt"
}
secs() { awk '{printf "%.1f", $1/1000}' "$1/time_ms.txt"; }

PASS=1
if [ "${SKIP_EXAMPLE:-0}" != 1 ]; then
  E=/ws/example
  make_cfg "$OUT/example" $E/rgb7.png $E/depth7.png $E/palm_in_base7.txt $E/arm_left_link_7_t_7.txt ellipse
  echo "[demo] bundled example (ellipse, frame 7) ..."
  if run_one "$OUT/example"; then
    echo "[demo] example: pose found in $(secs $OUT/example) s (exit code $(cat $OUT/example/exit_code.txt)); outputs best.obj hand.ply scene_normals.ply model2scene.txt"
    echo "[demo] example model2scene:"; sed 's/^/    /' "$OUT/example/model2scene.txt"
  else
    echo "[demo] example FAILED; tail of log:"; tail -20 "$OUT/example/log.txt"; PASS=0
  fi
fi

if [ -d "$DATA/auto_collect" ]; then
  : > "$OUT/results.tsv"
  for ob in $OBJECTS; do
    mapfile -t ALL < <(ls "$DATA"/auto_collect/$ob/recorded*/rgb*.png | sort -V)
    n=${#ALL[@]}; [ "$n" -eq 0 ] && continue
    m=$N_PER_OBJECT; { [ "$m" -le 0 ] || [ "$m" -gt "$n" ]; } && m=$n
    for k in $(seq 0 $((m-1))); do
      rgb=${ALL[$(( k * n / m ))]}
      d=$(dirname "$rgb"); idx=$(basename "$rgb" .png); idx=${idx#rgb}
      rec=$(basename "$d")
      od="$OUT/real/$ob/$rec/$idx"
      make_cfg "$od" "$rgb" "$d/depth$idx.png" "$d/palm_in_base$idx.txt" "$d/arm_left_link_7_t_$idx.txt" $ob
      if run_one "$od"; then pred="$od/model2scene.txt"; st=ok; else pred=-; st=NO_POSE; fi
      echo "[demo] $ob/$rec/$idx: $st ($(secs "$od") s, exit code $(cat "$od/exit_code.txt"))"
      echo "$ob $pred $d/refined_gt/ob_in_cam$idx.txt" >> "$OUT/results.tsv"
    done
  done
  python /ws/docker/adi_eval.py "$DATA/meshes" "$OUT/results.tsv" | tee "$OUT/eval.txt"
  rec=$(sed -n 's/.*ALL total=[0-9]* recall@5mm=\([0-9.]*\).*/\1/p' "$OUT/eval.txt")
  awk -v r="${rec:-0}" -v m="$MIN_RECALL" 'BEGIN{exit !(r>=m)}' || { echo "[demo] overall recall ${rec:-?} < MIN_RECALL $MIN_RECALL"; PASS=0; }
else
  echo "[demo] /data/auto_collect not present: skipping GT evaluation (fetch_data.sh <data> --real)"
fi

[ $PASS = 1 ] && echo "[demo] RESULT: PASS" || echo "[demo] RESULT: FAIL"
