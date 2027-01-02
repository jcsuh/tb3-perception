#!/usr/bin/env bash
# 실제 D435i Kalibr: 녹화(bag) -> ROS 1 변환 -> IR 카메라 2개 내부·스테레오 -> 카메라-IMU.
#
# 사용 예 (개발 PC, Jetson에서 녹화한 폴더를 가져온 뒤):
#   kalibr_real.sh ~/kalibr_data/real01 0.0500
#     두 번째 값 = 인쇄한 태그 한 변을 자로 잰 값 (m). 안 주면 설계값 0.05
#
# 준비물:
#   docker 이미지 tb3p-kalibr (docker build -t tb3p-kalibr docker/kalibr)
#   rosbags-convert (pip install rosbags), ROS 2 Jazzy (ros2 bag info)
#
# 녹화 (Jetson, 시뮬레이션 세션 9와 같은 토픽):
#   ros2 launch tb3p_bringup jetson.launch.py initial_reset:=true color:=false depth:=false \
#       infra:=true emitter:=0 infra_profile:=848x480x15
#   ros2 bag record -o ~/kalibr_data/real01 /camera/camera/infra1/image_rect_raw \
#       /camera/camera/infra2/image_rect_raw /camera/camera/infra1/camera_info \
#       /camera/camera/infra2/camera_info /camera/camera/imu
#   보드는 밝은 곳 벽에 평평하게 고정하고, 로봇을 손으로 들어 0.5-1 m에서 60-90초 흔든다:
#   처음·끝 3초 정지, 그 사이 좌우·위아래·앞뒤 이동과 세 축 기울이기를 골고루 (보드가 화면에
#   대부분 보이게, 빠르게 휙 돌리면 영상이 번짐)
#
# 결과 (녹화 폴더 옆 <이름>_kalibr/):
#   rig-camchain.yaml          IR 카메라 2개 내부 파라미터 + 스테레오
#   rig-camchain-imucam.yaml   + 카메라 <- IMU 자세 (T_cam_imu), 시간 오프셋 (timeshift_cam_imu)
#   rig-results-*.txt          재투영 오차 등
set -euo pipefail
trap 'echo "실패: ${BASH_SOURCE[0]}의 $LINENO번째 줄. 로그 폴더: ${out:-없음}"' ERR

BAG=${1:?녹화 폴더를 주세요 (예: ~/kalibr_data/real01)}
TAG=${2:-0.05}
BAG=$(realpath "$BAG")
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=${BAG}_kalibr
IR1=/camera/camera/infra1/image_rect_raw
IR2=/camera/camera/infra2/image_rect_raw
IMU=/camera/camera/imu

[ -f "$BAG/metadata.yaml" ] || { echo "ros2 bag 폴더가 아님: $BAG"; exit 1; }
docker image inspect tb3p-kalibr > /dev/null 2>&1 || {
  echo "docker 이미지 tb3p-kalibr가 없음: docker build -t tb3p-kalibr $REPO/../docker/kalibr"; exit 1; }
mkdir -p "$out"

# 1) 녹화 점검: 길이, IMU 200 Hz, IR 영상 수
info=$(ros2 bag info "$BAG")
count() { echo "$info" | awk -v t="$1 " 'index($0, t) {for (i = 1; i <= NF; i++) if ($i == "Count:") print $(i + 1)}'; }
dur=$(echo "$info" | awk '/^Duration:/ {gsub("s", "", $2); print int($2)}')
n_imu=$(count "$IMU"); n_ir1=$(count "$IR1"); n_ir2=$(count "$IR2")
echo "[1] 녹화 ${dur}초: IMU ${n_imu:-0}개 ($(( ${n_imu:-0} / (dur > 0 ? dur : 1) )) Hz), IR1 ${n_ir1:-0}장, IR2 ${n_ir2:-0}장"
if [ "${dur:-0}" -lt 40 ]; then echo "녹화가 너무 짧음 (40초 이상, 권장 60-90초)"; exit 1; fi
if [ "${n_ir1:-0}" -lt 100 ] || [ "${n_ir2:-0}" -lt 100 ]; then echo "IR 영상이 부족함"; exit 1; fi

# 2) ROS 1 bag으로 변환 (Kalibr는 ROS 1)
if [ ! -f "$out/rig.bag" ]; then
  echo "[2] ROS 1 bag으로 변환"
  rosbags-convert --src "$BAG" --dst "$out/rig.bag" \
    --include-topic "$IR1" --include-topic "$IR2" --include-topic "$IMU" > "$out/convert.log" 2>&1
fi

# 3) 보드 (주석 없이, 태그 크기는 실측값) + IMU 노이즈 (정지 Allan 분산 값)
cat > "$out/target.yaml" << EOF
target_type: 'aprilgrid'
tagCols: 6
tagRows: 4
tagSize: $TAG
tagSpacing: 0.3
EOF
grep -v '^\s*#' "$REPO/config/kalibr_imu_d435i_real.yaml" | sed 's/\s*#.*$//' > "$out/imu.yaml"
echo "[3] 보드 태그 ${TAG} m, IMU 노이즈: $(grep -c density "$out/imu.yaml")개 값 ($REPO/config/kalibr_imu_d435i_real.yaml)"

kalibr() {
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e MPLBACKEND=Agg \
    -v "$out":/data tb3p-kalibr bash -c "source /catkin_ws/devel/setup.bash && $*"
}

# 4) IR 카메라 2개 내부 파라미터 + 스테레오 (초당 4장만 써서 빠르게)
if [ ! -f "$out/rig-camchain.yaml" ]; then
  echo "[4] $(date +%H:%M) Kalibr 카메라 (몇 분)"
  kalibr rosrun kalibr kalibr_calibrate_cameras --bag rig.bag --target target.yaml \
    --models pinhole-radtan pinhole-radtan --topics "$IR1" "$IR2" --bag-freq 4 \
    --dont-show-report > "$out/cameras.log" 2>&1
fi
grep -A3 -i "reprojection error" "$out"/rig-results-cam.txt | head -12 || true

# 5) 카메라-IMU (모든 영상, 10-30분)
if [ ! -f "$out/rig-camchain-imucam.yaml" ]; then
  echo "[5] $(date +%H:%M) Kalibr 카메라-IMU (10-30분)"
  kalibr rosrun kalibr kalibr_calibrate_imu_camera --bag rig.bag --target target.yaml \
    --cam rig-camchain.yaml --imu imu.yaml --dont-show-report > "$out/imucam.log" 2>&1
fi
echo "[결과] $out"
grep -A6 "T_ci:" "$out/rig-results-imucam.txt" | head -14 || true
grep -i "timeshift" "$out/rig-results-imucam.txt" || true
grep -A2 -i "reprojection error" "$out/rig-results-imucam.txt" | head -8 || true
rm -f "$out/rig.bag"
