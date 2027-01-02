# 시뮬레이션과 실제의 차이 기록

실제 로봇에서 시뮬레이션과 다르게 나온 것을 발견한 날짜순으로 적습니다. 값은 `tb3p_bringup/config/real.yaml`에 반영하고, 영향과 대응은 이 표에서 추적합니다.

| 날짜 | 항목 | 시뮬레이션 | 실제 | 영향 | 대응 |
| --- | --- | --- | --- | --- | --- |
| 2027-01-01 | 바퀴 간격 | 0.160 m (모델과 같음) | LiDAR 회전각으로 맞추면 0.1642 / 0.1646 m (+2.6–2.9 %, 평균 반지름 공칭 가정), 좌우 반지름 비 1.00 ± 0.002 | 공칭이면 오도메트리가 회전을 약 2.7 % 크게 셈 (90°에 2.4°). LiDAR 손-눈 회전각 차이 0.81° → 0.63° | real.yaml calibration_results.lidar_base.wheels_from_lidar에 기록, UMBmark로 확인 후 wheels 반영 |
| 2027-01-01 | 컴퓨터 간 통신 (멀티캐스트) | 한 컴퓨터 안 | Wi-Fi 절전을 꺼도 공유기가 RPi→Jetson 멀티캐스트를 흘림 (`ros2 multicast send/receive` 실패), Jetson에서 RPi 토픽이 하나도 안 보임 | 자동 discovery 실패 | `ROS_STATIC_PEERS`로 상대 IP를 직접 지정 (Jetson: RPi IP, RPi: Jetson IP, ~/.bashrc). IP가 바뀌면 깨지므로 공유기 DHCP 예약 필요 |
| 2027-01-01 | LiDAR 스캔 휨 | Gazebo LiDAR는 한순간에 모든 빔을 찍음 | LDS-03은 한 바퀴에 약 0.1 s. 1 rad/s로 돌면 첫 빔과 끝 빔이 약 6° 어긋남. 손-눈 잔차 3.7–4.0 mm(시뮬레이션 0.5 mm), 회전각 차이 0.8–0.9°가 시각 보정으로 안 줄어듦 | 가짜 데이터에서 휨을 두면 LiDAR yaw가 약 0.7° 끌려감 | lidar_base_calib.py가 오도메트리로 빔마다 휨을 펴고(de-skew), 빔 찍는 순서(+/−)는 회전각이 가장 잘 맞는 쪽으로 고름. 바퀴 간격·좌우 반지름 비도 LiDAR 회전각으로 맞춤 |
| 2027-01-01 | 장애물 보기 (돌아다니기) | turtlebot3_world 벽·기둥은 LiDAR 높이보다 높음 | LiDAR가 바닥에서 0.29–0.31 m에 있어 그보다 낮은 물건(침대 밑 틈, 낮은 상자, 케이블, 문턱, 의자 다리 사이)은 스캔에 안 보임 | 혼자 돌아다니는 스크립트가 낮은 물건에 부딪히거나 올라탈 수 있음 | lidar_base_collect.py 실행 전 바닥의 낮은 물건을 치우고, 벽·가구(0.3 m보다 높은 것)로 둘러싼 곳에서 곁에서 지켜본다 (Ctrl+C = 정지) |
| 2026-12-31 | 바퀴 최고 속도 | 제한 없음 | Burger 바퀴는 약 0.22 m/s까지. 원 돌기 v 0.2 m/s, ω 1.2 rad/s는 바깥 바퀴 0.30 m/s라 한계에 걸려 옆 가속도 v·ω가 0.24가 아니라 0.10 m/s², 원 하나가 한 바퀴도 안 됨 | 원 돌기 yaw가 ±10° 이상 흩어짐, 좌우 비대칭으로 동작 중 방향이 90–120° 틀어짐 | imu_mount_collect `--real`에서 바퀴 0.20 m/s 넘는 설정 거부, 실제 권장 v 0.1, ω 1.0 |
| 2026-12-31 | 몸체 IMU 가속도 바이어스 | 바이어스 없음 | 정지 중 |g| 10.45–10.46 m/s² (9.81보다 6.6% 큼), 중력으로 본 기울기가 회전 중 자이로 축보다 roll·pitch 약 1° 큼 (x, y 약 0.2 m/s² 몫) | 중력으로 구한 IMU 장착 roll·pitch가 1° 치우침 (180° 돌기로도 안 지워짐: 바이어스는 IMU에 붙어 있음) | imu_mount_calib `--up-from gyro`: 회전·원 돌기 중 자이로 축(바닥 법선)으로 위 방향. 두 실행이 0.1° 안에서 일치 |
| 2026-12-31 | 몸체 IMU로 yaw 장착 각도 | 원 돌기로 0.05° | 20 Hz에 움직일 때 가속도 진동 약 1 m/s², 옆 가속도는 바퀴 한계로 0.1 m/s²대 → 원 20개로 yaw 1σ 약 10° | 가속도로는 yaw를 쓸 만큼 못 정함. 몸체 IMU는 자이로 z(방향 변화)로 쓰므로 영향 작음 | roll·pitch(자이로 z축 방향)만 확정, yaw는 공칭 0 + 불확실성 기록 |
| 2026-12-31 | 시계 | 시뮬레이션 시각 (모두 같은 시계) | Jetson은 시계 배터리가 없어 켜질 때 1970년으로 시작하고, Wi-Fi로 NTP를 받은 뒤 2026년으로 뜀. 그 사이 git pull 인증서 실패, 빌드 시계 어긋남, launch 로그 폴더 1969년, ROS 시각 수십 초 | 1970년 시각이 찍힌 메시지는 RPi 메시지와 맞출 수 없음 (시간 동기화 실험에 치명적) | launch 전 두 컴퓨터 모두 `timedatectl`에서 synchronized: yes 확인. 나중에 시계 배터리, 시간 동기화 실험 때 chrony |
| 2026-12-31 | 전력 | 없음 | Jetson 15 W 모드 + 카메라 부하에서 tegrastats VDD_IN 5.4 W, 파워뱅크 % 감소로는 약 12–15 W | VDD_IN만 보면 배터리 시간을 2배 넘게 과대평가 | 배터리 시간은 실제 % 감소로 잼: 약 2.5시간 (real.yaml power) |
| 2026-12-31 | 바닥 기울기 | 완전히 평평 | 실제 바닥은 조금 기움. 정지 중력은 바닥 기울기만큼 섞이고, 원을 돌면 중력의 바닥 방향 몫이 몸 기준으로 함께 돌아 옆 가속도 평균에 섞임 (합성 데이터: 0.6° 기울기에서 yaw 0.5° 치우침) | Gazebo에서 맞던 IMU 장착 추정이 실제에서 치우칠 수 있음 | imu_mount: `--flip`(같은 자리 180° 돌고 한 번 더 정지)으로 바닥 기울기 지우기 + 원 돌기는 정수 바퀴만 평균 |
| 2026-12-30 | 센서 높이 (마스트) | 층 1개 모델: LiDAR 0.219, 카메라 0.145 m | 층 2개로 조립: LiDAR 0.292 m(+73 mm, LDS-03 가운데 실측, 원래 Burger 0.172는 LDS-01 기준), 카메라 (0.0495, 0, 0.194) m (카메라 바닥 204 mm 실측). 기존 판 높이는 CAD와 1.3 mm 차 (12-30 첫 측정은 자 끝 여백으로 4 mm 낮았음). 몸은 뒤로 0.44° 기움 | 공칭값·시뮬레이션 모델 변경 (이전 시뮬레이션 결과는 층 1개 기준) | calibration.yaml, tb3p_mast xacro, sim_truth(같은 차이 유지), lidar_cam 월드 보드 높이 0.306 m |
| 2026-12-30 | LiDAR 스캔 점 개수 | 매번 같음 | LDS-03은 스캔마다 399–401개로 달라짐, range_min 0.10 m | 점 개수가 고정이라고 가정한 코드는 인덱스 오류 (실제로 겪음) | 스캔마다 자기 `ranges` 길이와 `angle_min`·`angle_increment`로 각도 계산 |
| 2026-12-30 | 컴퓨터 간 통신 (이더넷) | 네트워크 없음 | Jetson에 RPi로 가는 이더넷을 꽂자 멀티캐스트가 이더넷으로만 나가 개발 PC(유선, 공유기 경유)가 로봇 노드를 못 봄. Jetson–RPi끼리는 보임 | 개발 PC에서 모니터링·RViz 불가 | 이더넷은 당분간 뽑아 둠. 쓸 때는 두 컴퓨터에 유선 전용 IP(기본 경로 없음)를 정한 뒤 확인 |
| 2026-12-23 | 몸체 자이로 출력 | 흰 노이즈만 더한 연속값 | OpenCR 펌웨어가 최근 3개 평균 후 \|값\| ≤ 3 LSB(0.0032 rad/s, 0.18°/s)이면 0으로 만듦. 정지 시 z 100%, x 93.7%, y 32.3%가 정확히 0, 0이 아닌 최소 출력 0.00426 rad/s | 느린 회전(< 0.18°/s)과 그만한 바이어스 변화가 안 보임. Allan N, K를 정할 수 없음. 시작 시 자이로 보정 중 흔들리면 남은 z 바이어스가 문턱을 넘어 정지 중에도 방향이 흐를 수 있음 (12-18 관측과 맞음) | 회전 실험은 문턱보다 충분히 빠르게(≥ 0.3 rad/s). launch 직후 약 5 s 로봇을 건드리지 않음. real.yaml에 `gyro_deadband` 기록 |
| 2026-12-23 | 몸체 가속도 노이즈 | 데이터시트 2.256e-3 m/s²/√Hz | 50 Hz DLPF 출력을 20 Hz로 받아 앨리어싱: y축 3.87e-3 (예측 4.2e-3). x, z는 τ 1–10 s에 느린 흔들림이 더해짐 | 데이터시트 값으로는 노이즈를 과소평가 | real.yaml에 실효값(보수적 상한) 기록. 1초 평균 흔들림 4–8e-3 m/s²(중력 방향 0.02–0.05°)이라 장착 기울기 추정에는 충분 |
| 2026-12-23 | D435i IMU 노이즈·주기 | 데이터시트 값, 200 Hz | 노이즈 밀도는 데이터시트의 0.4–0.7배, 랜덤 워크 측정. 샘플 주기는 Jetson 시계로 199.87 Hz (0.064% 느림, 4.88 h에 빠진 샘플 4개) | Kalibr 임시 랜덤 워크가 3–10배 컸음. 두 시계 속도 차이는 시간 동기화 실험의 근거 | `kalibr_imu_d435i_real.yaml`에 실측값 |
| 2026-12-19 | 컴퓨터 간 통신 | 한 컴퓨터 안 (네트워크 없음) | RPi·Jetson이 Wi-Fi로 연결. Jetson Wi-Fi 절전(`Power save: on`)이 켜져 있으면 멀티캐스트 discovery가 실패해 서로의 노드가 안 보임 (ping, `ros2 multicast` 단발 테스트는 통과) | 두 컴퓨터 사이 토픽·TF 전달 안 됨, 켜져 있으면 지연·끊김 위험 | 양쪽 Wi-Fi 절전 영구 끄기: Jetson은 NetworkManager `wifi.powersave = 2`, RPi는 부팅 시 `iw dev wlan0 set power_save off`를 실행하는 systemd 서비스 |
| 2026-12-19 | 카메라 내부 TF | URDF(realsense2_description)가 공칭값으로 정의 | realsense 노드가 공장 보정값으로 같은 프레임을 방송 | TF 중복 | URDF는 `camera_link`까지(`sim:=false`), 그 아래는 드라이버의 공장 보정 TF 사용 (`jetson.launch.py`) |
| 2026-12-19 | robot_state_publisher | tb3p URDF 하나 | RPi bringup이 TurtleBot3 기본 URDF도 방송 | `base_link`, `base_scan` 등 TF 중복 | RPi는 `rpi.launch.py`(robot_state_publisher 없음), Jetson이 tb3p URDF로 발행 |
| 2026-12-19 | D435i IMU 공장 보정 | 이상적인 IMU | 공장 보정 없음 ("IMU Calibration is not available") | 축 정렬·스케일 오차가 그대로 들어감 | R1 Allan 분산 + Kalibr 카메라–IMU로 추정 |
| 2026-12-19 | D435i IMU 읽기 | Gazebo 플러그인 | Jetson 커널에 HID 센서 드라이버가 없어 기본 SDK로는 IMU 꺼짐 | IMU 없이는 카메라–IMU 캘리브레이션 불가 | librealsense를 RSUSB + CUDA로 소스 빌드 → 200 Hz |
| 2026-12-19 | D435i 연결 | 항상 USB 3 | 케이블 접촉이 나쁘면 USB 2.1로 붙어 15 Hz | 프레임 절반, 해상도 제한 | 실행 전 `rs-enumerate-devices`로 USB 3.2 확인 |
| 2026-12-18 | 몸체 IMU 주기 | 200 Hz | **20 Hz** (RPi에서 직접 측정, 파라미터 없음) | IMU 장착·시간 오프셋 추정의 데이터 수 1/10, 샘플당 노이즈 σ 환산값 변경 | 실제 추정 스크립트 입력 주기 확인, real.yaml `imu_noise.base_imu.rate: 20` |
| 2026-12-18 | 몸체 IMU 간격 | 일정 | 40–63 ms, 표준편차 6.5 ms | 시간 오프셋 추정 정확도 저하 가능 | 시간 동기화 실험에서 지터 영향 측정 |
| 2026-12-18 | 정지 중 오도메트리 방향 | 0 | 0.003 rad/s 회전, 시작 직후 약 0.5° | diff_drive_controller가 `use_imu: true`라 자이로 바이어스가 방향 오차로 쌓임 | R1 Allan 분산으로 바이어스 측정 |

## 시뮬레이션과 같았던 것

| 항목 | 값 |
| --- | --- |
| `/scan` | 10 Hz |
| `/cmd_vel` 타입 | `geometry_msgs/msg/TwistStamped` |
| 카메라 토픽 이름 | `/camera/camera/...` (시뮬레이션 bridge가 realsense-ros 이름을 그대로 씀) |
| D435i 컬러·깊이 | 30 Hz |
| D435i IMU (합친 토픽) | 200 Hz |

## 실제 구성 동작 확인 (2026-12-21)

RPi `rpi.launch.py` + Jetson `jetson.launch.py`를 띄우고 Jetson에서 측정했습니다.

| 확인 | 결과 |
| --- | --- |
| 노드 | `/turtlebot3_node`, `/diff_drive_controller`, `/lidar_node` (RPi) + `/robot_state_publisher`, `/camera/camera` (Jetson), robot_state_publisher 하나 |
| `/imu` (RPi → Jetson, Wi-Fi) | 19.9 Hz, 간격 39–64 ms, 표준편차 6.9 ms (RPi에서 직접 잰 값과 같음) |
| `/scan` (RPi → Jetson, Wi-Fi) | 10.0 Hz, 간격 96–103 ms, 표준편차 1.8 ms |
| `/camera/camera/imu` (Jetson) | 200.0 Hz, 간격 4–6 ms, 표준편차 0.2 ms |
| TF `base_link` → `camera_color_optical_frame` | (0.061, 0.033, 0.158) m, RPY (−89.85°, −0.39°, −90.03°): URDF 장착값 + 공장 보정 TF가 한 줄로 연결됨 |

## IMU 노이즈 실측 (R1, 2026-12-23)

정지 상태로 밤새 녹화하고 `allan_variance.py --skip 1800`(앞 30분 예열 제외)으로 분석했습니다. 값은 세 축 중 가장 큰 값입니다.

| IMU | 녹화 | 노이즈 밀도 N (gyro / accel) | 랜덤 워크 K (gyro / accel) | 비고 |
| --- | --- | --- | --- | --- |
| D435i (`/camera/camera/imu`) | 4.88 h, 199.87 Hz | 1.64e-4 rad/s/√Hz / 8.80e-4 m/s²/√Hz | 9.85e-7 rad/s²/√Hz / 3.23e-5 m/s³/√Hz | 전형적인 Allan 곡선. 예열을 자르기 전보다 x축 K가 30–40% 작아짐 |
| 몸체 (`/imu`) | 7.60 h, 20.000 Hz, 빠진 샘플 0 | 정할 수 없음 (데드밴드) / 2.0e-2 (보수적 상한) | 정할 수 없음 / 9.6e-5 (상한) | 위 표의 데드밴드·앨리어싱 항목 참고 |

녹화하며 배운 것
- launch와 녹화를 **둘 다** tmux 안에서 실행한다. 카메라 launch가 SSH 창에서 돌다가 04:55에 SSH 세션이 닫히며 함께 종료됐다 (녹화는 tmux에 있어 살아 있었지만 데이터가 끊김).
- 예열 30분은 launch를 띄운 뒤부터 센다. 녹화 직전에 launch를 다시 띄우면 예열이 사라진다.
- 밤새 녹화는 로봇을 12 V 어댑터로 켠다 (배터리는 약 2시간).
