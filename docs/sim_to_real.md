# 시뮬레이션과 실제의 차이 기록

실제 로봇에서 시뮬레이션과 다르게 나온 것을 발견한 날짜순으로 적습니다. 값은 `tb3p_bringup/config/real.yaml`에 반영하고, 영향과 대응은 이 표에서 추적합니다.

| 날짜 | 항목 | 시뮬레이션 | 실제 | 영향 | 대응 |
| --- | --- | --- | --- | --- | --- |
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
