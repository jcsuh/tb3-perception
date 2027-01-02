#!/usr/bin/env python3
"""
LiDAR·카메라 -> 몸 캘리브레이션 재료를 돌아다니며 모은다 (세션 24).

로봇은 drift_experiment.py와 같은 방식으로 장애물을 피하며 좌우로 흔들며 돌아다닌다.
  - 앞으로 가기: LiDAR에 비스듬히 보이는 정도 -> LiDAR yaw
  - 돌기: LiDAR가 회전 중심 둘레로 그리는 원 -> LiDAR 위치 (x, y)
  - 깊이 영상의 바닥 -> 카메라 기울기와 높이
  - (선택) --stop-time > 0이면 --stop-every초마다 멈추고, 멈춘 1.5초 뒤부터 0.5초마다 깊이 영상을 더
    저장한다. 세션 24에서 달릴 때와 서 있을 때의 바닥 결과가 같음을 확인해서 기본은 멈추지 않는다
기록: /scan (전부), /joint_states 바퀴 각도, 깊이 영상 (--depth-period초마다 한 장, 픽셀 --stride개마다
하나만 저장해 용량을 줄임), 깊이 camera_info, (시뮬레이션) /truth/odom (나중 확인용)
LiDAR 스캔 매칭에 벽과 기둥이 필요해서 turtlebot3_world(기본 월드)에서 한다.

결과: NPZ 하나 (기본 ~/lidar_base_data/session24.npz), 기본 3분
분석: lidar_base_calib.py

사용 예 (sim.launch.py 실행 중, turtlebot3_world):
  python3 lidar_base_collect.py
실제 로봇 (rpi.launch.py + jetson.launch.py 실행 중, 벽과 가구가 있는 방, Jetson에서 실행):
  python3 lidar_base_collect.py --real --out ~/lidar_base_data/real01.npz
  --real: 벽시계, 바퀴 한계(0.20 m/s) 안으로 속도를 줄인다 (원 돌기는 ω를 지키고 v를 줄임).
  깊이 영상을 받으므로 Jetson에서 실행한다 (개발 PC면 Wi-Fi로 초당 약 24 MB). 카메라 없이 LiDAR만
  모으려면 --no-depth (개발 PC에서도 됨).
  LDS-03은 스캔마다 점 개수가 399-401개로 달라서 스캔별 각도(angle_min, angle_increment)도 저장한다
"""
import argparse
import json
import os

from drift_experiment import Wander
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan

DEPTH = '/camera/camera/depth/image_rect_raw'


WHEEL_MAX = 0.20       # 실제 Burger 바퀴 최고 선속도 0.22 m/s에서 여유를 둔 값
HALF_TRACK = 0.08      # 바퀴 간격의 절반 (m)


def limit_wheels(v, w, wheel_max=WHEEL_MAX):
    """바깥 바퀴 = |v| + |ω|·0.08 이 wheel_max를 넘지 않게: 회전은 지키고 전진 속도를 줄인다."""
    w = max(-wheel_max / HALF_TRACK, min(wheel_max / HALF_TRACK, w))
    v_max = max(0.0, wheel_max - abs(w) * HALF_TRACK)
    return max(-v_max, min(v_max, v)), w


def stamp(msg):
    """메시지 시각 (s)."""
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def depth_array(m, stride):
    """sensor_msgs/Image (32FC1 m 또는 16UC1 mm) -> 깊이 m, 픽셀 stride개마다 하나 (float32)."""
    if m.encoding == '32FC1':
        img = np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.step // 4)
    elif m.encoding == '16UC1':
        img = np.frombuffer(m.data, dtype=np.uint16).reshape(m.height, m.step // 2)
        img = np.where(img > 0, img / 1000.0, np.nan)
    else:
        raise ValueError(f'모르는 깊이 형식 {m.encoding}')
    return np.ascontiguousarray(img[::stride, :m.width:stride], dtype=np.float32)


class Collector(Node):
    """돌아다니며 스캔, 바퀴, 깊이 영상을 모은다."""

    def __init__(self, args):
        super().__init__('lidar_base_collect',
                         parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL,
                                                        not args.real)])
        self.args = args
        self.wander = Wander(args.seed)
        self.joint, self.truth, self.scan_t, self.scan_r = [], [], [], []
        self.scan_amin, self.scan_inc = [], []
        self.scan_timing = []        # (time_increment, scan_time): 빔 사이·한 바퀴 시간 (드라이버가 주면)
        self.depth, self.depth_t = [], []
        self.scan_info, self.k, self.last_scan = None, None, None
        self.t0, self.done, self.last_depth = None, False, -1e9
        self.last_wait_log = -1e9
        self.stopped_since = None         # 멈춘 시각 (달리는 중이면 None)
        sensor = qos_profile_sensor_data
        self.create_subscription(LaserScan, '/scan', self.on_scan, sensor)
        self.create_subscription(JointState, '/joint_states', self.on_joint, sensor)
        if not args.no_depth:          # 구독만 해도 영상이 전송되므로 안 쓸 때는 구독하지 않는다
            self.create_subscription(Image, DEPTH, self.on_depth, sensor)
            self.create_subscription(CameraInfo, DEPTH.rsplit('/', 1)[0] + '/camera_info',
                                     self.on_info, sensor)
        self.create_subscription(Odometry, '/truth/odom', self.on_truth, sensor)
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.create_timer(0.05, self.on_tick)

    def on_scan(self, m):
        if self.scan_info is None:
            self.scan_info = {'angle_min': m.angle_min, 'angle_increment': m.angle_increment}
        self.last_scan = (list(m.ranges), m.angle_min, m.angle_increment)
        if self.t0 is not None and not self.done:
            self.scan_t.append(stamp(m))
            self.scan_r.append(np.asarray(m.ranges, dtype=np.float32))
            self.scan_amin.append(m.angle_min)
            self.scan_inc.append(m.angle_increment)
            self.scan_timing.append((m.time_increment, m.scan_time))

    def on_joint(self, m):
        try:
            i, j = m.name.index('wheel_left_joint'), m.name.index('wheel_right_joint')
        except ValueError:
            return
        if self.t0 is not None and not self.done:
            self.joint.append((stamp(m), m.position[i], m.position[j]))

    def on_info(self, m):
        self.k = [float(v) for v in m.k]

    def on_depth(self, m):
        t = stamp(m)
        if self.t0 is None or self.done:
            return
        settled = self.stopped_since is not None and t - self.stopped_since > 1.5
        if t - self.last_depth < (0.5 if settled else self.args.depth_period):
            return
        self.depth.append(depth_array(m, self.args.stride))
        self.depth_t.append(t)
        self.last_depth = t

    def on_truth(self, m):
        if self.t0 is not None and not self.done:
            p, q = m.pose.pose.position, m.pose.pose.orientation
            self.truth.append((stamp(m), p.x, p.y, q.x, q.y, q.z, q.w))

    def send(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x = float(v)
        msg.twist.angular.z = float(w)
        self.pub.publish(msg)

    def on_tick(self):
        if self.done:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        if t <= 0 or self.last_scan is None or (self.k is None and not self.args.no_depth):
            if t > 0 and t - self.last_wait_log > 3.0:     # 무엇을 기다리는지 3초마다 알림
                missing = [name for name, ok in (
                    ('/scan', self.last_scan is not None),
                    (DEPTH.rsplit('/', 1)[0] + '/camera_info',
                     self.args.no_depth or self.k is not None)) if not ok]
                self.get_logger().info(f'기다리는 중: {", ".join(missing)} 아직 안 들어옴 '
                                       '(깊이가 안 나오면 --no-depth로 스캔·바퀴만 모을 수 있음)')
                self.last_wait_log = t
            return
        if self.t0 is None:
            self.t0 = t
            self.get_logger().info(f'스캔·깊이 수신 확인, {self.args.duration:.0f}초 돌아다니며 기록')
        tau = t - self.t0
        if tau < 2.0:                       # 처음 2초는 정지 (기록 시작 정렬)
            self.send(0.0, 0.0)
            return
        if tau > self.args.duration + 2.0:
            self.send(0.0, 0.0)
            self.done = True
            return
        cycle = self.args.stop_every + self.args.stop_time
        if self.args.stop_time > 0 and (tau - 2.0) % cycle >= self.args.stop_every:
            if self.stopped_since is None:
                self.stopped_since = t
            self.send(0.0, 0.0)
            return
        self.stopped_since = None
        v, w = self.wander.step(t, self.last_scan)
        self.send(*(limit_wheels(v, w) if self.args.real else (v, w)))


def main():
    """명령줄에서 실행할 때의 시작점."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--duration', type=float, default=180.0, help='돌아다니는 시간 (s)')
    ap.add_argument('--depth-period', type=float, default=3.0, help='깊이 영상 저장 간격 (s)')
    ap.add_argument('--stride', type=int, default=4, help='깊이 영상 픽셀 간격 (용량 줄이기)')
    ap.add_argument('--stop-every', type=float, default=12.0, help='이만큼 달린 뒤 멈춤 (s)')
    ap.add_argument('--stop-time', type=float, default=0.0, help='멈추는 시간 (s, 0 = 안 멈춤)')
    ap.add_argument('--seed', type=int, default=24, help='돌아다니기 무작위 씨앗')
    ap.add_argument('--real', action='store_true',
                    help='실제 로봇: 벽시계, 바퀴 한계 안으로 속도 제한')
    ap.add_argument('--no-depth', action='store_true', help='깊이 영상 없이 스캔·바퀴만')
    ap.add_argument('--out', default=os.path.expanduser('~/lidar_base_data/session24.npz'))
    args = ap.parse_args()
    rclpy.init()
    node = Collector(args)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    for _ in range(5):
        node.send(0.0, 0.0)
    if not node.scan_t or (not node.depth and not args.no_depth):
        raise SystemExit('기록이 비어 있음 (시뮬레이션이나 카메라가 켜져 있나?)')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = {'scan': node.scan_info, 'K': node.k, 'stride': args.stride,
            'duration': args.duration, 'seed': args.seed, 'real': args.real}
    # 스캔마다 점 개수가 다를 수 있어(LDS-03) 가장 긴 것에 맞춰 NaN으로 채운다
    n_max = max(len(r) for r in node.scan_r)
    scan_r = np.full((len(node.scan_r), n_max), np.nan, dtype=np.float32)
    for i, r in enumerate(node.scan_r):
        scan_r[i, :len(r)] = r
    np.savez_compressed(args.out, meta=json.dumps(meta), joint=np.array(node.joint),
                        scan_t=np.array(node.scan_t), scan_r=scan_r,
                        scan_amin=np.array(node.scan_amin), scan_inc=np.array(node.scan_inc),
                        scan_timing=np.array(node.scan_timing),
                        depth=np.array(node.depth), depth_t=np.array(node.depth_t),
                        truth=np.array(node.truth))
    print(f'saved {args.out}: 스캔 {len(node.scan_t)}개, 바퀴 {len(node.joint)}개, '
          f'깊이 영상 {len(node.depth)}장')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
