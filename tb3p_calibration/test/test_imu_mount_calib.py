"""imu_mount_calib.py 시험 (세션 28): 실제 로봇처럼 20 Hz, 자이로 데드밴드, 기운 바닥에서도 맞는가."""
import importlib.util
import math
import os
import sys
import types

import numpy as np

_SCRIPTS = os.path.join(os.path.dirname(__file__), '..', 'scripts')
sys.path.insert(0, _SCRIPTS)          # imu_mount_calib이 같은 폴더의 wheel_odom을 불러온다


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_SCRIPTS, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_collect():
    """수집 스크립트의 시간표만 쓴다: ROS가 없어도 읽히게 ROS 모듈 자리에 빈 모듈을 둔다."""
    names = {'rclpy': [], 'rclpy.node': ['Node'], 'rclpy.parameter': ['Parameter'],
             'rclpy.qos': ['qos_profile_sensor_data'], 'geometry_msgs.msg': ['TwistStamped'],
             'nav_msgs.msg': ['Odometry'], 'sensor_msgs.msg': ['Imu', 'JointState']}
    saved = {}
    for mod, attrs in names.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            saved[mod] = types.ModuleType(mod)
            for a in attrs:
                setattr(saved[mod], a, type(a, (), {}))
            sys.modules[mod] = saved[mod]
    try:
        return _load('imu_mount_collect')
    finally:
        for mod in saved:
            sys.modules.pop(mod, None)


calib = _load('imu_mount_calib')
collect = _load_collect()

WHEELS = {'radius_left': 0.033, 'radius_right': 0.033, 'separation': 0.160}
LSB = 0.0010642                      # OpenCR 자이로 1 LSB (rad/s)


def rz(a):
    """Z축 회전 행렬."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def opencr_gyro(w_true, rng):
    """OpenCR 펌웨어처럼: 잡음 -> LSB 정수 -> 3개 평균 -> |값| <= 3 LSB 이면 0."""
    raw = np.round(w_true / LSB + rng.normal(0, 1.5, w_true.shape))
    avg = np.copy(raw)
    avg[2:] = np.trunc((raw[2:] + raw[1:-1] + raw[:-2]) / 3)
    avg[np.abs(avg) <= 3] = 0
    return avg * LSB


def synth(mount_rpy, body_tilt, floor_tilt, lever, rate=20.0, seed=0, n_arcs=10):
    """
    시간표대로 움직인 로봇의 IMU·바퀴 기록 (실제 로봇 흉내).

    바닥이 floor_tilt(roll, pitch)만큼 기울고, 몸은 바닥 위에서 body_tilt만큼 기울고,
    IMU는 몸에 mount_rpy로 붙어 있으며 회전 중심에서 lever(x, y)만큼 떨어져 있다.
    """
    rng = np.random.default_rng(seed)
    # 실제 로봇 권장 설정과 같게: --accel 0.5 --arcs 10 --flip
    plan = collect.schedule(20, 8, 0.5, 0.2, 3.0, 1.5, n_arcs=n_arcs, arc_speed=0.2,
                            arc_rate=1.2, arc_time=10.0, flip=True)
    dt_f = 0.001
    phases, ts, vs, ws = [], [], [], []
    t = 0.0
    for name, length, fn in plan:
        phases.append((name, t, t + length))
        for k in range(int(round(length / dt_f))):
            v, w = fn(k * dt_f)
            ts.append(t + k * dt_f)
            vs.append(v)
            ws.append(w)
        t += length
    ts, vs, ws = np.array(ts), np.array(vs), np.array(ws)
    psi = np.cumsum(ws) * dt_f
    acc_fwd = np.gradient(vs, dt_f)
    alpha = np.gradient(ws, dt_f)

    r_world_floor = calib.rot_y(floor_tilt[1]) @ calib.rot_x(floor_tilt[0])
    r_floor_base = calib.rot_y(body_tilt[1]) @ calib.rot_x(body_tilt[0])
    r_base_imu = calib.rpy_to_matrix(*mount_rpy)
    r_floor_imu0 = r_floor_base @ r_base_imu

    # IMU 샘플 시각: 20 Hz + 흔들림 6 ms (RPi가 받은 시각)
    t_imu = np.arange(0.0, ts[-1], 1.0 / rate) + rng.normal(0, 0.006, int(ts[-1] * rate) + 1)[
        :len(np.arange(0.0, ts[-1], 1.0 / rate))]
    t_imu = np.sort(np.clip(t_imu, 0, ts[-1] - dt_f))
    idx = np.searchsorted(ts, t_imu)
    acc, gyr_true = [], []
    for i in idx:
        c, s = math.cos(psi[i]), math.sin(psi[i])
        fwd, left = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
        p = rz(psi[i]) @ np.array([lever[0], lever[1], 0.0])
        a_floor = (acc_fwd[i] * fwd + vs[i] * ws[i] * left
                   + alpha[i] * np.array([-p[1], p[0], 0.0]) - ws[i] ** 2 * p)
        f_world = r_world_floor @ a_floor + np.array([0.0, 0.0, 9.81])
        r_world_imu = r_world_floor @ rz(psi[i]) @ r_floor_imu0
        acc.append(r_world_imu.T @ f_world)
        gyr_true.append(r_floor_imu0.T @ np.array([0.0, 0.0, ws[i]]))
    acc = np.array(acc) + rng.normal(0, 0.02, (len(idx), 3))
    gyr = opencr_gyro(np.array(gyr_true), rng)
    imu = np.column_stack([t_imu, acc, gyr])

    t_j = np.arange(0.0, ts[-1], 1 / 30.0)
    jdx = np.searchsorted(ts, t_j).clip(max=len(ts) - 1)
    b = WHEELS['separation']
    phi_l = np.cumsum((vs - ws * b / 2) / WHEELS['radius_left']) * dt_f
    phi_r = np.cumsum((vs + ws * b / 2) / WHEELS['radius_right']) * dt_f
    joint = np.column_stack([t_j, phi_l[jdx], phi_r[jdx]])
    return {'imu': imu, 'joint': joint, 'truth': np.zeros((0, 8)), 'phases': phases}


def test_flip_removes_floor_slope_with_real_imu():
    mount = (math.radians(0.8), math.radians(-0.6), math.radians(1.5))
    body = (math.radians(0.1), math.radians(-0.5))
    floor = (math.radians(0.6), math.radians(-0.4))
    data = synth(mount, body, floor, lever=(-0.032, 0.0))
    res = calib.analyze(data, WHEELS, body, 0.068)

    # 바닥 기울기가 지워져서 장착 각도가 맞다 (20 Hz, 데드밴드에서도).
    # roll, pitch는 중력 평균이라 0.01° 안쪽, yaw는 원 돌기 옆 가속도 잡음으로 1σ 약 0.06°
    err = [abs(math.degrees(got - want)) for got, want in zip(res['rpy'], mount)]
    assert err[0] < 0.05 and err[1] < 0.05 and err[2] < 0.25
    # 180° 돌기 전 기울기에는 바닥 기울기가 섞여 있다 (0.4° 넘게 틀림)
    leak = np.degrees(np.array(res['tilt_imu_0']) - np.array(res['tilt_imu']))
    assert np.linalg.norm(leak) > 0.4
    # 원 돌기는 정수 바퀴만 쓴다
    assert min(res['arc']['n_rev']) >= 1
    # 반 차이로 구한 바닥 기울기 크기가 넣은 값과 맞다 (방향은 몸 기준이라 크기만)
    fl = res['flip']
    assert abs(math.hypot(*fl['floor']) - math.hypot(*floor)) < math.radians(0.05)
    assert abs(math.degrees(fl['turned']) - 180.0) < 2.0
    # 원 돌기 옆 가속도 검사가 통과한다 (v·ω와 비율 1)
    assert abs(res['arc']['measured'] / res['arc']['expected'] - 1) < 0.1


def test_without_flip_floor_slope_leaks_into_tilt():
    mount = (0.0, 0.0, 0.0)
    body = (0.0, 0.0)
    floor = (math.radians(0.5), 0.0)
    data = synth(mount, body, floor, lever=(-0.032, 0.0), seed=1)
    data['phases'] = [p for p in data['phases'] if p[0] != 'static_flip']
    res = calib.analyze(data, WHEELS, body, 0.068)
    assert res['flip'] is None
    # 바닥 0.5° 기울기가 그대로 장착 각도로 보인다 -> --flip이 필요한 이유
    tilt = math.degrees(math.hypot(res['rpy'][0], res['rpy'][1]))
    assert 0.35 < tilt < 0.65
