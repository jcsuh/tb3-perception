"""lidar_base_calib.py 시험 (세션 24): 손-눈 풀이, 바닥 평면, 바닥 + 손-눈 잇기."""
import importlib.util
import math
import os
import sys

import numpy as np

_SCRIPTS = os.path.join(os.path.dirname(__file__), '..', 'scripts')
sys.path.insert(0, _SCRIPTS)          # lidar_base_calib가 같은 폴더의 모듈을 불러온다
_SPEC = importlib.util.spec_from_file_location('lidar_base_calib',
                                               os.path.join(_SCRIPTS, 'lidar_base_calib.py'))
lb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lb)
cm = lb.cm

BODY = (0.0, -math.atan2(lb.CASTER_GAP, lb.CASTER_X))


def motions(x_true, n, rng, noise=0.0):
    """무작위 몸 움직임 A와 그때 LiDAR가 본 움직임 B = X⁻¹ A X (+ 잡음)."""
    out = []
    x_inv = np.linalg.inv(x_true)
    for _ in range(n):
        a = lb.se2(rng.uniform(-0.15, 0.15), rng.uniform(-0.02, 0.02), rng.uniform(-0.8, 0.8))
        b = x_inv @ a @ x_true
        b[:2, 2] += rng.normal(0, noise, 2)
        out.append((a, b))
    return out


def test_hand_eye_exact_and_noisy():
    rng = np.random.default_rng(0)
    x_true = lb.se2(-0.035, 0.004, math.radians(2.0))
    phi, px, py = lb.solve_hand_eye_linear(motions(x_true, 50, rng))
    assert abs(phi - math.radians(2.0)) < 1e-9
    assert abs(px + 0.035) < 1e-9 and abs(py - 0.004) < 1e-9
    he = lb.solve_hand_eye(motions(x_true, 300, rng, noise=0.002))
    assert abs(math.degrees(he['phi']) - 2.0) < 0.1
    assert abs(he['p'][0] + 0.035) < 0.001 and abs(he['p'][1] - 0.004) < 0.001
    assert 0 < math.degrees(he['std_phi']) < 0.1        # 불확실성도 그럴듯한 크기


def test_fit_floor_ignores_walls():
    rng = np.random.default_rng(1)
    n_true = np.array([0.0, -0.95, -0.3])
    n_true /= np.linalg.norm(n_true)
    d_true = -0.17
    # 바닥 점 3000개 + 바닥과 수직인 벽 점 2000개 (잡음 3 mm)
    a, b = np.linalg.svd(n_true[None])[2][1:]
    uv = rng.uniform(-1, 1, (3000, 2))
    floor = d_true * n_true + uv[:, :1] * a + uv[:, 1:] * b
    wall = np.column_stack([rng.uniform(-1, 1, 2000), rng.uniform(-1, 1, 2000),
                            np.full(2000, 1.5)])
    pts = np.vstack([floor, wall]) + rng.normal(0, 0.003, (5000, 3))
    n, d, cnt, rms = lb.fit_floor(pts, n_true + [0.0, 0.05, 0.0], rng=rng)
    assert math.degrees(math.acos(min(1.0, n @ n_true))) < 0.2
    assert abs(d - d_true) < 0.001 and cnt > 2500 and rms < 0.005


def test_combine_recovers_lidar_and_camera():
    rng = np.random.default_rng(2)
    t_bc_true = cm.to_matrix([0.06, -0.01, 0.16],
                             [-math.pi / 2 - 0.02, 0.01, -math.pi / 2 + 0.03])
    t_color_lidar = np.linalg.inv(t_bc_true) @ cm.to_matrix([-0.035, 0.004, 0.223],
                                                            [0.005, -0.003, 0.035])
    t_color_depth = cm.to_matrix([0.0, 0.015, 0.0], [0.0, 0.0, 0.0])
    t_bd = t_bc_true @ t_color_depth
    n_b, d_b = lb.floor_in_base(BODY)
    floor_c = (t_bd[:3, :3].T @ n_b, d_b - n_b @ t_bd[:3, 3])
    yaw, qx, qy = lb.lidar_in_level(t_bc_true @ t_color_lidar, BODY)
    he = {'phi': yaw, 'p': (qx, qy)}
    start = t_bc_true @ cm.to_matrix(rng.uniform(-0.01, 0.01, 3), rng.uniform(-0.05, 0.05, 3))
    got, res = lb.combine(floor_c, he, t_color_lidar, t_color_depth, BODY, start)
    rot, pos = cm.difference(got, t_bc_true)
    assert rot < 1e-6 and pos < 1e-6 and np.abs(res).max() < 1e-9


def test_floor_passes_through_wheel_contact():
    n_b, d_b = lb.floor_in_base(BODY)
    assert abs(n_b @ lb.PIVOT - d_b) < 1e-12
    assert n_b[0] > 0          # 몸이 뒤로 기울면(pitch < 0) 몸 기준 위 방향은 앞쪽으로 기운다


def test_select_floor_drops_bad_frames():
    rng = np.random.default_rng(3)
    n0 = np.array([0.0, -0.95, -0.31])
    n0 /= np.linalg.norm(n0)
    good = [(n0 + rng.normal(0, 2e-4, 3), -0.1694 + rng.normal(0, 3e-4), 8000, 0.002)
            for _ in range(20)]
    good = [(f[0] / np.linalg.norm(f[0]),) + f[1:] for f in good]
    tilted = n0 + [0.0, 0.0, 0.05]
    bad = [(tilted / np.linalg.norm(tilted), -0.20, 2100, 0.003),   # 바닥 점이 적음
           (n0, -0.140, 7000, 0.002)]                                # 거리가 벗어남
    n, d, ok, why = lb.select_floor(good + bad)
    assert ok[:20].all() and not ok[20:].any()
    assert why == {'few': 1, 'off': 1}
    assert math.degrees(math.acos(min(1.0, n @ n0))) < 0.02 and abs(d + 0.1694) < 0.0003


# ===== 실제 로봇 준비 (R 단계): 스캔마다 점 개수가 다른 LiDAR, 스캔-바퀴 시각 어긋남 =====

# 3 m x 2.5 m 방 + 상자 둘 (선분: x1, y1, x2, y2)
ROOM = np.array([[-1.5, -1.2, 1.5, -1.2], [1.5, -1.2, 1.5, 1.3], [1.5, 1.3, -1.5, 1.3],
                 [-1.5, 1.3, -1.5, -1.2],
                 [0.4, 0.5, 0.8, 0.5], [0.8, 0.5, 0.8, 0.9], [0.8, 0.9, 0.4, 0.9],
                 [0.4, 0.9, 0.4, 0.5],
                 [-0.9, -0.7, -0.6, -0.4], [-0.6, -0.4, -0.9, -0.1], [-0.9, -0.1, -0.9, -0.7]])


def cast(origin, angles):
    """2D 광선 던지기: 원점(2 또는 빔마다 N x 2)에서 각 방향으로 가장 가까운 벽까지 거리."""
    origin = np.broadcast_to(np.asarray(origin, dtype=float), (len(angles), 2))
    d = np.column_stack([np.cos(angles), np.sin(angles)])
    p, q = ROOM[:, :2], ROOM[:, 2:]
    e = q - p
    w = p[None, :, :] - origin[:, None, :]
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        s = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
    t = np.where((t > 0) & (s >= 0) & (s <= 1), t, np.inf)
    return t.min(axis=1)


def fake_run(x_lidar, lag, seconds=90.0, seed=5, sweep=0.0, direction=1):
    """
    실제 LDS-03처럼 만든 기록: 스캔 10 Hz, 스캔마다 점 399-401개, 거리 잡음 5 mm.

    스캔 시각 = 실제 시각 + lag (바퀴 시각은 정확). 돌아다니기는 ω가 자주 바뀌는 원 운동.
    sweep > 0이면 실제 LiDAR처럼 빔 k를 스캔 시각 + direction·(k/n)·sweep 에 찍는다
    (direction -1: 마지막 빔부터 찍음) -> 도는 동안 스캔이 휜다.
    돌려주는 값: (scan_t, 채운 거리 배열, (angle_min, angle_increment), odo_t, odo)
    """
    rng = np.random.default_rng(seed)
    dt = 0.01
    t = np.arange(0.0, seconds, dt)
    # 8자: 한 바퀴씩 왼쪽, 오른쪽 (원마다 ω 크기가 다름) -> 제자리로 돌아와 방 안에 머문다
    w = np.zeros(len(t))
    k0, sign = 0, 1.0
    while k0 < len(t):
        mag = rng.uniform(0.5, 1.0)
        n = int(2 * math.pi / mag / dt)
        w[k0:k0 + n] = sign * mag
        k0, sign = k0 + n, -sign
    v = np.clip(0.2 - np.abs(w) * 0.08, 0, 0.1)
    pose = np.zeros((len(t), 3))
    for k in range(1, len(t)):
        x, y, th = pose[k - 1]
        pose[k] = (x + v[k] * math.cos(th) * dt, y + v[k] * math.sin(th) * dt, th + w[k] * dt)
    scan_true = np.arange(0.5, seconds - 0.5, 0.1)
    scans, amin, inc = [], [], []
    for ts in scan_true:
        n = int(rng.integers(399, 402))
        kk = np.arange(n)
        frac = kk / n if direction > 0 else (n - 1 - kk) / n
        tb = ts + frac * sweep
        px, py, th = [np.interp(tb, t, pose[:, k]) for k in range(3)]
        c, s = np.cos(th), np.sin(th)
        ox = px + c * x_lidar[0, 2] - s * x_lidar[1, 2]
        oy = py + s * x_lidar[0, 2] + c * x_lidar[1, 2]
        yaw_l = th + math.atan2(x_lidar[1, 0], x_lidar[0, 0])
        a = -math.pi + 2 * math.pi / n * kk
        r = cast(np.column_stack([ox, oy]), a + yaw_l) + rng.normal(0, 0.005, n)
        scans.append(r)
        amin.append(-math.pi)
        inc.append(2 * math.pi / n)
    padded = np.full((len(scans), 401), np.nan)
    for i, r in enumerate(scans):
        padded[i, :len(r)] = r
    return scan_true + lag, padded, (np.array(amin), np.array(inc)), t, pose


def se2_mat(x, y, th):
    """lb.se2와 같음 (읽기 쉽게)."""
    return lb.se2(x, y, th)


def test_scan_angles_per_scan_and_old_files():
    data = {'scan_t': np.zeros(3), 'scan_amin': np.array([-3.1, -3.1, -3.1]),
            'scan_inc': np.array([0.0157, 0.0158, 0.0156]), 'meta': {}}
    amin, inc = lb.scan_angles(data)
    assert np.allclose(inc, [0.0157, 0.0158, 0.0156])
    old = {'scan_t': np.zeros(2), 'meta': {'scan': {'angle_min': 0.0, 'angle_increment': 0.01}}}
    amin, inc = lb.scan_angles(old)
    assert np.allclose(amin, 0.0) and np.allclose(inc, 0.01)


def test_hand_eye_with_variable_beams_and_time_offset():
    x_true = lb.se2(-0.035, 0.004, math.radians(1.5))
    lag = 0.04                                          # 스캔 시각이 40 ms 늦게 찍힘
    scan_t, scans, angles, odo_t, odo = fake_run(x_true, lag)
    x0 = lb.se2(-0.032, 0.0, 0.0)                       # 공칭
    icp, bad = lb.scan_icp(scan_t, scans, angles, odo_t, odo, x0)
    assert len(icp) > 100 and bad < len(icp) * 0.2
    delta, rms0, rms1 = lb.find_scan_offset(icp, scan_t, odo_t, odo)
    # 40 ms 어긋남이면 1초 동안의 회전각이 약 1° 어긋나 보인다 -> δ를 찾으면 잡음 수준으로
    assert abs(delta + lag) < 0.003 and rms0 > 10 * rms1
    he = lb.solve_hand_eye(lb.pair_motions(icp, scan_t, odo_t, odo, delta))
    assert abs(math.degrees(he['phi']) - 1.5) < 0.1
    assert abs(he['p'][0] + 0.035) < 0.001 and abs(he['p'][1] - 0.004) < 0.001


def test_lidar_from_hand_eye_keeps_height_roll_pitch():
    body = (0.0, math.radians(-0.44))
    t0 = cm.to_matrix([-0.032, 0.0, 0.292], [0.0, 0.0, 0.0])
    truth = cm.to_matrix([-0.036, 0.005, 0.292], [0.0, 0.0, math.radians(2.0)])
    yaw, qx, qy = lb.lidar_in_level(truth, body)
    got = lb.lidar_from_hand_eye({'phi': yaw, 'p': (qx, qy)}, t0, body)
    rot, pos = cm.difference(got, truth)
    assert rot < 1e-6 and pos < 1e-6


def wheel_angles(odo_t, odo, wheels):
    """몸 자세 기록 -> 그렇게 움직이려면 돌았어야 할 바퀴 각도 (joint N x 3)."""
    ds = np.r_[0.0, np.hypot(np.diff(odo[:, 0]), np.diff(odo[:, 1]))]
    dth = np.r_[0.0, np.diff(odo[:, 2])]
    half = wheels['separation'] / 2
    left = np.cumsum((ds - dth * half) / wheels['radius_left'])
    right = np.cumsum((ds + dth * half) / wheels['radius_right'])
    return np.column_stack([odo_t, left, right])


def test_wheel_fit_removes_separation_bias():
    x_true = lb.se2(-0.035, 0.004, math.radians(1.5))
    scan_t, scans, angles, odo_t, odo = fake_run(x_true, 0.0)
    true = {'radius_left': 0.0328, 'radius_right': 0.0332, 'separation': 0.1640}
    nominal = {'radius_left': 0.033, 'radius_right': 0.033, 'separation': 0.160}
    joint = wheel_angles(odo_t, odo, true)[::5]          # 20 Hz
    odo_nom = lb.wo.integrate(joint[:, 1], joint[:, 2], nominal)
    icp, _ = lb.scan_icp(scan_t, scans, angles, joint[:, 0], odo_nom, lb.se2(-0.032, 0, 0))
    he_nom = lb.solve_hand_eye(lb.pair_motions(icp, scan_t, joint[:, 0], odo_nom))
    fit, rms = lb.fit_wheel_rotation(icp, scan_t, joint[:, 0], lb.unwrap_wheels(joint), nominal)
    # 간격은 평균 반지름을 공칭(0.033)으로 둔 값: 0.164 x 0.033 / 0.033 = 0.164
    assert abs(fit['separation'] - 0.164) < 0.0005
    assert abs(fit['radius_right'] / fit['radius_left'] - 0.0332 / 0.0328) < 0.001
    odo_fit = lb.wo.integrate(joint[:, 1], joint[:, 2], fit)
    he = lb.solve_hand_eye(lb.pair_motions(icp, scan_t, joint[:, 0], odo_fit))
    err_nom = math.hypot(he_nom['p'][0] + 0.035, he_nom['p'][1] - 0.004)
    err_fit = math.hypot(he['p'][0] + 0.035, he['p'][1] - 0.004)
    assert err_fit < 0.0006 and err_nom > 2 * err_fit     # 간격 2.5 % 틀리면 위치가 약 1 mm 끌려감
    assert abs(math.degrees(he['phi']) - 1.5) < 0.15


def test_deskew_removes_sweep_bias():
    """실제 LiDAR처럼 한 바퀴 0.1초 동안 찍으면 yaw가 끌려가고, 휨을 펴면 돌아온다 (찍는 순서도 찾음)."""
    x_true = lb.se2(-0.035, 0.004, math.radians(1.5))
    wheels = {'radius_left': 0.033, 'radius_right': 0.033, 'separation': 0.160}
    for direction in (1, -1):
        scan_t, scans, angles, odo_t, odo = fake_run(x_true, 0.0, sweep=0.1,
                                                     direction=direction)
        joint = wheel_angles(odo_t, odo, wheels)[::5]
        runs = {d: lb.estimate(scan_t, scans, angles, joint[:, 0], joint, wheels,
                               lb.se2(-0.032, 0, 0), 10, 'auto', True, d, 0.1)
                for d in (0, 1, -1)}
        best = min(runs, key=lambda d: runs[d]['rot'])
        assert best == direction
        he0, he = runs[0]['he'], runs[best]['he']
        assert abs(math.degrees(he0['phi']) - 1.5) > 0.3       # 안 펴면 끌려감
        assert abs(math.degrees(he['phi']) - 1.5) < 0.1
        assert abs(he['p'][0] + 0.035) < 0.001 and abs(he['p'][1] - 0.004) < 0.001
        assert abs(runs[best]['delta'] - 0.05) < 0.005          # 가운데 빔 = 스캔 시각 + 0.05 s
