#!/usr/bin/env python3
"""
LiDAR와 카메라가 로봇 몸(base_link) 기준으로 어디에 어떻게 붙었는지 추정한다 (세션 24).

왜 필요한가
  LiDAR-카메라 캘리브레이션(세션 12–14)은 두 센서 사이 관계만 준다. 몸 기준 자세는
  "몸 -> LiDAR"를 알아야 이어서 계산할 수 있는데, 지금까지 이 고리는 공칭값이었다 (세션 23).

두 가지 관측 (입력: lidar_base_collect.py가 만든 NPZ)
  1) 손-눈 캘리브레이션 (평면): 같은 1초 동안의 움직임을
       바퀴 오도메트리 A (몸이 움직인 것)  과  LiDAR 스캔 매칭 B (LiDAR가 움직인 것)
     로 각각 잰다. LiDAR 자세 X (yaw φ, 위치 p) 라면  A·X = X·B  이어야 한다.
       회전 부분은 자동으로 같고, 이동 부분:  (R_A - I)·p - R_φ·t_B = -t_A
     -> p와 (cos φ, sin φ)에 대해 선형 -> 최소제곱. 앞으로 갈 때 LiDAR에 비스듬히 보이는 만큼이 φ,
        돌 때 LiDAR가 회전 중심 둘레로 그리는 원이 p.  (LiDAR의 yaw, x, y)
  2) 바닥 평면: 깊이 영상에서 가장 큰 수평 평면(RANSAC)을 찾으면, 카메라 기준 바닥의 방향과 거리가 나온다.
     바닥은 몸 기준으로 알고 있다 (바퀴 접지점을 지나고, 캐스터 때문에 몸이 약간 뒤로 기움).
     -> 카메라의 roll, pitch(바닥 기준), 높이
     벽에 붙어 바닥이 조금만 보이는 장은 엉뚱한 평면이 잡히므로, 바닥 점이 충분하고 서로 일치하는
     장만 골라 평균한다 (select_floor)
  3) 둘을 LiDAR-카메라 관계(T_color_lidar)로 이어 카메라 자세 6개를 풀면 (방정식 6개, 미지수 6개)
     LiDAR와 카메라 자세가 모두 정해진다.

결과: YAML (calibration.yaml의 sensors.lidar, sensors.camera 형식) -> calib_merge.py --lidar-base
채점 (시뮬레이션): --truth sim_truth.yaml

사용 예:
  python3 lidar_base_calib.py ~/lidar_base_data/session24.npz
      --wheels ~/umbmark_data/before2_wheels_ls.yaml
      --lidar-cam ~/lidar_cam_data/session13_result.yaml
      --truth ../../tb3p_gazebo/config/sim_truth.yaml                     (실제로는 한 줄로)

실제 로봇 (R 단계):
  python3 lidar_base_calib.py ~/lidar_base_data/real01.npz
  - LiDAR-카메라 관계가 아직 없으면 --lidar-cam 없이 1) 손-눈만 푼다 -> LiDAR yaw, x, y
    (z, roll, pitch는 공칭 그대로). 나중에 같은 NPZ에 --lidar-cam을 주면 2), 3)까지 한다.
  - 몸 기울기: 실제 데이터(meta real)면 real.yaml의 body_tilt(자로 잰 값)를 쓴다.
  - 스캔·바퀴 시각 어긋남: 실제 데이터면 A와 B의 회전각이 가장 잘 맞는 δ를 찾아 쓴다
    (--scan-offset 숫자로 고정, 0이면 끔). --time을 주면 그 값을 쓴다.
"""
import argparse
import json
import math
import os

import calib_merge as cm
import numpy as np
import scan_match as sm
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import wheel_odom as wo
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
NOMINAL = os.path.join(HERE, '..', '..', 'tb3p_description', 'config', 'calibration.yaml')
REAL = os.path.join(HERE, '..', '..', 'tb3p_bringup', 'config', 'real.yaml')
DEPTH = 'camera_depth_optical_frame'
CASTER_X, CASTER_GAP = 0.081, 0.001        # imu_mount_calib.py와 같은 설계 치수
PIVOT = np.array([0.0, 0.0, -0.010])       # 바퀴 접지점 (base_link 기준, base_joint z 0.010)


# ===== 2D 자세 =====

def se2(x, y, th):
    """2D 자세 -> 3x3."""
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def se2_params(t):
    """3x3 -> (x, y, θ)."""
    return float(t[0, 2]), float(t[1, 2]), math.atan2(t[1, 0], t[0, 0])


def wrap(a):
    """각도를 -π~π로."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def odom_at(t_query, t_odom, poses):
    """오도메트리 자세 (N x 3)를 원하는 시각들로 선형 보간 (θ는 풀린 값이라 그대로 보간)."""
    return np.column_stack([np.interp(t_query, t_odom, poses[:, k]) for k in range(3)])


# ===== 1) 손-눈 =====

def solve_hand_eye_linear(motions):
    """
    motions: [(A, B)] 3x3 쌍. A = 몸 움직임, B = LiDAR 움직임.

    돌려주는 값: (φ, px, py) — (R_A - I) p - R_φ t_B = -t_A 의 선형 최소제곱 해
    """
    rows, rhs = [], []
    for a, b in motions:
        ra, ta, tb = a[:2, :2], a[:2, 2], b[:2, 2]
        rows.append([ra[0, 0] - 1, ra[0, 1], -tb[0], tb[1]])
        rows.append([ra[1, 0], ra[1, 1] - 1, -tb[1], -tb[0]])
        rhs += [-ta[0], -ta[1]]
    z, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return math.atan2(z[3], z[2]), float(z[0]), float(z[1])


def hand_eye_residuals(params, motions):
    """비선형 다듬기용 잔차: A·X 와 X·B 의 이동 차이 (m), 쌍마다 2개."""
    phi, px, py = params
    x = se2(px, py, phi)
    out = []
    for a, b in motions:
        d = a @ x - x @ b
        out += [d[0, 2], d[1, 2]]
    return np.array(out)


def solve_hand_eye(motions):
    """선형 해 -> 튀는 쌍에 덜 휘둘리게(soft L1) 다듬기 + 1σ. 돌려주는 값: dict."""
    init = solve_hand_eye_linear(motions)
    sol = least_squares(hand_eye_residuals, init, args=(motions,), loss='soft_l1',
                        f_scale=0.005)
    r = sol.fun
    dof = max(1, len(r) - 3)
    s2 = float(r @ r) / dof
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * s2
    std = np.sqrt(np.diag(cov))
    return {'phi': float(sol.x[0]), 'p': (float(sol.x[1]), float(sol.x[2])),
            'std_phi': float(std[0]), 'std_p': (float(std[1]), float(std[2])),
            'rms_mm': float(np.sqrt(np.mean(r ** 2)) * 1000), 'n': len(motions),
            'linear': init}


def scan_angles(data):
    """
    스캔마다 (angle_min, angle_increment) 배열 2개.

    실제 LDS-03은 스캔마다 점 개수(399-401)와 간격이 달라 스캔별 값을 저장한다 (scan_amin, scan_inc).
    예전(시뮬레이션) 파일은 meta['scan'] 하나를 모든 스캔에 쓴다.
    """
    n = len(data['scan_t'])
    if 'scan_amin' in data:
        return np.asarray(data['scan_amin'], float), np.asarray(data['scan_inc'], float)
    info = data['meta']['scan']
    return np.full(n, info['angle_min']), np.full(n, info['angle_increment'])


def deskew_points(r, a0, da, t_ref, period, direction, odo_t, odo, x0, rmin=0.12, rmax=8.0):
    """
    한 바퀴 도는 동안 몸이 움직여 휜 스캔을 편다 -> 스캔 가운데 시각 t_ref의 LiDAR 좌표 점 (N x 2).

    실제 LiDAR는 한 바퀴에 period(약 0.1 s)가 걸려, 1 rad/s로 돌면 처음과 끝 빔이 6° 어긋난다
    (Gazebo LiDAR는 한순간에 찍어 이런 일이 없음). 빔 k의 시각 = t_ref + direction·(k/n - 0.5)·period
    (n = 한 바퀴 빔 수, direction +1: 각도가 커지는 순서로 찍힘, -1: 반대). 그 시각의 몸 자세를
    오도메트리로 구해, 빔을 t_ref의 LiDAR 좌표로 옮긴다 (LiDAR 자세는 x0).
    """
    r = np.asarray(r, dtype=np.float64)
    k = np.arange(len(r))
    n = max(1, int(round(2 * math.pi / abs(da))))
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    k, r = k[ok], r[ok]
    a = a0 + da * k
    p = np.column_stack([r * np.cos(a), r * np.sin(a)])
    tk = t_ref + direction * (k / n - 0.5) * period
    pk = odom_at(tk, odo_t, odo)
    pr = odom_at(np.array([t_ref]), odo_t, odo)[0]
    # 빔 시각의 몸 좌표 -> 가운데 시각의 몸 좌표
    q = p @ x0[:2, :2].T + x0[:2, 2]
    dth = pk[:, 2] - pr[2]
    c, s = np.cos(dth), np.sin(dth)
    qb = np.column_stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]])
    cr, sr = math.cos(pr[2]), math.sin(pr[2])
    dx, dy = pk[:, 0] - pr[0], pk[:, 1] - pr[1]
    qb += np.column_stack([cr * dx + sr * dy, -sr * dx + cr * dy])
    # 몸 -> LiDAR
    return (qb - x0[:2, 2]) @ x0[:2, :2]


def scan_icp(scan_t, scans, angles, odo_t, odo, x0, gap=10, step=5, min_points=80,
             max_rms=0.02, skew=None):
    """
    스캔 gap개 간격(약 1초)마다 LiDAR 움직임 B를 ICP로 구한다.

    ICP 초기값은 오도메트리 움직임을 공칭 LiDAR 자세 x0로 옮긴 값 (B ≈ x0⁻¹ A x0).
    skew = (period, direction, δ)이면 스캔마다 휨을 펴고(deskew_points, 가운데 시각 = 스캔 시각 + δ) 맞춘다.
    돌려주는 값: ([(i, j, B)], 버린 쌍 수)
    """
    pose = odom_at(scan_t, odo_t, odo)
    amin, inc = angles
    if skew is None:
        pts = [sm.scan_points(r, a0, da) for r, a0, da in zip(scans, amin, inc)]
    else:
        period, direction, delta = skew
        pts = [deskew_points(r, a0, da, t + delta, period, direction, odo_t, odo, x0)
               for r, a0, da, t in zip(scans, amin, inc, scan_t)]
    x0_inv = np.linalg.inv(x0)
    out, bad = [], 0
    for i in range(0, len(scans) - gap, step):
        j = i + gap
        a = np.linalg.inv(se2(*pose[i])) @ se2(*pose[j])
        guess = se2_params(x0_inv @ a @ x0)
        res, n, rms = sm.icp(pts[j], pts[i], init=guess)
        if n < min_points or not np.isfinite(rms) or rms > max_rms:
            bad += 1
            continue
        out.append((i, j, se2(*res)))
    return out, bad


def pair_motions(icp, scan_t, odo_t, odo, offset=0.0):
    """ICP 결과에 몸 움직임 A(스캔 시각 + offset의 오도메트리)를 짝지어 [(A, B)]."""
    pose = odom_at(np.asarray(scan_t) + offset, odo_t, odo)
    return [(np.linalg.inv(se2(*pose[i])) @ se2(*pose[j]), b) for i, j, b in icp]


def rotation_mismatch(icp, scan_t, odo_t, odo, offset):
    """회전각은 장착 자세와 상관없이 A와 B가 같아야 한다 -> 차이의 RMS (rad)."""
    d = [wrap(se2_params(a)[2] - se2_params(b)[2])
         for a, b in pair_motions(icp, scan_t, odo_t, odo, offset)]
    return float(np.sqrt(np.mean(np.square(d))))


def find_scan_offset(icp, scan_t, odo_t, odo, span=0.15, step=0.0025):
    """
    스캔 시각과 바퀴 시각의 어긋남 δ (s): A(t+δ)의 회전각이 B와 가장 잘 맞는 값.

    돌려주는 값: (δ, δ=0일 때 RMS, δ일 때 RMS). 회전이 바뀌는 순간(가속·감속)이 많을수록 잘 잡힌다.
    """
    cands = np.arange(-span, span + step / 2, step)
    cost = np.array([rotation_mismatch(icp, scan_t, odo_t, odo, c) for c in cands])
    k = int(np.argmin(cost))
    if 0 < k < len(cands) - 1:              # 포물선으로 칸 사이 값
        c0, c1, c2 = cost[k - 1:k + 2]
        den = c0 - 2 * c1 + c2
        shift = 0.5 * (c0 - c2) / den if den > 0 else 0.0
    else:
        shift = 0.0
    best = float(cands[k] + shift * step)
    return best, rotation_mismatch(icp, scan_t, odo_t, odo, 0.0), float(cost[k])


def unwrap_wheels(joint):
    """joint (N x 3: t, φ_L, φ_R) -> 풀린 바퀴 각도 2열 (±π 넘어감 제거)."""
    out = []
    for k in (1, 2):
        phi = np.asarray(joint[:, k], dtype=np.float64)
        out.append(phi[0] + np.concatenate([[0.0], np.cumsum(wrap(np.diff(phi)))]))
    return np.column_stack(out)


def fit_wheel_rotation(icp, scan_t, odo_t, phi, wheels, offset=0.0):
    """
    LiDAR 회전각으로 바퀴 값 맞추기: θ_B = J_L·Δφ_L + J_R·Δφ_R  (J_L = -r_L/b, J_R = r_R/b).

    회전각은 LiDAR가 어디 붙었든 몸과 같으므로, 바퀴 간격 b와 좌우 반지름 비를 LiDAR 회전으로 잴 수 있다
    (Censi 외 2013, 바퀴·센서 동시 캘리브레이션의 첫 단계). 평균 반지름은 공칭으로 둔다
    (전진 거리 배율은 LiDAR 위치에 거의 영향이 없음: 1 % 차이 -> 3 cm의 1 % = 0.3 mm).
    돌려주는 값: (새 바퀴 dict, 맞춘 뒤 회전각 차이 RMS rad)
    """
    t = np.asarray(scan_t) + offset
    pl, pr = np.interp(t, odo_t, phi[:, 0]), np.interp(t, odo_t, phi[:, 1])
    rows = np.array([[pl[j] - pl[i], pr[j] - pr[i]] for i, j, _ in icp])
    th_b = np.array([se2_params(b)[2] for _, _, b in icp])
    j0 = [-wheels['radius_left'] / wheels['separation'],
          wheels['radius_right'] / wheels['separation']]
    sol = least_squares(lambda j: rows @ j - th_b, j0, loss='soft_l1', f_scale=0.005)
    jl, jr = sol.x
    b = (wheels['radius_left'] + wheels['radius_right']) / (jr - jl)
    new = {'radius_left': float(-jl * b), 'radius_right': float(jr * b), 'separation': float(b)}
    return new, float(np.sqrt(np.mean(sol.fun ** 2)))


def estimate(scan_t, scans, angles, joint_t, joint, wheels, x0, gap, mode, fit, direction,
             period, iters=2):
    """
    손-눈 한 벌: ICP -> 시각 어긋남 δ -> (바퀴 값) -> (휨 펴고 다시) -> 손-눈.

    mode: 'auto' 또는 δ 숫자 문자열. fit: 바퀴 값 맞춤. direction: 0 = 휨 안 폄, ±1 = 빔 찍는 순서.
    휨 펴기는 δ와 바퀴 값에 기대므로 iters번 되풀이한다 (보통 한두 번이면 안 바뀜).
    """
    phi = unwrap_wheels(joint)
    odo = wo.integrate(joint[:, 1], joint[:, 2], wheels)
    w = wheels
    delta = 0.0 if mode == 'auto' else float(mode)
    skew = None
    for _ in range(1 + (iters if direction else 0)):
        icp, bad = scan_icp(scan_t, scans, angles, joint_t, odo, x0, gap=gap, skew=skew)
        if len(icp) < 20:
            break
        if mode == 'auto':
            delta = find_scan_offset(icp, scan_t, joint_t, odo)[0]
        if fit:
            w, _ = fit_wheel_rotation(icp, scan_t, joint_t, phi, wheels, delta)
            odo = wo.integrate(joint[:, 1], joint[:, 2], w)
            if mode == 'auto':
                delta = find_scan_offset(icp, scan_t, joint_t, odo)[0]
        skew = (period, direction, delta) if direction else None
    if len(icp) < 20:
        return {'he': None, 'delta': delta, 'wheels': w, 'rot': float('inf'),
                'pairs': len(icp), 'bad': bad}
    motions = pair_motions(icp, scan_t, joint_t, odo, delta)
    return {'he': solve_hand_eye(motions), 'delta': delta, 'wheels': w,
            'rot': rotation_mismatch(icp, scan_t, joint_t, odo, delta),
            'pairs': len(motions), 'bad': bad}


def scan_motions(scan_t, scans, info, odo_t, odo, x0, gap=10, step=5, min_points=80,
                 max_rms=0.02):
    """
    스캔 gap개 간격(약 1초)마다 몸 움직임 A(오도메트리)와 LiDAR 움직임 B(ICP)를 짝짓는다.

    info: meta['scan'] dict 하나(모든 스캔 같은 각도) 또는 scan_angles()의 배열 2개.
    돌려주는 값: ([(A, B)], 쓴 쌍 수, 버린 쌍 수)
    """
    if isinstance(info, dict):
        n = len(scans)
        info = (np.full(n, info['angle_min']), np.full(n, info['angle_increment']))
    icp, bad = scan_icp(scan_t, scans, info, odo_t, odo, x0, gap, step, min_points, max_rms)
    out = pair_motions(icp, scan_t, odo_t, odo)
    return out, len(out), bad


# ===== 2) 바닥 =====

def depth_points(depth, k, stride):
    """줄여 저장한 깊이 영상 (픽셀 stride마다 하나) -> 깊이 광학 좌표계 점 N x 3."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    u, v = u.ravel() * stride, v.ravel() * stride
    z = depth.ravel().astype(np.float64)
    ok = np.isfinite(z) & (z > 0.25) & (z < 3.0)
    u, v, z = u[ok], v[ok], z[ok]
    return np.column_stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z])


def fit_floor(points, n_guess, max_angle_deg=15.0, thresh=0.01, iters=300, rng=None):
    """
    RANSAC으로 n_guess와 비슷한 방향의 가장 큰 평면 -> (n, d, 안쪽 점 수, 잔차 RMS m).

    평면: n·x = d (n은 단위 벡터, n_guess 쪽을 향함). 벽·기둥은 방향이 달라 걸러진다.
    """
    rng = rng or np.random.default_rng(0)
    n_guess = np.asarray(n_guess, dtype=float) / np.linalg.norm(n_guess)
    if len(points) < 100:
        return None
    cos_lim = math.cos(math.radians(max_angle_deg))
    best, best_cnt = None, 0
    for _ in range(iters):
        p = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n @ n_guess < 0:
            n = -n
        if n @ n_guess < cos_lim:
            continue
        cnt = int((np.abs(points @ n - n @ p[0]) < thresh).sum())
        if cnt > best_cnt:
            best, best_cnt = (n, float(n @ p[0])), cnt
    if best is None:
        return None
    n, d = best
    for th in (thresh, thresh / 2):          # 안쪽 점으로 다시 맞추기 (두 번)
        inl = points[np.abs(points @ n - d) < th]
        c = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        n = vt[2] if vt[2] @ n_guess > 0 else -vt[2]
        d = float(n @ c)
    r = inl @ n - d
    return n, d, len(inl), float(np.sqrt(np.mean(r ** 2)))


def select_floor(fits, min_ratio=0.6, max_angle_deg=0.15, max_dist=0.002):
    """
    장마다 찾은 바닥 평면 중 믿을 만한 것만 고른다 -> (n, d, 고른 표시, 버린 이유 셈).

    세션 24 Gazebo 기록: 벽에 붙어 바닥이 조금만 보이면 RANSAC이 엉뚱한 평면을 고르는 장이 있었다
    (바닥 점이 적고, 거리·방향이 크게 벗어남). 바닥이 잘 보인 장끼리는 ±0.5 mm, 0.03° 안에서 같았다.
      1) 바닥 점 수가 중앙값의 min_ratio 배보다 적은 장을 뺀다
      2) 남은 장의 중앙값 평면에서 방향 max_angle_deg 또는 거리 max_dist 넘게 벗어난 장을 뺀다
      3) 남은 장의 평균 (n은 다시 단위 벡터로)
    """
    ns = np.array([f[0] for f in fits])
    ds = np.array([f[1] for f in fits])
    cnt = np.array([f[2] for f in fits])
    few = cnt < min_ratio * np.median(cnt)
    ok = ~few
    n_med = np.median(ns[ok], axis=0)
    n_med /= np.linalg.norm(n_med)
    d_med = float(np.median(ds[ok]))
    ang = np.degrees(np.arccos(np.clip(ns @ n_med, -1.0, 1.0)))
    off = ok & ((ang > max_angle_deg) | (np.abs(ds - d_med) > max_dist))
    ok &= ~off
    n = ns[ok].mean(axis=0)
    return n / np.linalg.norm(n), float(ds[ok].mean()), ok, {'few': int(few.sum()),
                                                             'off': int(off.sum())}


def level_rotation(body_tilt):
    """몸 좌표 -> 수평 좌표 회전 (body_tilt = (roll, pitch) rad, imu_mount_calib.py와 같은 약속)."""
    return cm.rpy_to_matrix(0.0, body_tilt[1], 0.0) @ cm.rpy_to_matrix(body_tilt[0], 0.0, 0.0)


def floor_in_base(body_tilt):
    """몸(base_link) 기준 바닥 평면 (n_b, d_b): 바퀴 접지점을 지나고 수평 위 방향이 n_b."""
    n_b = level_rotation(body_tilt).T @ np.array([0.0, 0.0, 1.0])
    return n_b, float(n_b @ PIVOT)


KIND_LABELS = {'still': '서 있음', 'turn': '제자리 회전', 'move': '달리는 중'}


def frame_kinds(t_frames, t_odom, odo, settle=1.0):
    """
    깊이 영상마다 로봇 상태: 'still'(앞선 settle초 동안 거의 안 움직임), 'turn'(제자리 회전), 'move'.

    오도메트리 자세 차이로 속도를 구한다 (바퀴 기록이 있는 구간만).
    """
    out = []
    for t in t_frames:
        p0, p1 = odom_at([t - settle, t], t_odom, odo)
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        turn = abs(p1[2] - p0[2])
        if dist < 0.002 and turn < 0.005:
            out.append('still')
        elif dist < 0.01 * settle:
            out.append('turn')
        else:
            out.append('move')
    return out


# ===== 3) 잇기 =====

def lidar_in_level(t_base_lidar, body_tilt):
    """몸 기준 LiDAR 자세 -> 수평 평면에서 본 (yaw, x, y) (손-눈이 재는 것)."""
    r_l = level_rotation(body_tilt)
    q = r_l @ (t_base_lidar[:3, 3] - PIVOT)
    r = r_l @ t_base_lidar[:3, :3]
    return math.atan2(r[1, 0], r[0, 0]), float(q[0]), float(q[1])


def lidar_from_hand_eye(he, t_base_lidar0, body_tilt):
    """손-눈 (수평 yaw, x, y)에 맞게 공칭 LiDAR 자세의 yaw, x, y만 바꾼다 (roll, pitch, z는 공칭)."""
    xyz0, rpy0 = cm.from_matrix(t_base_lidar0)

    def pose(p):
        return cm.to_matrix([p[1], p[2], xyz0[2]], [rpy0[0], rpy0[1], p[0]])

    def res(p):
        yaw, qx, qy = lidar_in_level(pose(p), body_tilt)
        return [wrap(yaw - he['phi']), qx - he['p'][0], qy - he['p'][1]]

    sol = least_squares(res, [rpy0[2], xyz0[0], xyz0[1]])
    return pose(sol.x)


def make_pose(x):
    """[회전 벡터 3, 위치 3] -> 4x4."""
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    t[:3, 3] = x[3:]
    return t


def combine_residuals(x, floor_c, he, t_color_lidar, t_color_depth, body_tilt):
    """카메라 자세 x (base <- color)에 대한 잔차 6개: 바닥 방향 3(실제 2), 바닥 거리 1, 손-눈 3."""
    t_bc = make_pose(x)
    t_bd = t_bc @ t_color_depth
    n_b, d_b = floor_in_base(body_tilt)
    n_pred = t_bd[:3, :3].T @ n_b
    d_pred = d_b - n_b @ t_bd[:3, 3]
    yaw, qx, qy = lidar_in_level(t_bc @ t_color_lidar, body_tilt)
    return np.concatenate([n_pred - floor_c[0], [d_pred - floor_c[1]],
                           [wrap(yaw - he['phi']), qx - he['p'][0], qy - he['p'][1]]])


def combine(floor_c, he, t_color_lidar, t_color_depth, body_tilt, t_base_color0):
    """바닥(카메라 기준)과 손-눈(LiDAR)을 이어 base <- color 자세를 푼다."""
    x0 = np.concatenate([Rotation.from_matrix(t_base_color0[:3, :3]).as_rotvec(),
                         t_base_color0[:3, 3]])
    sol = least_squares(combine_residuals, x0,
                        args=(floor_c, he, t_color_lidar, t_color_depth, body_tilt))
    return make_pose(sol.x), sol.fun


# ===== 읽기 · 채점 · 쓰기 =====

def load(path):
    """lidar_base_collect.py의 NPZ -> dict."""
    raw = np.load(path)
    d = {k: raw[k] for k in raw.files if k != 'meta'}
    d['meta'] = json.loads(str(raw['meta']))
    return d


def pose_entry(parent, child, t):
    """4x4 -> calibration.yaml 센서 항목."""
    xyz, rpy = cm.from_matrix(t)
    return {'parent': parent, 'child': child, 'xyz': [round(v, 7) for v in xyz],
            'rpy': [round(v, 7) for v in rpy]}


def errors(est, truth):
    """두 자세 차이: 회전 °, 위치 mm, (roll, pitch, yaw) °, (x, y, z) mm (추정 - 정답)."""
    rot, pos = cm.difference(truth, est)
    drpy = np.degrees(cm.matrix_to_rpy(truth[:3, :3].T @ est[:3, :3]))
    return rot, pos, drpy, (est[:3, 3] - truth[:3, 3]) * 1000


def main():
    """명령줄에서 실행할 때의 시작점."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data', help='lidar_base_collect.py가 만든 NPZ')
    ap.add_argument('--wheels', default=NOMINAL, help='바퀴 값 YAML (세션 15–16 결과 권장)')
    ap.add_argument('--lidar-cam', default='',
                    help='lidar_cam_calib.py의 *_result.yaml (없으면 손-눈만: LiDAR yaw, x, y)')
    ap.add_argument('--calib', default=NOMINAL, help='공칭 캘리브레이션 (초기값과 비교)')
    ap.add_argument('--time', default='', help='time_offset_estimate.py 결과 (시각 보정, 선택)')
    ap.add_argument('--body-tilt-deg', type=float, nargs=2, default=None,
                    help='몸 기울기 roll pitch (°, 기본: 실제 데이터면 real.yaml body_tilt, '
                         '시뮬레이션이면 캐스터 설계 치수로 계산)')
    ap.add_argument('--scan-offset', default='',
                    help='스캔 시각 + δ = 바퀴 시각 (s). 숫자 또는 auto (기본: 실제 데이터면 auto, 아니면 0)')
    ap.add_argument('--fit-wheels', action='store_true',
                    help='LiDAR 회전각으로 바퀴 간격·좌우 반지름 비를 맞춘 뒤 손-눈 (실제 데이터는 기본)')
    ap.add_argument('--no-fit-wheels', action='store_true', help='실제 데이터에서도 공칭 바퀴 그대로')
    ap.add_argument('--sweep', choices=['auto', 'none', 'ccw', 'cw'], default='',
                    help='스캔 휨 펴기: 빔이 각도 +방향(ccw)/-방향(cw)으로 찍힘, none = 안 폄, '
                         'auto = 셋 다 해보고 회전각이 가장 잘 맞는 것 (기본: 실제 데이터면 auto)')
    ap.add_argument('--gap', type=int, default=10, help='손-눈 비교 간격 (스캔 수, 10 = 약 1초)')
    ap.add_argument('--floor-frames', choices=['all', 'still'], default='all',
                    help='바닥 평면 후보 영상 (still: 서 있을 때만). 어느 쪽이든 믿을 만한 장만 고름')
    ap.add_argument('--truth', default='', help='(시뮬레이션 채점 전용) sim_truth.yaml')
    ap.add_argument('--out', default='', help='결과 YAML (기본: 입력 옆 *_lidar_base.yaml)')
    args = ap.parse_args()

    data = load(args.data)
    meta = data['meta']
    nominal = cm.load(args.calib)
    real = bool(meta.get('real', False))
    if args.body_tilt_deg:
        body = tuple(math.radians(v) for v in args.body_tilt_deg)
    elif real:
        bt = cm.load(REAL)['body_tilt']
        body = (math.radians(bt['roll_deg']), math.radians(bt['pitch_deg']))
    else:
        body = (0.0, -math.atan2(CASTER_GAP, CASTER_X))
    t_base_lidar0 = cm.sensor_matrix(nominal, 'lidar')

    # 시각 보정 (calibration.yaml 약속: 센서 시각 + time_offset = IMU 기준 시각)
    off_w = off_l = 0.0
    if args.time:
        off = cm.load(args.time)['time_offset_s']
        off_w, off_l = float(off['wheels']), float(off['lidar'])

    # 1) 손-눈
    wheels = wo.load_wheels(args.wheels)
    jt = data['joint'][:, 0] + off_w
    yaw0, x0, y0 = lidar_in_level(t_base_lidar0, body)
    scan_t = data['scan_t'] + off_l
    mode = args.scan_offset or ('auto' if real and not args.time else '0')
    fit = args.fit_wheels or (real and not args.no_fit_wheels)
    sweep = args.sweep or ('auto' if real else 'none')
    period = float(np.median(np.diff(data['scan_t'])))
    angles = scan_angles(data)
    x0m = se2(x0, y0, yaw0)

    def run(direction):
        return estimate(scan_t, data['scan_r'], angles, jt, data['joint'], wheels, x0m,
                        args.gap, mode, fit, direction, period)

    choices = {'none': [0], 'ccw': [1], 'cw': [-1], 'auto': [0, 1, -1]}[sweep]
    runs = {d: run(d) for d in choices}
    names = {0: '펴지 않음', 1: '각도 +방향', -1: '각도 -방향'}
    if len(runs) > 1:
        print(f'[0] 스캔 휨 펴기 (한 바퀴 {period * 1000:.0f} ms 동안 몸이 움직인 만큼)')
        print('      빔 찍는 순서 | 회전각 차이 RMS ° | δ ms | 잔차 mm | yaw ° | x mm | y mm')
        for d, r in runs.items():
            h = r['he']
            if h is None:
                print(f'      {names[d]:10s} | ICP가 맞은 쌍 {r["pairs"]}개뿐')
                continue
            print(f'      {names[d]:10s} | {math.degrees(r["rot"]):7.3f} | '
                  f'{r["delta"] * 1000:+6.1f} | {h["rms_mm"]:5.2f} | '
                  f'{math.degrees(h["phi"]):+6.3f} | {h["p"][0] * 1000:+6.1f} | '
                  f'{h["p"][1] * 1000:+5.1f}')
    best = min(runs, key=lambda d: runs[d]['rot'])
    r = runs[best]
    he, delta, wheels_used, used, bad = r['he'], r['delta'], r['wheels'], r['pairs'], r['bad']
    if len(runs) > 1:
        print(f'    -> 회전각이 가장 잘 맞는 \'{names[best]}\'을 쓴다')
    if used < 20:
        raise SystemExit(f'ICP가 맞은 쌍이 {used}개뿐 (버린 쌍 {bad}개): 벽·가구가 보이는 방인가?')
    if mode == 'auto':
        print(f'    스캔-바퀴 시각 어긋남 δ = {delta * 1000:+.1f} ms (스캔 가운데 기준)')
    if fit:
        ds = (wheels_used['separation'] / wheels['separation'] - 1) * 100
        ratio = wheels_used['radius_right'] / wheels_used['radius_left']
        print(f'    바퀴 값 (LiDAR 회전각으로): 간격 {wheels["separation"] * 1000:.1f} -> '
              f'{wheels_used["separation"] * 1000:.1f} mm ({ds:+.2f} %), 반지름 비 R/L '
              f'{ratio:.4f} (평균 반지름은 공칭)')
    print(f'[1] 손-눈 (스캔 {args.gap}개 간격 쌍 {used}개, ICP 실패로 뺀 쌍 {bad}개)')
    phi_d, sphi_d = math.degrees(he['phi']), math.degrees(he['std_phi'])
    (px, py), (spx, spy) = [v * 1000 for v in he['p']], [v * 1000 for v in he['std_p']]
    print(f'    LiDAR yaw {phi_d:+.3f}° ± {sphi_d:.3f}°,  x {px:+.1f} ± {spx:.1f} mm,'
          f'  y {py:+.1f} ± {spy:.1f} mm   (공칭 {math.degrees(yaw0):+.3f}°, '
          f'{x0 * 1000:+.1f}, {y0 * 1000:+.1f} mm)')
    rms = he['rms_mm']
    print(f'    잔차 RMS {rms:.2f} mm (A·X와 X·B의 이동 차이)')
    print(f'    몸 기울기 roll {math.degrees(body[0]):+.3f}°, pitch {math.degrees(body[1]):+.3f}°')
    he_entry = {'yaw_deg': math.degrees(he['phi']), 'x_mm': he['p'][0] * 1000,
                'y_mm': he['p'][1] * 1000, 'std_yaw_deg': math.degrees(he['std_phi']),
                'std_x_mm': he['std_p'][0] * 1000, 'std_y_mm': he['std_p'][1] * 1000,
                'pairs': used, 'rms_mm': he['rms_mm'], 'scan_offset_s': delta,
                'wheels': wheels_used, 'sweep': names[best]}
    out = args.out or os.path.splitext(args.data)[0] + '_lidar_base.yaml'

    if not args.lidar_cam:
        t_base_lidar = lidar_from_hand_eye(he, t_base_lidar0, body)
        rot, pos = cm.difference(t_base_lidar0, t_base_lidar)
        print(f'    -> LiDAR 공칭 대비 변화 회전 {rot:.3f}°, 위치 {pos:.1f} mm '
              '(z, roll, pitch는 공칭 그대로)')
        if args.truth:
            tyaw, tx, ty = lidar_in_level(cm.sensor_matrix(cm.load(args.truth), 'lidar'), body)
            print(f'[정답과 비교] 손-눈: yaw 오차 {math.degrees(wrap(he["phi"] - tyaw)):+.3f}°, '
                  f'x {(he["p"][0] - tx) * 1000:+.1f} mm, y {(he["p"][1] - ty) * 1000:+.1f} mm')
        print(f'    (깊이 영상 {len(data["depth"])}장은 --lidar-cam을 줄 때 바닥 평면에 쓴다)')
        result = {
            'source': 'estimated',
            'note': (f'lidar_base_calib.py ({args.data}): 손-눈만 (LiDAR yaw, x, y). '
                     'z, roll, pitch는 공칭'),
            'sensors': {'lidar': pose_entry('base_link', cm.LIDAR, t_base_lidar)},
            'hand_eye': he_entry,
            'body_tilt_deg': [math.degrees(v) for v in body],
        }
        with open(out, 'w') as f:
            yaml.safe_dump(result, f, sort_keys=False, allow_unicode=True)
        print(f'saved {out}')
        return

    lc = cm.load(args.lidar_cam)
    t_color_lidar = np.array(lc['matrix'], dtype=float)
    edges = cm.urdf_edges(cm.run_xacro(args.calib))
    t_color_depth = cm.relative(edges, cm.COLOR, DEPTH)
    t_screw_color = cm.relative(edges, cm.SCREW, cm.COLOR)
    t_base_color0 = cm.sensor_matrix(nominal, 'camera') @ t_screw_color

    # 2) 바닥
    k = np.array(meta['K']).reshape(3, 3)
    n_b, _ = floor_in_base(body)
    n_guess = (t_base_color0 @ t_color_depth)[:3, :3].T @ n_b
    odo = wo.integrate(data['joint'][:, 1], data['joint'][:, 2], wheels_used)
    kinds = frame_kinds(data['depth_t'], jt, odo)
    fits, fit_kinds = [], []
    for depth, kind in zip(data['depth'], kinds):
        f = fit_floor(depth_points(depth, k, meta['stride']), n_guess)
        if f is not None and f[2] > 300:
            fits.append(f)
            fit_kinds.append(kind)
    if not fits:
        raise SystemExit('깊이 영상에서 바닥을 못 찾음')
    fit_kinds = np.array(fit_kinds)
    ns = np.array([f[0] for f in fits])
    ds = np.array([abs(f[1]) for f in fits])
    n_img = len(data['depth'])
    print(f'[2] 바닥 평면 (영상 {len(fits)}/{n_img}장, 장당 바닥 점 중앙값 '
          f'{int(np.median([f[2] for f in fits]))}개, 평면 잔차 중앙값 '
          f'{np.median([f[3] for f in fits]) * 1000:.1f} mm)')
    print('    로봇 상태별 (오도메트리로 구분)  장 수 | 바닥까지 mm 평균 ± 표준편차 | 방향 흩어짐 ° '
          '| 전체 평균과의 방향 차 °')
    n_all = ns.mean(axis=0) / np.linalg.norm(ns.mean(axis=0))
    for kind, label in KIND_LABELS.items():
        m = fit_kinds == kind
        if not m.any():
            continue
        nk = ns[m].mean(axis=0) / np.linalg.norm(ns[m].mean(axis=0))
        sp = np.degrees(np.arccos(np.clip(ns[m] @ nk, -1, 1))).mean()
        off = math.degrees(math.acos(min(1.0, float(nk @ n_all))))
        print(f'      {label:16s} {m.sum():4d} | {ds[m].mean() * 1000:7.1f} ± '
              f'{ds[m].std() * 1000:5.1f} | {sp:6.3f} | {off:6.3f}')
    pool = fit_kinds == 'still' if args.floor_frames == 'still' else np.ones(len(fits), bool)
    if pool.sum() < 3:
        print(f'    (서 있는 영상이 {pool.sum()}장뿐이라 모든 영상에서 고름)')
        pool = np.ones(len(fits), bool)
    idx = np.flatnonzero(pool)
    n_c, d_c, ok, why = select_floor([fits[i] for i in idx])
    use = np.zeros(len(fits), bool)
    use[idx[ok]] = True
    sel_ang = np.degrees(np.arccos(np.clip(ns[use] @ n_c, -1, 1)))
    few, off = why['few'], why['off']
    print(f'    고른 영상 {use.sum()}/{pool.sum()}장 (바닥 점이 적어 뺌 {few}장, '
          f'중앙값에서 벗어나 뺌 {off}장): 바닥까지 {-d_c * 1000:.1f} ± '
          f'{ds[use].std() * 1000:.1f} mm, 방향 흩어짐 {sel_ang.mean():.3f}°')
    print(f'    몸 기울기 roll {math.degrees(body[0]):+.3f}°, pitch {math.degrees(body[1]):+.3f}°')

    # 3) 잇기
    t_base_color, res = combine((n_c, d_c), he, t_color_lidar, t_color_depth, body,
                                t_base_color0)
    t_base_lidar = t_base_color @ t_color_lidar
    t_base_screw = t_base_color @ np.linalg.inv(t_screw_color)
    print(f'[3] 잇기: 남은 잔차 최대 {np.abs(res).max():.1e} (0이면 여섯 조건을 모두 만족)')
    for name, t0, t1 in (('lidar', t_base_lidar0, t_base_lidar),
                         ('camera', cm.sensor_matrix(nominal, 'camera'), t_base_screw)):
        rot, pos = cm.difference(t0, t1)
        print(f'    {name:7s} 공칭 대비 변화 회전 {rot:.3f}°, 위치 {pos:.1f} mm')

    if args.truth:
        truth = cm.load(args.truth)
        print('[정답과 비교] (시뮬레이션 채점 전용)  오차 = 추정 - 정답')
        print('    센서     |    회전 °  (roll, pitch, yaw)        |  위치 mm (x, y, z)')
        for name, est, nom in (('lidar', t_base_lidar, t_base_lidar0),
                               ('camera', t_base_screw, cm.sensor_matrix(nominal, 'camera'))):
            tr = cm.sensor_matrix(truth, name)
            for label, t in (('공칭', nom), ('추정', est)):
                rot, pos, drpy, dxyz = errors(t, tr)
                print(f'    {name:6s} {label} | {rot:6.3f}  ({drpy[0]:+.2f}, {drpy[1]:+.2f}, '
                      f'{drpy[2]:+.2f}) | {pos:5.1f}  ({dxyz[0]:+.1f}, {dxyz[1]:+.1f}, '
                      f'{dxyz[2]:+.1f})')
        tyaw, tx, ty = lidar_in_level(cm.sensor_matrix(truth, 'lidar'), body)
        e_yaw = math.degrees(wrap(he['phi'] - tyaw))
        e_x, e_y = (he['p'][0] - tx) * 1000, (he['p'][1] - ty) * 1000
        print(f'    손-눈만: yaw 오차 {e_yaw:+.3f}°, x {e_x:+.1f} mm, y {e_y:+.1f} mm')

    result = {
        'source': 'estimated',
        'note': (f'lidar_base_calib.py ({args.data}): 손-눈(LiDAR yaw, x, y) + 바닥 평면'
                 f'(카메라 roll, pitch, 높이) + LiDAR-카메라 관계 ({args.lidar_cam})'),
        'sensors': {'lidar': pose_entry('base_link', cm.LIDAR, t_base_lidar),
                    'camera': pose_entry('base_link', cm.SCREW, t_base_screw)},
        'hand_eye': he_entry,
        'floor': {'distance_mm': -d_c * 1000, 'normal_depth_frame': [float(v) for v in n_c],
                  'frames': int(use.sum()), 'frames_kind': args.floor_frames,
                  'body_tilt_deg': [math.degrees(v) for v in body]},
    }
    with open(out, 'w') as f:
        yaml.safe_dump(result, f, sort_keys=False, allow_unicode=True)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
