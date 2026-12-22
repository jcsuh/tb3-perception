#!/usr/bin/env python3
"""
정지 상태로 오래 녹화한 IMU bag에서 Allan 분산으로 노이즈 파라미터를 구한다 (실제 단계 R1).

구하는 값 (축마다, Kalibr와 같은 연속 시간 단위)
- 노이즈 밀도 N: 기울기 -1/2 구간을 τ = 1 s로 연장한 값
  (gyro rad/s/√Hz, accel m/s²/√Hz)
- 랜덤 워크 K: σ²(τ) = N²/τ + (상수) + K²τ/3 을 맞춘 값 (+1/2 기울기 선을 τ = 3 s로 연장한 값과 같다)
  (gyro rad/s²/√Hz, accel m/s³/√Hz)
  가장 긴 τ에서도 랜덤 워크 몫이 절반이 안 되면 녹화 시간 안에 제대로 안 보인 것이므로,
  상한값 σ(τ)·√(3/τ) (σ²(τ) ≥ K²τ/3 에서 나옴, 가장 긴 τ에서 계산)을 내고 upper_bound로 표시한다.
- 바이어스 불안정성 B: 곡선의 최솟값 / 0.664

믿을 수 있는 τ 범위
- 아래쪽: 샘플 20개 이상 (D435i는 accel 100 Hz를 200 Hz로 선형 보간해서
  아주 짧은 τ에서는 노이즈가 실제보다 작게 보인다)
- 위쪽: 녹화 시간의 1/10 (덩어리가 10개보다 적으면 추정 오차가 커진다)

사용 예:
  python3 allan_variance.py ~/bags/allan/d435i_imu_1221_2332 /camera/camera/imu --out ~/allan/d435i
  python3 allan_variance.py ~/bags/allan/base_imu_1221_2332 /imu --out ~/allan/base
결과: <out>.png (Allan 곡선), <out>.yaml (축별 값 + Kalibr/real.yaml에 넣을 값)
"""
import argparse
import os

import numpy as np
from scipy.optimize import nnls

B_FACTOR = 0.664            # 바이어스 불안정성: 최소 σ = 0.664 B (IEEE Std 952)
SLOPE_TOL_WHITE = 0.1       # 기울기 -1/2 구간으로 인정하는 허용 오차


def allan_deviation(x, rate, points_per_decade=20):
    """
    겹치는(overlapping) Allan 편차를 구한다.

    x: 일정한 주기로 얻은 샘플 (각속도 또는 가속도), rate: 샘플 주기 (Hz)
    돌려주는 값: (τ 배열 [s], σ(τ) 배열)
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    theta = np.concatenate(([0.0], np.cumsum(x))) / rate      # 적분값 (각도, 속도)
    m_max = (n - 1) // 2
    ms = np.unique(np.logspace(0, np.log10(m_max),
                               int(np.log10(m_max) * points_per_decade) + 1).astype(int))
    taus, adev = [], []
    for m in ms:
        tau = m / rate
        d = theta[2 * m:] - 2.0 * theta[m:-m] + theta[:-2 * m]
        taus.append(tau)
        adev.append(np.sqrt(np.mean(d * d) / (2.0 * tau * tau)))
    return np.array(taus), np.array(adev)


def fit_noise(taus, adev, rate, duration):
    """
    Allan 곡선에서 N, K, B를 구한다.

    돌려주는 값: dict (N, K, K_upper_bound, B, tau_B, 사용한 τ 범위)
    """
    tau_lo, tau_hi = 20.0 / rate, duration / 10.0
    ok = (taus >= tau_lo) & (taus <= tau_hi)
    t, s = taus[ok], adev[ok]
    lt, ls = np.log10(t), np.log10(s)
    slope = np.gradient(ls, lt)
    i_min = int(np.argmin(s))

    # N: 최솟값보다 왼쪽에서 기울기가 -1/2 근처인 점들 → σ·√τ (τ = 1 s 값)
    white = (np.abs(slope + 0.5) < SLOPE_TOL_WHITE) & (np.arange(len(t)) <= i_min)
    if white.any():
        n_val = float(10 ** np.median(ls[white] + 0.5 * lt[white]))
    else:                                    # 상한값 (σ² ≥ N²/τ)
        n_val = float(np.min(s * np.sqrt(t)))

    # K: σ²(τ) = a/τ + b + K²τ/3 을 범위 전체에 맞춘다 (상대 오차 기준, 계수는 0 이상).
    # 기울기만 보는 방법은 긴 τ에서 점이 적어 곡선이 출렁이면 +1/2 구간을 놓친다.
    # 가중치를 측정값(σ²)으로 나누면 우연히 낮게 나온 점에 끌려가므로, 맞춘 모델 값으로
    # 바꿔 가며 몇 번 다시 푼다 (반복 재가중 최소제곱).
    design = np.column_stack([1.0 / t, np.ones_like(t), t / 3.0])
    var = s * s
    model = var.copy()
    for _ in range(5):
        coef, _ = nnls(design / model[:, None], var / model)
        model = np.maximum(design @ coef, 1e-300)
    k_fit = float(np.sqrt(coef[2]))
    # 가장 긴 τ에서 랜덤 워크 몫이 절반 이상이어야 "보였다"고 인정, 아니면 상한값
    k_upper = bool(coef[2] * t[-1] / 3.0 < 0.5 * s[-1] ** 2)
    k_val = float(s[-1] * np.sqrt(3.0 / t[-1])) if k_upper else k_fit

    return {'N': n_val, 'K': k_val, 'K_upper_bound': k_upper,
            'B': float(s[i_min] / B_FACTOR), 'tau_B': float(t[i_min]),
            'tau_range': [float(t[0]), float(t[-1])],
            'K_fit': k_fit, 'n_white_points': int(white.sum())}


def check_stamps(stamps, recv, rate):
    """헤더 시각과 수신 시각으로 빠진 샘플, 시각 되감김, 수신 끊김을 센다."""
    dt = np.diff(stamps)
    gaps = dt > 2.0 / rate
    missing = int(np.sum(np.round(dt[gaps] * rate) - 1)) if gaps.any() else 0
    rdt = np.diff(recv)
    return {'header_backwards': int(np.sum(dt <= 0)),
            'header_gaps': int(gaps.sum()), 'missing_samples_est': missing,
            'header_max_gap_s': float(dt.max()),
            'recv_gaps_over_0.5s': int(np.sum(rdt > 0.5)),
            'recv_max_gap_s': float(rdt.max())}


def read_bag(bag_dir, topic, battery_topic='/battery_state'):
    """Bag에서 IMU (헤더 시각, 수신 시각, gyro, accel)와 배터리 전압을 읽는다."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import BatteryState, Imu

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id='mcap'),
                rosbag2_py.ConverterOptions(input_serialization_format='cdr',
                                            output_serialization_format='cdr'))
    names = {tm.name for tm in reader.get_all_topics_and_types()}
    if topic not in names:
        raise SystemExit(f'{topic} 토픽이 bag에 없다: {sorted(names)}')
    topics = [topic] + ([battery_topic] if battery_topic in names else [])
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))

    stamps, recv, gyro, accel, volts = [], [], [], [], []
    while reader.has_next():
        name, data, t_recv = reader.read_next()
        if name == battery_topic:
            volts.append(deserialize_message(data, BatteryState).voltage)
            continue
        msg = deserialize_message(data, Imu)
        stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        recv.append(t_recv * 1e-9)
        w, a = msg.angular_velocity, msg.linear_acceleration
        gyro.append((w.x, w.y, w.z))
        accel.append((a.x, a.y, a.z))
        if len(stamps) % 500000 == 0:
            print(f'  {len(stamps)} samples read...', flush=True)
    return (np.array(stamps), np.array(recv), np.array(gyro), np.array(accel),
            np.array(volts))


def plot(curves, fits, title, path):
    """Gyro, accel Allan 곡선과 맞춘 선(-1/2, +1/2)을 PNG로 저장한다."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, sensor, unit in ((axes[0], 'gyro', 'rad/s'), (axes[1], 'accel', 'm/s²')):
        for k, axis in enumerate('xyz'):
            taus, adev = curves[sensor][k]
            ax.loglog(taus, adev, lw=1.2, label=axis)
            f = fits[sensor][k]
            ax.loglog(taus, f['N'] / np.sqrt(taus), ':', lw=0.8, color=f'C{k}')
            ax.loglog(taus, f['K'] * np.sqrt(taus / 3.0), '--' if not f['K_upper_bound'] else '-.',
                      lw=0.8, color=f'C{k}')
            ax.plot(f['tau_B'], f['B'] * B_FACTOR, 'o', color=f'C{k}', ms=4)
        lo, hi = fits[sensor][0]['tau_range']
        ax.axvspan(lo, hi, color='0.9', zorder=0, label='fit range')
        ax.set_ylim(min(c[1].min() for c in curves[sensor]) / 3,
                    max(c[1].max() for c in curves[sensor]) * 3)
        ax.set_xlabel('τ (s)')
        ax.set_ylabel(f'Allan deviation σ(τ) ({unit})')
        ax.set_title(f'{sensor}   (dotted: N, dashed: K, dash-dot: K upper bound)', fontsize=9)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(loc='upper right')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main():
    """명령줄에서 실행할 때의 시작점."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('bag')
    ap.add_argument('topic')
    ap.add_argument('--out', required=True, help='결과 파일 이름 (확장자 없이)')
    ap.add_argument('--skip', type=float, default=0.0, help='앞부분 버릴 시간 (s, 예열)')
    args = ap.parse_args()

    import yaml
    bag = os.path.expanduser(args.bag)
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    print(f'reading {bag} {args.topic}')
    stamps, recv, gyro, accel, volts = read_bag(bag, args.topic)
    keep = recv >= recv[0] + args.skip
    stamps, recv, gyro, accel = stamps[keep], recv[keep], gyro[keep], accel[keep]
    duration = recv[-1] - recv[0]
    rate = (len(recv) - 1) / duration                 # 수신 시각 기준 평균 주기
    nominal = float(np.round(rate))
    checks = check_stamps(stamps, recv, nominal)
    print(f'{len(recv)} samples, {duration / 3600:.2f} h, {rate:.3f} Hz '
          f'(nominal {nominal:.0f})')
    print('stamp checks:', checks)

    curves = {'gyro': [], 'accel': []}
    fits = {'gyro': [], 'accel': []}
    for sensor, data in (('gyro', gyro), ('accel', accel)):
        for k in range(3):
            taus, adev = allan_deviation(data[:, k], nominal)
            curves[sensor].append((taus, adev))
            fits[sensor].append(fit_noise(taus, adev, nominal, duration))

    print(f'\n{"":6s}{"axis":5s}{"N (noise density)":>20s}{"K (random walk)":>22s}'
          f'{"B (bias instab.)":>20s}{"τ_B (s)":>10s}')
    for sensor in ('gyro', 'accel'):
        for k, axis in enumerate('xyz'):
            f = fits[sensor][k]
            kmark = '≤' if f['K_upper_bound'] else ' '
            print(f'{sensor:6s}{axis:5s}{f["N"]:20.3e}{kmark:>12s}{f["K"]:10.3e}'
                  f'{f["B"]:20.3e}{f["tau_B"]:10.1f}')

    def worst(sensor, key):
        return max(f[key] for f in fits[sensor])

    summary = {
        'gyroscope_noise_density': worst('gyro', 'N'),
        'gyroscope_random_walk': worst('gyro', 'K'),
        'accelerometer_noise_density': worst('accel', 'N'),
        'accelerometer_random_walk': worst('accel', 'K'),
        'update_rate': nominal,
    }
    result = {
        'bag': bag, 'topic': args.topic, 'skip_s': args.skip,
        'samples': int(len(recv)), 'duration_s': float(duration),
        'rate_hz': float(rate), 'stamp_checks': checks,
        'battery_voltage': ({'min': float(volts.min()), 'max': float(volts.max())}
                            if len(volts) else None),
        'axes': {s: {a: fits[s][k] for k, a in enumerate('xyz')} for s in fits},
        'kalibr_raw_max_over_axes': summary,
        'notes': [
            'Kalibr 값은 세 축 중 가장 큰 값 (보수적). 정지 상태 값이므로 움직이며 찍은 데이터에는 '
            '보통 몇 배 키워서 쓴다.',
            'K_upper_bound: true면 녹화 시간 안에 +1/2 구간이 없어서 상한값.',
            'K는 녹화 길이에 비해 긴 τ에서 정해지므로 5시간 녹화로도 ±40% 정도 흔들린다 '
            '(가짜 데이터 10번 시험에서 참값의 0.4–1.0배). N은 ±1% 수준.',
        ],
    }
    with open(out + '.yaml', 'w') as fh:
        yaml.safe_dump(result, fh, sort_keys=False, allow_unicode=True)
    plot(curves, fits, f'{args.topic}  {duration / 3600:.2f} h @ {nominal:.0f} Hz',
         out + '.png')
    print('\nKalibr (max over axes):')
    for key, val in summary.items():
        print(f'  {key}: {val:.3e}' if key != 'update_rate' else f'  {key}: {val:.1f}')
    print(f'\nsaved {out}.yaml, {out}.png')


if __name__ == '__main__':
    main()
