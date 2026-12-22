"""Allan 분산 시험 (세션 27): 알고 있는 노이즈를 만들어 넣고 N, K를 되찾는지 확인한다."""
import importlib.util
import os

import numpy as np

_PATH = os.path.join(os.path.dirname(__file__), '..', 'scripts', 'allan_variance.py')
_spec = importlib.util.spec_from_file_location('allan_variance', _PATH)
av = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(av)


def make_imu(rate, hours, n_density, k_walk, seed):
    """흰 노이즈 밀도 N + 바이어스 랜덤 워크 K를 가진 정지 IMU 한 축."""
    rng = np.random.default_rng(seed)
    n = int(rate * 3600 * hours)
    white = n_density * np.sqrt(rate) * rng.standard_normal(n)
    bias = np.cumsum(k_walk / np.sqrt(rate) * rng.standard_normal(n))
    return 0.01 + white + bias, n / rate


def test_recovers_white_noise_and_random_walk():
    rate, n_true, k_true = 100.0, 1.0e-3, 2.0e-4
    x, duration = make_imu(rate, 1.0, n_true, k_true, seed=1)
    taus, adev = av.allan_deviation(x, rate)
    fit = av.fit_noise(taus, adev, rate, duration)
    assert abs(fit['N'] / n_true - 1) < 0.05
    assert not fit['K_upper_bound']
    assert abs(fit['K'] / k_true - 1) < 0.3


def test_white_noise_only_gives_upper_bound():
    rate, n_true = 200.0, 2.4e-4
    x, duration = make_imu(rate, 0.5, n_true, 0.0, seed=2)
    taus, adev = av.allan_deviation(x, rate)
    fit = av.fit_noise(taus, adev, rate, duration)
    assert abs(fit['N'] / n_true - 1) < 0.05
    assert fit['K_upper_bound']
    assert fit['K'] > 0


def test_allan_of_white_noise_matches_theory():
    # 흰 노이즈만 있으면 σ(τ) = N / √τ
    rate, n_true = 50.0, 1.0e-2
    x, _ = make_imu(rate, 0.5, n_true, 0.0, seed=3)
    taus, adev = av.allan_deviation(x, rate)
    sel = (taus > 0.5) & (taus < 20)
    ratio = adev[sel] * np.sqrt(taus[sel]) / n_true
    assert np.all(np.abs(ratio - 1) < 0.1)


def test_check_stamps_counts_gaps_and_resets():
    rate = 20.0
    t = np.arange(100) / rate
    t = np.delete(t, [10, 11, 12])          # 샘플 3개 빠짐
    t[50:] -= 1.0                           # 시각 되감김 1번
    recv = np.arange(len(t)) / rate
    c = av.check_stamps(t, recv, rate)
    assert c['header_gaps'] == 1
    assert c['missing_samples_est'] == 3
    assert c['header_backwards'] == 1
