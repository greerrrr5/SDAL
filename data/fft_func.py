import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft, resample
import os

def to_freq_domain(X, k_ratio=0.5, resample_back = False):
    """
    将输入的时域信号转为频域幅度谱（rFFT abs）
    Args:
        X: numpy array, shape (N, T, C)
        k_ratio: float, 取前多少比例的频点 (0~1)
    Returns:
        freqX: numpy array, shape (N, K, C)
    """
    N, T, C = X.shape
    # 1. rFFT 变换 (保留正频部分)
    freq_full = np.fft.rfft(X, axis=1)  # shape (N, T//2 + 1, C)
    # 2. 取幅度谱
    mag = np.abs(freq_full)
    # 3. 截取前 K 个频率分量
    K = int((T // 2 + 1) * k_ratio)
    freqX = mag[:, :K, :]
    if resample_back and K !=T:
        freqX = resample(freqX, num=T, axis=1)  # (N, T, C)
    return freqX

def concat_time_freq(X, k_ratio=0.5, norm=True, include_phase=False, phase_weight=0.1):
    """
    将时域信号与频域信号拼接，可选择包含相位谱信息
    Args:
        X: numpy array, shape (N, T, C)
        k_ratio: float, 取前多少比例的频点
        norm: bool, 是否对时域和频域部分分别归一化到相似尺度
        include_phase: bool, 是否包含相位谱信息
        phase_weight: float, 相位谱的权重（通常幅度谱更重要）
    Returns:
        concatX: numpy array, shape (N, T + K, C) 或 (N, T + 2K, C) 如果包含相位谱
    """
    if include_phase:
        freqX_mag, freqX_phase = to_freq_domain_with_phase(X, k_ratio=k_ratio)
        print(f"[DEBUG] freqX_mag.shape={freqX_mag.shape}, freqX_phase.shape={freqX_phase.shape}, X.shape={X.shape}")
        
        if norm:
            # 对三个部分分别做标准化
            time_mean, time_std = X.mean(axis=(0, 1), keepdims=True), X.std(axis=(0, 1), keepdims=True) + 1e-6
            mag_mean, mag_std = freqX_mag.mean(axis=(0, 1), keepdims=True), freqX_mag.std(axis=(0, 1), keepdims=True) + 1e-6
            phase_mean, phase_std = freqX_phase.mean(axis=(0, 1), keepdims=True), freqX_phase.std(axis=(0, 1), keepdims=True) + 1e-6
            
            X_norm = (X - time_mean) / time_std
            freqX_mag_norm = (freqX_mag - mag_mean) / mag_std
            # 相位谱乘以权重，因为相位通常在[-pi, pi]范围内，与幅度谱尺度不同
            freqX_phase_norm = (freqX_phase - phase_mean) / phase_std * phase_weight
        else:
            X_norm, freqX_mag_norm, freqX_phase_norm = X, freqX_mag, freqX_phase * phase_weight
        
        # 拼接：时间维度上拼接 [时域, 频域幅度谱, 频域相位谱]
        concatX = np.concatenate([X_norm, freqX_mag_norm, freqX_phase_norm], axis=1)
    else:
        # 原有的逻辑
        freqX = to_freq_domain(X, k_ratio=k_ratio)
        print(f"[DEBUG] freqX.shape={freqX.shape}, X.shape={X.shape}")
        if norm:
            time_mean, time_std = X.mean(axis=(0, 1), keepdims=True), X.std(axis=(0, 1), keepdims=True) + 1e-6
            freq_mean, freq_std = freqX.mean(axis=(0, 1), keepdims=True), freqX.std(axis=(0, 1), keepdims=True) + 1e-6
            X_norm = (X - time_mean) / time_std
            freqX_norm = (freqX - freq_mean) / freq_std
        else:
            X_norm, freqX_norm = X, freqX
        concatX = np.concatenate([X_norm, freqX_norm], axis=1)
    
    return concatX
