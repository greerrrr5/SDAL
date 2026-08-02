import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import stft, resample
import os
# added by greer
def fft_decomposition(signal, k=3, exclude_dc=True, normalize_magnitude=False, 
                     include_negative_freq=True, min_magnitude_threshold=0):
    """
    增强版的FFT分解函数
    """
    n = len(signal)
    
    # 1. 执行FFT
    fft_result = np.fft.fft(signal)
    frequencies = np.fft.fftfreq(n)
    
    # 2. 计算幅度谱
    magnitudes = np.abs(fft_result)
    
    # 参数1: 是否排除直流分量
    if exclude_dc:
        magnitudes[0] = 0
    
    # 参数2: 是否对幅度谱进行归一化
    if normalize_magnitude and np.max(magnitudes) > 0:
        magnitudes = magnitudes / np.max(magnitudes)
    
    # 参数3: 设置最小幅度阈值
    valid_indices = magnitudes > min_magnitude_threshold
    magnitudes[~valid_indices] = 0
    
    # 3. 找到最大的k-1个频点
    if np.sum(magnitudes > 0) < k-1:
        # 如果有效频点不足，使用所有有效频点
        top_k_indices = np.where(magnitudes > 0)[0]
    else:
        top_k_indices = np.argsort(magnitudes)[-(k-1):][::-1]
    
    # 4. 为每个主要频点创建频域掩码
    decomposed_channels = []
    
    for idx in top_k_indices:
        single_freq_fft = np.zeros_like(fft_result, dtype=complex)
        single_freq_fft[idx] = fft_result[idx]
        
        # 参数4: 是否包含负频率对称分量
        if include_negative_freq and idx != 0 and idx != n//2:
            symmetric_idx = n - idx
            single_freq_fft[symmetric_idx] = fft_result[symmetric_idx]
        
        time_domain_signal = np.fft.ifft(single_freq_fft).real
        decomposed_channels.append(time_domain_signal)
    
    # 5. 计算剩余信号分量
    remaining_fft = fft_result.copy()
    for idx in top_k_indices:
        remaining_fft[idx] = 0
        if include_negative_freq and idx != 0 and idx != n//2:
            symmetric_idx = n - idx
            remaining_fft[symmetric_idx] = 0
    
    remaining_signal = np.fft.ifft(remaining_fft).real
    decomposed_channels.append(remaining_signal)
    
    # 确保所有分量长度一致并堆叠
    return np.stack(decomposed_channels, axis=0)  # 形状: (k, n)
# added by greer
def apply_fft_decomposition_to_dataset(data, k=3, **fft_kwargs):
    # 出正确形状
    # 确保数据格式为 (n_samples, channels, time_points)
    if data.shape[1] == 200 and data.shape[2] == 3:
        print(f"调整数据形状: {data.shape} -> ({data.shape[0]}, 3, 200)")
        data = np.transpose(data, (0, 2, 1))
    
    n_samples, n_channels, seq_len = data.shape
    print(f"开始FFT分解: {n_samples}个样本, {n_channels}个通道, 序列长度{seq_len}")
    
    # 预分配结果数组
    result_shape = (n_samples, n_channels * k, seq_len)
    decomposed_data = np.zeros(result_shape)
    
    for i in range(n_samples):
        if i % 1000 == 0:
            print(f"处理样本 {i}/{n_samples}")
            
        for channel in range(n_channels):
            # 对每个通道进行FFT分解
            decomposed = fft_decomposition(data[i, channel], k=k, **fft_kwargs)
            
            # 将分解结果放入正确位置
            start_idx = channel * k
            end_idx = (channel + 1) * k
            decomposed_data[i, start_idx:end_idx, :] = decomposed
    
    print(f"FFT分解完成: {data.shape} -> {decomposed_data.shape}")
    return decomposed_data
# added by greer
def reconstruct_fft_signals(decomposed_data, k=3):
    """
    修复版的重构函数
    """
    if len(decomposed_data.shape) != 3:
        print(f"错误: decomposed_data 形状不正确，期望3维，实际得到{len(decomposed_data.shape)}维")
        print(f"当前形状: {decomposed_data.shape}")
        return None
    
    n_samples, total_channels, seq_len = decomposed_data.shape
    n_original_channels = total_channels // k
    
    if total_channels % k != 0:
        print(f"错误: 总通道数{total_channels}不能被k={k}整除")
        return None
    
    print(f"重构信号: {decomposed_data.shape} -> ({n_samples}, {n_original_channels}, {seq_len})")
    
    # 预分配结果数组
    reconstructed_data = np.zeros((n_samples, n_original_channels, seq_len))
    
    for i in range(n_samples):
        for channel in range(n_original_channels):
            # 提取该原始通道的所有k个分量
            start_idx = channel * k
            end_idx = (channel + 1) * k
            channel_components = decomposed_data[i, start_idx:end_idx, :]
            
            # 将所有分量相加重构原始信号
            reconstructed_channel = np.sum(channel_components, axis=0)
            reconstructed_data[i, channel, :] = reconstructed_channel
    
    return reconstructed_data
    
# added by greer
def verify_reconstruction_quality(original_data, reconstructed_data):
    """
    修复版的验证函数 - 处理形状不匹配问题
    """
    print("\n=== FFT重构质量验证 ===")
    
    # 打印形状信息用于调试
    print(f"原始数据形状: {original_data.shape}")
    print(f"重构数据形状: {reconstructed_data.shape}")
    
    # 确保两个数据形状一致
    if original_data.shape != reconstructed_data.shape:
        print("数据形状不匹配，尝试调整...")
        
        # 如果原始数据是 (samples, time_points, channels)
        if original_data.shape[1] == 200 and original_data.shape[2] == 3:
            # 重构数据应该是 (samples, channels, time_points)，需要转置
            if reconstructed_data.shape[1] == 3 and reconstructed_data.shape[2] == 200:
                reconstructed_data = np.transpose(reconstructed_data, (0, 2, 1))
                print(f"调整后重构数据形状: {reconstructed_data.shape}")
        
        # 如果重构数据是 (samples, time_points, channels)
        elif reconstructed_data.shape[1] == 200 and reconstructed_data.shape[2] == 3:
            # 原始数据应该是 (samples, channels, time_points)，需要转置
            if original_data.shape[1] == 3 and original_data.shape[2] == 200:
                original_data = np.transpose(original_data, (0, 2, 1))
                print(f"调整后原始数据形状: {original_data.shape}")
    
    # 再次检查形状
    if original_data.shape != reconstructed_data.shape:
        print(f"❌ 无法匹配形状: 原始 {original_data.shape} vs 重构 {reconstructed_data.shape}")
        return None, None
    
    n_samples = min(10, len(original_data))
    mse_values = []
    explained_variances = []
    
    for i in range(n_samples):
        original = original_data[i]  # (200, 3) 或 (3, 200)
        reconstructed = reconstructed_data[i]  # 应该与original形状相同
        
        mse = np.mean((original - reconstructed) ** 2)
        total_variance = np.var(original)
        residual_variance = np.var(original - reconstructed)
        explained_variance = 1 - residual_variance / total_variance if total_variance > 0 else 0
        
        mse_values.append(mse)
        explained_variances.append(explained_variance)
    
    avg_mse = np.mean(mse_values)
    avg_variance = np.mean(explained_variances)
    
    print(f"平均重构误差 (MSE): {avg_mse:.6f}")
    print(f"平均解释方差: {avg_variance:.4f} ({avg_variance*100:.2f}%)")
    
    if avg_variance > 0.95:
        print("✅ 重构质量优秀")
    elif avg_variance > 0.90:
        print("✅ 重构质量良好")
    elif avg_variance > 0.85:
        print("⚠️  重构质量可接受")
    else:
        print("❌ 重构质量较差")
    
    return avg_mse, avg_variance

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
def concat_time_freq_difffreq(X, k_ratio=0.5, norm=True):
    # 1. 原始信号的 FFT
    freq_raw = np.fft.rfft(X, axis=1)
    mag_raw = np.log1p(np.abs(freq_raw)) # Log 增强
    
    # 2. 差分信号的 FFT (捕捉非平稳变化)
    X_diff = np.diff(X, axis=1, prepend=X[:, :1, :]) # 保持长度一致
    freq_diff = np.fft.rfft(X_diff, axis=1)
    mag_diff = np.log1p(np.abs(freq_diff))
    
    # 3. 截取并拼接
    k = int(mag_raw.shape[1] * k_ratio)
    # 拼接：[原始时域, 原始频域, 差分频域]
    concatX = np.concatenate([X, mag_raw[:, :k, :], mag_diff[:, :k, :]], axis=1)
    
    # 4. 统一标准化
    if norm:
        mean = concatX.mean(axis=(0, 1), keepdims=True)
        std = concatX.std(axis=(0, 1), keepdims=True) + 1e-6
        concatX = (concatX - mean) / std
        
    return concatX
    
def concat_time_freq_bandnorm(X, k_ratio=0.5, norm=True, alpha='auto'):
    """
    时域 + 带通归一化频域 rFFT 幅度谱 拼接
    支持 WISDM / GRABMYO / HAR / UWave / DSA 全数据集统一处理
    """
    N, T, C = X.shape

    # ===== 1. 时域标准化 =====
    time_mean = X.mean(axis=(0,1), keepdims=True)
    time_std  = X.std(axis=(0,1), keepdims=True) + 1e-6
    X_norm = (X - time_mean) / time_std

    # ===== 2. rFFT 幅度谱 =====
    freq_full = np.fft.rfft(X, axis=1)
    mag = np.abs(freq_full)
    K = int((T//2 + 1) * k_ratio)
    freqX = mag[:, :K, :]   # (N, K, C)

    # ===== 3. Band-wise Normalization =====
    if norm:
        # 3 个频段
        b1 = K//3
        b2 = 2*K//3

        low  = freqX[:, :b1]
        mid  = freqX[:, b1:b2]
        high = freqX[:, b2:]

        def norm_band(band):
            mean = band.mean(axis=(0,1), keepdims=True)
            std  = band.std(axis=(0,1), keepdims=True) + 1e-6
            return (band - mean) / std, mean, std

        low_n , low_m , low_s  = norm_band(low)
        mid_n , mid_m , mid_s  = norm_band(mid)
        high_n, high_m, high_s = norm_band(high)

        freq_norm = np.concatenate([low_n, mid_n, high_n], axis=1)
    else:
        freq_norm = freqX

    # ===== 4. α scaling 自动化 =====
    if alpha == 'auto':
        # 让 freq 与 time 的整体标准差匹配
        std_t = np.std(X_norm)
        std_f = np.std(freq_norm)
        alpha = std_t / (std_f + 1e-6)

    freq_scaled = freq_norm * alpha

    # ===== 5. 拼接 =====
    concatX = np.concatenate([X_norm, freq_scaled], axis=1)
    return concatX


def to_freq_domain_with_phase(X, k_ratio=0.5, resample_back=False):
    """
    将输入的时域信号转为频域幅度谱和相位谱
    Args:
        X: numpy array, shape (N, T, C)
        k_ratio: float, 取前多少比例的频点 (0~1)
        resample_back: bool, 是否重采样回原时间长度
    Returns:
        freqX_mag: numpy array, shape (N, K, C) 幅度谱
        freqX_phase: numpy array, shape (N, K, C) 相位谱
    """
    N, T, C = X.shape
    # 1. rFFT 变换 (保留正频部分)
    freq_full = np.fft.rfft(X, axis=1)  # shape (N, T//2 + 1, C)
    # 2. 分别提取幅度谱和相位谱
    mag = np.abs(freq_full)  # 幅度谱
    phase = np.angle(freq_full)  # 相位谱，范围[-pi, pi]
    
    # 3. 截取前 K 个频率分量
    K = int((T // 2 + 1) * k_ratio)
    freqX_mag = mag[:, :K, :]
    freqX_phase = phase[:, :K, :]
    
    if resample_back and K != T:
        freqX_mag = resample(freqX_mag, num=T, axis=1)
        freqX_phase = resample(freqX_phase, num=T, axis=1)
    
    return freqX_mag, freqX_phase


def concat_time_freq_channel(X, k_ratio=0.5, norm=True):
    """
    将时域信号与频域信号在通道维度上拼接 (channel-concat)
    Args:
        X: numpy array, shape (N, T, C)
        k_ratio: float, 取前多少比例的频点
        norm: bool, 是否对时域和频域部分分别归一化到相似尺度
    Returns:
        concatX: numpy array, shape (N, T, C*2)
    """
    freqX = to_freq_domain(X, k_ratio=k_ratio,resample_back = True)  # -> (N, T, C)
    assert freqX.shape[0] == X.shape[0], "Batch size不一致"
    assert freqX.shape[1] == X.shape[1], "时间长度不一致，请检查 to_freq_domain 重采样逻辑"
    assert freqX.shape[2] == X.shape[2], "通道数应与时域相同"

    if norm:
        # 对两个部分分别归一化，保持尺度一致
        time_mean, time_std = X.mean(axis=(0, 1), keepdims=True), X.std(axis=(0, 1), keepdims=True) + 1e-6
        freq_mean, freq_std = freqX.mean(axis=(0, 1), keepdims=True), freqX.std(axis=(0, 1), keepdims=True) + 1e-6
        X_norm = (X - time_mean) / time_std
        freqX_norm = (freqX - freq_mean) / freq_std
    else:
        X_norm, freqX_norm = X, freqX

    # 通道维度拼接：形状 (N, T, C_time + C_freq)
    concatX = np.concatenate([X_norm, freqX_norm], axis=2)

    print(f"[INFO] concat_time_freq_channel: X={X.shape}, freqX={freqX.shape} -> concatX={concatX.shape}")
    return concatX

    
def to_freq_domain_with_visualization(X, y, k_ratio=0.5, resample_back=False, save_dir=None, fs=None):
    """
    将输入的时域信号转为频域幅度谱，并可视化保存所有样本的频谱图像
    Args:
        X: numpy array, shape (N, T, C) 输入信号
        y: numpy array, shape (N,) 类别标签
        k_ratio: float, 取前多少比例的频点 (0~1)
        resample_back: bool, 是否重采样回原长度
        save_dir: str, 图片保存目录
        fs: float, 采样率（用于频率轴标签，如果为None则使用归一化频率）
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
    
    if resample_back and K != T:
        freqX = resample(freqX, num=T, axis=1)  # (N, T, C)
    
    # 可视化保存所有样本
    if save_dir is not None:
        _save_all_freq_spectrums(X, y, freq_full, freqX, k_ratio, save_dir, fs)
    
    return freqX

def _save_all_freq_spectrums(X, y, freq_full, freqX, k_ratio, save_dir, fs):
    """
    保存所有样本的频谱图像，按类别分文件夹
    """
    if y.ndim > 1:
        y = y.flatten()
        print(f"调试: 已展平 y 数组，新形状: {y.shape}")
    N, T, C = X.shape
    K = freqX.shape[1]
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 计算频率轴
    if fs is not None:
        freqs_full = np.fft.rfftfreq(T, 1/fs)
        freqs_cut = freqs_full[:K]
        freq_label = 'Frequency (Hz)'
    else:
        freqs_full = np.fft.rfftfreq(T)
        freqs_cut = freqs_full[:K]
        freq_label = 'Normalized Frequency'
    
    # 获取所有唯一的类别
    unique_labels = np.unique(y)
    print("y 的数据类型:", type(y))
    print("y 的前10个值:", y[:10])
    print("y 的独特值:", np.unique(y))
    # 为每个类别创建子文件夹
    for label in unique_labels:
        label_dir = os.path.join(save_dir, f'class_{label}')
        os.makedirs(label_dir, exist_ok=True)
    
    # 遍历所有样本
    for i in range(N):
        current_label = y[i]
        label_dir = os.path.join(save_dir, f'class_{current_label}')
        
        # 创建单个样本的频谱图
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Sample {i} - Class {current_label} (k_ratio={k_ratio})', fontsize=14)
        
        # 1. 时域信号（所有通道）
        for channel in range(C):
            axes[0, 0].plot(X[i, :, channel], linewidth=1, label=f'Channel {channel}')
        axes[0, 0].set_title('Time Domain Signal (All Channels)')
        axes[0, 0].set_xlabel('Time Points')
        axes[0, 0].set_ylabel('Amplitude')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 完整频谱（所有通道）
        for channel in range(C):
            mag_full = np.abs(freq_full[i, :, channel])
            axes[0, 1].plot(freqs_full, mag_full, linewidth=1, label=f'Channel {channel}')
        axes[0, 1].axvline(x=freqs_full[K-1] if len(freqs_full) > 0 else 0, 
                          color='r', linestyle='--', alpha=0.7, label=f'Cutoff (K={K})')
        axes[0, 1].set_title('Full Frequency Spectrum (All Channels)')
        axes[0, 1].set_xlabel(freq_label)
        axes[0, 1].set_ylabel('Magnitude')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 截断后的频谱（所有通道）
        for channel in range(C):
            axes[1, 0].plot(freqs_cut, freqX[i, :, channel], linewidth=1, label=f'Channel {channel}')
        axes[1, 0].set_title(f'Truncated Frequency Spectrum\n(First {K} points, {k_ratio*100:.1f}%)')
        axes[1, 0].set_xlabel(freq_label)
        axes[1, 0].set_ylabel('Magnitude')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 频谱热力图（通道×频率）
        if C > 1:
            im = axes[1, 1].imshow(freqX[i].T, aspect='auto', cmap='hot', 
                                  extent=[freqs_cut[0], freqs_cut[-1], C-1, 0])
            axes[1, 1].set_title('Frequency Heatmap (Channels × Frequency)')
            axes[1, 1].set_xlabel(freq_label)
            axes[1, 1].set_ylabel('Channel')
            axes[1, 1].set_yticks(range(C))
            plt.colorbar(im, ax=axes[1, 1], label='Magnitude')
        else:
            # 如果只有一个通道，显示更详细的单通道频谱
            axes[1, 1].plot(freqs_cut, freqX[i, :, 0], linewidth=2, color='blue')
            axes[1, 1].set_title(f'Detailed Single Channel Spectrum')
            axes[1, 1].set_xlabel(freq_label)
            axes[1, 1].set_ylabel('Magnitude')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图片
        filename = os.path.join(label_dir, f'sample_{i:04d}.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close()
        
        # 每100个样本打印进度
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{N} samples...")
    
    print(f"All {N} frequency spectrum images saved to: {save_dir}")
    print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")