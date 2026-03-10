import scipy.io as scio
import numpy as np
import pickle
import os
from tsai.data.preparation import SlidingWindow
from sklearn.model_selection import train_test_split
from scipy.signal import resample
# from data.fft_func import *
from fft_func import *

# 17 classes, 16 targeting motions and 1 for rest
# each recording is 5 seconds in duration, sampled at 2048 hz. So each has 10240 time steps.
# each activity performs 7 trials.
# N_samples per class: 43 * 7 * n_windows

# physionet_root = '/home/qzz/Datasets/MTS-datasets/physionet.org/files/'
physionet_root = '/home/liujiali/dataset/physionet.org/files/'
data_dir = physionet_root + 'grabmyo/'

DOWNSAMPLE = True
resample_length = 256 * 5  # downsample to 256 hz
window_len_grabmyo = 128  # each window is 1 sec
stride = 128  # no overlapping
# window_len_grabmyo = 32  # each window is 1 sec
# stride = 32  # no overlapping
GROUP = 'combined'

if GROUP == 'forearm':
    input_channels_grabmyo = 16
elif GROUP == 'wrist':
    input_channels_grabmyo = 12
elif GROUP == 'combined':
    input_channels_grabmyo = 28


N_sessions = 1
N_subjects = 43
N_classes = 16
N_trails = 7
# N_train_trails = 5


def apply_sliding_window(record, cls, window_len, stride):
    sliding_windows, _ = SlidingWindow(window_len=window_len, stride=stride, seq_first=True,
                                       pad_remainder=True, padding_value=0, add_padding_feature=False
                                       )(record)
    sliding_windows = np.transpose(sliding_windows, (0, 2, 1))
    windows_labels = np.ones(sliding_windows.shape[0], dtype=float) * cls

    return sliding_windows, windows_labels


def extract_samples_with_sliding_windows(window_len, stride, group='forearm', resampling=True):
    train_data, test_data = list(), list()
    train_labels, test_labels = list(), list()

    for session in range(1, N_sessions+1):

        for sub in range(1, N_subjects+1):
            filepath = data_dir + 'session{}_participant{}.mat'.format(session, sub)
            mat = scio.loadmat(filepath)  # Dictionary

            if group == 'forearm':
                collections = mat['DATA_FOREARM']  #  7 * 17, trials * activities
            elif group == 'wrist':
                collections = mat['DATA_WRIST']  # 7 * 17,
            elif group == 'combined':
                collections_forearm = mat['DATA_FOREARM']
                collections_wrist = mat['DATA_WRIST']
            else:
                raise ValueError("Wrong sensor group is given")

            ###################### Train-test split on all trials ######################
            for trail in range(0, N_trails):
                for cls in range(0, N_classes):  # Discard the last class 'rest'
                    if group in ['forearm', 'wrist']:
                        record = collections[trail][cls]  # 10240 time steps, 5 sec of 2048 hz
                        record = np.nan_to_num(record)
                    else:
                        record = np.concatenate((collections_forearm[trail][cls],collections_wrist[trail][cls]), axis=1)
                        record = np.nan_to_num(record)
                    if resampling:
                        record = resample(record, resample_length)

                    sliding_windows, windows_labels = apply_sliding_window(record, cls, window_len, stride)

                    train_data.append(sliding_windows)
                    train_labels.append(windows_labels)

    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels)
    return train_data, train_labels

def process_grabmyo_with_fft(k_components=3):
    """
    处理GRABMyo数据集并应用FFT预处理
    """
    print("Loading GRABMyo dataset...")
    trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    
    print(f"原始数据形状:")
    print(f"训练集: {trainX.shape}")  # (samples, 128, channels)
    print(f"标签: {trainy.shape}")
    
    # 应用FFT预处理
    print(f"\n应用FFT预处理 (k={k_components})...")
    
    # 转置为 (samples, channels, time_points) 用于FFT处理
    trainX_t = np.transpose(trainX, (0, 2, 1))  # (samples, channels, 128)
    
    # FFT分解
    decomposed_train = apply_fft_decomposition_to_dataset(
        trainX_t, 
        k=k_components,
        exclude_dc=True,
        normalize_magnitude=False,
        include_negative_freq=True,
        min_magnitude_threshold=0
    )
    
    print(f"FFT分解后形状: {decomposed_train.shape}")  # (samples, channels*k, 128)
    
    # 重构信号
    reconstructed_train = reconstruct_fft_signals(decomposed_train, k=k_components)
    
    # 转置回原始格式 (samples, time_points, channels)
    reconstructed_train_final = np.transpose(reconstructed_train, (0, 2, 1))  # (samples, 128, channels)
    
    print(f"重构后形状: {reconstructed_train_final.shape}")
    
    # 验证重构质量
    print("\n验证重构质量...")
    verify_reconstruction_quality(trainX, reconstructed_train_final)
    
    # 数据集划分
    trainX_final, testX_final, trainy, testy = train_test_split(
        reconstructed_train_final, trainy, test_size=0.25, random_state=0, stratify=trainy
    )
    
    print(f"\n最终数据形状:")
    print(f"训练集: {trainX_final.shape}")
    print(f"测试集: {testX_final.shape}")
    
    ## Save signals to file
    save_path = './savedfft/GRABMyo/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    with open(save_path + 'x_train.pkl', 'wb') as f:
        pickle.dump(trainX_final, f)
    with open(save_path + 'x_test.pkl', 'wb') as f:
        pickle.dump(testX_final, f)
    with open(save_path + 'state_train.pkl', 'wb') as f:
        pickle.dump(trainy, f)
    with open(save_path + 'state_test.pkl', 'wb') as f:
        pickle.dump(testy, f)
    
    print(f"\nFFT预处理完成! 数据保存到: {save_path}")
    
    return trainX_final, testX_final, trainy, testy


def find_optimal_k_for_grabmyo():
    """
    为GRABMyo数据寻找最优k值
    """
    print("寻找GRABMyo数据的最优k值...")
    
    # 加载少量数据进行测试
    trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    
    # 使用少量样本进行测试
    n_test_samples = min(100, len(trainX))
    sample_indices = np.random.choice(len(trainX), n_test_samples, replace=False)
    test_data = trainX[sample_indices]
    
    k_values = [2, 3, 4, 5, 7, 10]
    results = {}
    
    for k in k_values:
        print(f"\n=== 测试 k={k} ===")
        
        # 转置数据
        test_data_t = np.transpose(test_data, (0, 2, 1))
        
        explained_variances = []
        
        for idx in range(len(test_data)):
            sample = test_data_t[idx]  # (channels, time_points)
            
            reconstructed_sample = np.zeros_like(sample)
            
            for channel in range(sample.shape[0]):
                signal = sample[channel, :]
                decomposed = fft_decomposition(signal, k=k)
                reconstructed = np.sum(decomposed, axis=0)
                reconstructed_sample[channel, :] = reconstructed
            
            # 计算解释方差
            total_variance = np.var(sample)
            residual_variance = np.var(sample - reconstructed_sample)
            ev = 1 - residual_variance / total_variance if total_variance > 0 else 0
            explained_variances.append(ev)
        
        avg_variance = np.mean(explained_variances)
        results[k] = avg_variance
        print(f"平均解释方差: {avg_variance:.4f}")
    
    # 找到最优k值
    best_k = max(results, key=results.get)
    print(f"\n=== 最优k值: {best_k} (解释方差: {results[best_k]:.4f}) ===")
    
    # 显示所有结果
    print("\n所有k值结果:")
    for k in sorted(results.keys()):
        print(f"k={k}: 解释方差 = {results[k]:.4f}")
    
    return best_k

if __name__ == "__main__":
    #################################################FFT分解重构################################################
    # optimal_k = find_optimal_k_for_grabmyo()
    # process_grabmyo_with_fft(k_components=2)
    ###################################################频域输入#################################################
    # trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    # trainX_freq = to_freq_domain(trainX, k_ratio=1)
    # trainX, testX, trainy, testy = train_test_split(trainX_freq, trainy, test_size=0.25, random_state=0, stratify=trainy)

    # ## Save signals to file
    # path = './savedrfft_K/GRABMyo_k1/'
    ################################################频域、时域time拼接输入###########################################
    # trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    # trainX_concat = concat_time_freq(trainX, k_ratio=1,norm = False)
    # trainX, testX, trainy, testy = train_test_split(trainX_concat, trainy, test_size=0.25, random_state=0, stratify=trainy)

    # ## Save signals to file
    # path = './savedrfft_K_combined_time/GRABMyo_k1_winlen32_nolap/'
    ################################################频域、时域\一阶差分频域 time拼接输入###########################################
    trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    trainX_orgin, testX_origin, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    trainX = concat_time_freq_difffreq(trainX_orgin, k_ratio=1,norm = True)
    testX = concat_time_freq_difffreq(testX_origin, k_ratio=1,norm = True)
    path = './savedrfft_K_v2_combined_time/GRABMYO_k1/'
    ################################################频域、时域channel拼接输入###########################################
    # trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    # trainX_concat = concat_time_freq_channel(trainX, k_ratio=1)
    # trainX, testX, trainy, testy = train_test_split(trainX_concat, trainy, test_size=0.25, random_state=0, stratify=trainy)

    # ## Save signals to file
    # path = './savedrfft_K_combined_freq/GRABMyo_k1/'
    ################################################频域、时域stftchannel拼接输入###########################################
    # trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    # trainX_concat = concat_time_freq_channel_stft(trainX, k_ratio=1)
    # trainX, testX, trainy, testy = train_test_split(trainX_concat, trainy, test_size=0.25, random_state=0, stratify=trainy)

    # ## Save signals to file
    # path = './savedstft_K/GRABMyo_k1/'
    ################################################origin时域输入##############################################
    # trainX, trainy = extract_samples_with_sliding_windows(window_len_grabmyo, stride, group=GROUP, resampling=DOWNSAMPLE)
    # trainX, testX, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)

    # ## Save signals to file
    # path = './saved/GRABMyo/'


    ###########################################################################################################
    if not os.path.exists(path):
        os.makedirs(path)

    with open(path + '/x_train.pkl', 'wb') as f:
        pickle.dump(trainX, f)  # trainX tasks around 500 MB
    with open(path + '/x_test.pkl', 'wb') as f:
        pickle.dump(testX, f)
    with open(path + '/state_train.pkl', 'wb') as f:
        pickle.dump(trainy, f)
    with open(path + '/state_test.pkl', 'wb') as f:
        pickle.dump(testy, f)