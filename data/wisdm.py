import numpy as np
from numpy import dstack
from pandas import read_csv
import pickle
import os
from sklearn.model_selection import train_test_split
from tsai.data.preparation import SlidingWindow
from fft_func import *
"""
https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset

18 classes, 51 subjects, sampling rate 20 Hz, each activity lasts for 3 minutes.
Follow https://www.sciencedirect.com/science/article/abs/pii/S0893608022004270, we use raw phone accelerator modality.
And set window_size and stride as 200. 
"""


# root = '/home/qzz/Datasets/MTS-datasets/WISDM/raw/phone/accel/'
root = '/home/liujiali/dataset/WISDM/raw/phone/accel/'
label_mapping = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5, 'G': 6, 'H': 7, 'I': 8, 'J': 9, 'K': 10, 'L': 11,
                 'M': 12, 'O': 13, 'P': 14, 'Q': 15, 'R': 16, 'S': 17}

window_len_wisdm, stride = 200, 200

    
# load a single file as a numpy array
def load_file(filepath):
    dataframe = read_csv(filepath, header=None)
    return dataframe.values


def apply_sliding_window(record, cls, window_len, stride):
    sliding_windows, _ = SlidingWindow(window_len=window_len, stride=stride, seq_first=True,
                                       pad_remainder=True, padding_value=0, add_padding_feature=False
                                       )(record)
    sliding_windows = np.transpose(sliding_windows, (0, 2, 1))
    windows_labels = np.ones(sliding_windows.shape[0], dtype=float) * cls

    return sliding_windows, windows_labels


def load_dataset():
    data = []
    labels = []

    for sub in range(1600, 1651):
        filename = 'data_{}_accel_phone.txt'.format(sub)
        file = load_file(root+filename)
        file[:, -1] = np.array(list(map(lambda x: float(x[:-1]), file[:, -1])))  # Remove ; and turn str into float
        accel_data = file[:, -3:].astype(np.float64).transpose(0, 1)
        activity = file[:, 1]
        activity = np.array(list(map(lambda x: label_mapping[x], activity)))

        for i in range(0, 18):
            idx = np.where(activity == i)[0]
            data_i = accel_data[idx]
            sliding_windows, windows_labels = apply_sliding_window(data_i, i, window_len_wisdm, stride)
            data.append(sliding_windows)
            labels.append(windows_labels)

    data = np.concatenate(data)  # (19 * n_sub * 60, 125, 45)
    labels = np.concatenate(labels)  # (19 * n_sub * 60, )
    return data, labels


if __name__ == "__main__":
    # Save signals to file
    # path = './saved/WISDM/'
    

    # Balanced train test split: all subjects
    trainX, trainy = load_dataset()

    #################################################FFT分解重构################################################
    # # 应用FFT分解 (k=5: 4个主要频点 + 1个剩余信号)
    # k_components = 3
    # print("应用FFT分解，每个通道分解为{}个分量...".format(k_components))
    # # decomposed_data = apply_fft_decomposition_to_dataset(trainX, k=k_components)
    # # 或者使用自定义参数
    # decomposed_data = apply_fft_decomposition_to_dataset(
    #     trainX, 
    #     k=k_components,
    #     exclude_dc=True,           # 排除直流分量
    #     normalize_magnitude=False, # 不归一化幅度谱
    #     include_negative_freq=True,# 包含负频率
    #     min_magnitude_threshold=0  # 无最小幅度阈值
    # )
    # print("原始数据形状:", trainX.shape)  # (n_samples, 3, 200)
    # print("分解后数据形状:", decomposed_data.shape)  # (n_samples, 3, 200)

    # # 重构信号
    # print("\n重构信号...")
    # reconstructed_data = reconstruct_fft_signals(decomposed_data, k=k_components)
    # print("重构后数据形状:", reconstructed_data.shape)  # (n_samples, 3, 200)
    
    # # 转置回原始数据格式 (samples, time_points, channels)
    # reconstructed_data = np.transpose(reconstructed_data, (0, 2, 1))
    # print(f"转置后数据形状: {reconstructed_data.shape}")
    
    # # 使用重构后的数据进行划分
    # trainX_recon, testX_recon, trainy, testy = train_test_split(
    #     reconstructed_data, trainy, test_size=0.25, random_state=0, stratify=trainy
    # )
    # if not os.path.exists(path):
    #     os.makedirs(path)

    # # 保存重构后的数据
    # with open(path + 'x_train.pkl', 'wb') as f:
    #     pickle.dump(trainX_recon, f)
    # with open(path + 'x_test.pkl', 'wb') as f:
    #     pickle.dump(testX_recon, f)
    # with open(path + 'state_train.pkl', 'wb') as f:
    #     pickle.dump(trainy, f)
    # with open(path + 'state_test.pkl', 'wb') as f:
    #     pickle.dump(testy, f)
    
    # print("FFT分解和重构完成并保存!")
    # print("数据保持原始格式: {} 个通道".format(trainX_recon.shape[1]))
    # verify_reconstruction_quality(trainX, reconstructed_data)
    ###################################################频域输入#################################################
    # trainX_freq = to_freq_domain(trainX, k_ratio=1)
    # trainX, testX, trainy, testy = train_test_split(trainX_freq, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # path = './savedrfft_K/WISDM_k1/'
    ################################################频域、时域 time拼接输入###########################################
    # trainX_concat = concat_time_freq(trainX, k_ratio=1,norm = False)
    # trainX, testX, trainy, testy = train_test_split(trainX_concat, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # path = './savedrfft_K_combined_time/WISDM_k1_nonorm/'
    ################################################频域、时域 time拼接输入band-wise normalization###########################################
    # trainX_concat = concat_time_freq_bandnorm(trainX, k_ratio=0.4,norm = True)
    # trainX, testX, trainy, testy = train_test_split(trainX_concat, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # path = './savedrfft_K_combined_time/WISDM_k0.4_band/'
    ################################################频域、时域\一阶差分频域 time拼接输入###########################################
    trainX_orgin, testX_origin, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    trainX = concat_time_freq_difffreq(trainX_orgin, k_ratio=1,norm = True)
    testX = concat_time_freq_difffreq(testX_origin, k_ratio=1,norm = True)
    path = './savedrfft_K_v2_combined_time/WISDM_k1/'
    ################################################频域、时域channel拼接输入###########################################
    # trainX_concat = concat_time_freq_channel(trainX, k_ratio=1)
    # trainX, testX, trainy, testy = train_test_split(trainX_concat, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # path = './savedrfft_K_combined_freq/WISDM_k1/'
    ################################################频域、时域stftchannel拼接输入###########################################
    # trainX_concat = concat_time_freq_channel_stft(trainX, k_ratio=1)
    # trainX, testX, trainy, testy = train_test_split(trainX_concat, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # path = './savedstft_K/WISDM_k1/'
    ################################################origin时域输入##############################################
    # trainX, testX, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # path = './saved/WISDM/'

    ###########################################################################################################
    if not os.path.exists(path):
        os.makedirs(path)

    with open(path + 'x_train.pkl', 'wb') as f:
        pickle.dump(trainX, f)
    with open(path + 'x_test.pkl', 'wb') as f:
        pickle.dump(testX, f)
    with open(path + 'state_train.pkl', 'wb') as f:
        pickle.dump(trainy, f)
    with open(path + 'state_test.pkl', 'wb') as f:
        pickle.dump(testy, f)