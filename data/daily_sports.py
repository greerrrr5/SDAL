import numpy as np
from numpy import dstack
from pandas import read_csv
import pickle
import os
from sklearn.model_selection import train_test_split
from fft_func import *
"""
https://archive.ics.uci.edu/ml/datasets/daily+and+sports+activities
"""


# load a single file as a numpy array
def load_file(filepath):
    dataframe = read_csv(filepath, header=None)
    return dataframe.values


def load_sub(path):
    X_sub = []
    for seg in range(1, 61):
        if seg < 10:
            seg_path = path + f's0{seg}.txt'
        else:
            seg_path = path + f's{seg}.txt'

        x = load_file(seg_path)  # (125, 45)
        X_sub.append(x)

    X_sub = np.stack(X_sub)  # (60, 125, 45)
    return X_sub


def load_act(path, subjects):
    X_act = []
    Sub = []
    for sub in subjects:
        sub_path = path + f'p{sub}/'
        X_sub = load_sub(sub_path)
        X_act.append(X_sub)  # (n_sub * 60, 125, 45)
        Sub.append(np.ones(X_sub.shape[0]) * sub)
    X_act = np.concatenate(X_act)
    Sub = np.concatenate(Sub)
    return X_act, Sub


def load_dataset(subjects):
    prefix = '/home/liujiali/dataset/DailySports/data/'
    # prefix = '/home/qzz/Datasets/MTS-datasets/DailySports/'
    data = []
    states = []
    sub_labels = []

    for act in range(1, 20):  # 19 activities

        if act == 16:  # Discard a similar activity, so that we can have 18 classes
            continue

        if act < 10:
            act_path = prefix + f'a0{act}/'
        else:
            act_path = prefix + f'a{act}/'

        x, sub = load_act(act_path, subjects)
        y = np.zeros(x.shape[0])

        if act < 16:
            y.fill(act)
        else:
            y.fill(act - 1)  # Revise the labels for cls 17 to 19

        data.append(x)
        states.append(y)
        sub_labels.append(sub)

    data = np.concatenate(data)  # (19 * n_sub * 60, 125, 45)
    states = np.concatenate(states)  # (19 * n_sub * 60, )
    sub_labels = np.concatenate(sub_labels)  # (19 * n_sub * 60, )
    return data, states, sub_labels

def process_dailysports_with_fft(k_components=3):
    """
    处理DailySports数据集并应用FFT预处理
    """
    print("Loading DailySports dataset...")
    trainX, trainy, train_sub_label = load_dataset([1, 2, 3, 4, 5, 6, 7, 8])
    
    print(f"原始数据形状:")
    print(f"训练集: {trainX.shape}")  # (samples, 125, 45)
    
    # 应用FFT预处理
    print(f"\n应用FFT预处理 (k={k_components})...")
    
    # 转置为 (samples, channels, time_points) 用于FFT处理
    trainX_t = np.transpose(trainX, (0, 2, 1))  # (samples, 45, 125)
    
    # FFT分解
    decomposed_train = apply_fft_decomposition_to_dataset(
        trainX_t, 
        k=k_components,
        exclude_dc=True,
        normalize_magnitude=False,
        include_negative_freq=True,
        min_magnitude_threshold=0
    )
    
    print(f"FFT分解后形状:")
    print(f"训练集: {decomposed_train.shape}")  # (samples, 135, 125)
    
    # 重构信号
    reconstructed_train = reconstruct_fft_signals(decomposed_train, k=k_components)
    
    # 转置回原始格式 (samples, time_points, channels)
    reconstructed_train_final = np.transpose(reconstructed_train, (0, 2, 1))  # (samples, 125, 45)
    
    print(f"重构后形状:")
    print(f"训练集: {reconstructed_train_final.shape}")
    
    # 验证重构质量
    print("\n验证重构质量...")
    print("训练集:")
    verify_reconstruction_quality(trainX, reconstructed_train_final)
    
    # 数据集划分
    trainX_final, testX_final, trainy, testy, train_sub_label, test_sub_label = train_test_split(
        reconstructed_train_final, trainy, train_sub_label, test_size=0.25, random_state=0, stratify=trainy
    )
    
    print(f"\n最终数据形状:")
    print(f"训练集: {trainX_final.shape}")
    print(f"测试集: {testX_final.shape}")
    
    ## Save signals to file
    save_path = './savedfft/DailySports/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    with open(save_path + 'x_train.pkl', 'wb') as f:
        pickle.dump(trainX_final, f)
    with open(save_path + 'x_test.pkl', 'wb') as f:
        pickle.dump(testX_final, f)
    with open(save_path + 'state_train.pkl', 'wb') as f:
        pickle.dump(trainy-1, f)
    with open(save_path + 'state_test.pkl', 'wb') as f:
        pickle.dump(testy-1, f)
    with open(save_path + 'subject_label_train.pkl', 'wb') as f:
        pickle.dump(train_sub_label-1, f)
    with open(save_path + 'subject_label_test.pkl', 'wb') as f:
        pickle.dump(test_sub_label-1, f)
    
    print(f"\nFFT预处理完成! 数据保存到: {save_path}")
    
    return trainX_final, testX_final, trainy, testy, train_sub_label, test_sub_label

def process_dailysports_with_different_k():
    """
    测试不同的k值，找到最佳参数
    """
    print("=== DailySports数据集k值测试 ===")
    
    trainX, trainy, train_sub_label = load_dataset([1, 2, 3, 4, 5, 6, 7, 8])
    trainX_t = np.transpose(trainX, (0, 2, 1))
    
    k_values = [3, 5, 7, 10, 15]
    
    for k in k_values:
        print(f"\n=== 测试 k={k} ===")
        
        try:
            # FFT分解
            decomposed_train = apply_fft_decomposition_to_dataset(
                trainX_t, 
                k=k,
                exclude_dc=True,
                normalize_magnitude=False,
                include_negative_freq=True,
                min_magnitude_threshold=0
            )
            
            # 重构信号
            reconstructed_train = reconstruct_fft_signals(decomposed_train, k=k)
            reconstructed_train_final = np.transpose(reconstructed_train, (0, 2, 1))
            
            # 验证重构质量
            print("重构质量:")
            verify_reconstruction_quality(trainX, reconstructed_train_final)
            
        except Exception as e:
            print(f"❌ k={k} 处理失败: {e}")
            
if __name__ == "__main__":
    #################################################FFT分解重构################################################
    # process_dailysports_with_different_k()
    # process_dailysports_with_fft(k_components=3)

    ###################################################频域输入#################################################
    # # train test split
    # # trainX, trainy = load_dataset([1, 2, 3, 4, 5, 6])
    # # testX, testy = load_dataset([7, 8])
    # # Balanced train test split: all subjects
    
    # trainX, trainy, train_sub_label = load_dataset([1, 2, 3, 4, 5, 6, 7, 8])
    # trainX_freq = to_freq_domain(trainX, k_ratio=1)
    # # trainX, testX, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # trainX, testX, trainy, testy, train_sub_label, test_sub_label = train_test_split(trainX_freq, trainy, train_sub_label,
    #                                                                                  test_size=0.25, random_state=0,
    #                                                                                  stratify=trainy)
    # # Save signals to file
    # path = './savedrfft_K/DailySports_k1/'
    ################################################频域、时域time拼接输入###########################################
    # train test split
    # trainX, trainy = load_dataset([1, 2, 3, 4, 5, 6])
    # testX, testy = load_dataset([7, 8])
    # Balanced train test split: all subjects
    trainX, trainy, train_sub_label = load_dataset([1, 2, 3, 4, 5, 6, 7, 8])
    trainX_concat = concat_time_freq(trainX, k_ratio=1,norm = True)
    # trainX, testX, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    trainX, testX, trainy, testy, train_sub_label, test_sub_label = train_test_split(trainX_concat, trainy, train_sub_label,
                                                                                     test_size=0.25, random_state=0,
                                                                                     stratify=trainy)
    # Save signals to file
    path = './savedrfft_K_combined_time/DailySports_k1/'
        ################################################频域、时域channel拼接输入###########################################
    # # train test split
    # # trainX, trainy = load_dataset([1, 2, 3, 4, 5, 6])
    # # testX, testy = load_dataset([7, 8])
    # # Balanced train test split: all subjects
    # trainX, trainy, train_sub_label = load_dataset([1, 2, 3, 4, 5, 6, 7, 8])
    # trainX_concat = concat_time_freq_channel(trainX, k_ratio=1)
    # # trainX, testX, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # trainX, testX, trainy, testy, train_sub_label, test_sub_label = train_test_split(trainX_concat, trainy, train_sub_label,
    #                                                                                  test_size=0.25, random_state=0,
    #                                                                                  stratify=trainy)
    # # Save signals to file
    # path = './savedrfft_K_combined_freq/DailySports_k1/'
    ################################################频域、时域STFTchannel拼接输入###########################################
    # # train test split
    # # trainX, trainy = load_dataset([1, 2, 3, 4, 5, 6])
    # # testX, testy = load_dataset([7, 8])
    # # Balanced train test split: all subjects
    # trainX, trainy, train_sub_label = load_dataset([1, 2, 3, 4, 5, 6, 7, 8])
    # trainX_concat = concat_time_freq_channel_stft(trainX, k_ratio=1)
    # # trainX, testX, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # trainX, testX, trainy, testy, train_sub_label, test_sub_label = train_test_split(trainX_concat, trainy, train_sub_label,
    #                                                                                  test_size=0.25, random_state=0,
    #                                                                                  stratify=trainy)
    # # Save signals to file
    # path = './savedstft_K/DailySports_k1/'
    ################################################origin时域输入##############################################
    # # train test split
    ## trainX, trainy = load_dataset([1, 2, 3, 4, 5, 6])
    ## testX, testy = load_dataset([7, 8])
    # Balanced train test split: all subjects
    # trainX, trainy, train_sub_label = load_dataset([1, 2, 3, 4, 5, 6, 7, 8])
    # # trainX, testX, trainy, testy = train_test_split(trainX, trainy, test_size=0.25, random_state=0, stratify=trainy)
    # trainX, testX, trainy, testy, train_sub_label, test_sub_label = train_test_split(trainX, trainy, train_sub_label,
    #                                                                                  test_size=0.25, random_state=0,
    #                                                                                  stratify=trainy)

    # # Save signals to file
    # path = './saved/DailySports/'
    
    ###########################################################################################################
    if not os.path.exists(path):
        os.makedirs(path)

    with open(path + 'x_train.pkl', 'wb') as f:
        pickle.dump(trainX, f)
    with open(path + 'x_test.pkl', 'wb') as f:
        pickle.dump(testX, f)
    with open(path + 'state_train.pkl', 'wb') as f:
        pickle.dump(trainy-1, f)
    with open(path + 'state_test.pkl', 'wb') as f:
        pickle.dump(testy-1, f)
    with open(path + 'subject_label_train.pkl', 'wb') as f:
        pickle.dump(train_sub_label-1, f)
    with open(path + 'subject_label_test.pkl', 'wb') as f:
        pickle.dump(test_sub_label-1, f)
