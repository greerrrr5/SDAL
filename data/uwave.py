from scipy.io import arff
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from fft_func import *
# path = '/home/qzz/Datasets/MTS-datasets/UEA/'
path = '/data/liujiali/dataset/UEA/UWave/'

"""
http://www.timeseriesclassification.com/description.php?Dataset=UWaveGestureLibraryAll
"""


def load_uwave(choice,choice2):
    """
    3 variables, fixed sequence length 315, 8 classes
    Training size 896, Test size 3582
    """
    uwx_path = path + 'UWaveGestureLibraryX/'
    uwy_path = path + 'UWaveGestureLibraryY/'
    uwz_path = path + 'UWaveGestureLibraryZ/'

    x_train = arff.loadarff(uwx_path + 'UWaveGestureLibraryX_TRAIN.arff')
    x_test  = arff.loadarff(uwx_path + 'UWaveGestureLibraryX_TEST.arff')
    y_train = arff.loadarff(uwy_path + 'UWaveGestureLibraryY_TRAIN.arff')
    y_test  = arff.loadarff(uwy_path + 'UWaveGestureLibraryY_TEST.arff')
    z_train = arff.loadarff(uwz_path + 'UWaveGestureLibraryZ_TRAIN.arff')
    z_test  = arff.loadarff(uwz_path + 'UWaveGestureLibraryZ_TEST.arff')

    dfx_train, dfy_train, dfz_train = pd.DataFrame(x_train[0]), pd.DataFrame(y_train[0]), pd.DataFrame(z_train[0])
    dfx_test, dfy_test, dfz_test = pd.DataFrame(x_test[0]), pd.DataFrame(y_test[0]), pd.DataFrame(z_test[0])

    x_train, y_train, z_train = dfx_train.to_numpy(), dfy_train.to_numpy(), dfz_train.to_numpy()
    x_test, y_test, z_test = dfx_test.to_numpy(), dfy_test.to_numpy(), dfz_test.to_numpy()

    label_train, label_test = x_train[:, -1].astype(int), x_test[:, -1].astype(int)

    data_train = np.stack([x_train[:, :-1], y_train[:, :-1], z_train[:, :-1]], axis=2)
    data_test  = np.stack([x_test[:, :-1], y_test[:, :-1], z_test[:, :-1]], axis=2)
    if choice == 'rfft_K':
        trainX_freq = to_freq_domain(data_train, k_ratio=1)
        data_train, data_val, label_train, label_val = train_test_split(trainX_freq, label_train, test_size=0.1, random_state=0)
        ## Save signals to file
        data_test = to_freq_domain(data_test, k_ratio=1)
        np_path = './savedrfft_K/UWave_k1'
    elif choice in ['rfft_K_combined', 'stft_K']:
        # === 取出训练集、测试集 ===
        x_train, y_train, z_train = dfx_train.to_numpy(), dfy_train.to_numpy(), dfz_train.to_numpy()
        x_test, y_test, z_test = dfx_test.to_numpy(), dfy_test.to_numpy(), dfz_test.to_numpy()
        
        label_train, label_test = x_train[:, -1].astype(int), x_test[:, -1].astype(int)
        
        # === 将每个样本的波形从 object 转为 float 数组 ===
        def extract_series(arr):
            # 每行最后一个元素是标签，前面都是字符串或 float
            return np.stack([np.array(row[:-1], dtype=np.float64) for row in arr], axis=0)
        
        x_train_f = extract_series(x_train)
        y_train_f = extract_series(y_train)
        z_train_f = extract_series(z_train)
        
        x_test_f = extract_series(x_test)
        y_test_f = extract_series(y_test)
        z_test_f = extract_series(z_test)
        
        # === 三通道堆叠 ===
        data_train = np.stack([x_train_f, y_train_f, z_train_f], axis=2)  # (896, 315, 3)
        data_test  = np.stack([x_test_f, y_test_f, z_test_f], axis=2)     # (3582, 315, 3)
        
        print("[DEBUG] after fix:", data_train.shape, data_train.dtype)

        print("[DEBUG] data_train type:", type(data_train), "dtype:", getattr(data_train, "dtype", None))
        print("[DEBUG] data_train shape:", getattr(data_train, "shape", None))
        print("[DEBUG] first element type:", type(data_train[0]))
        if choice == 'rfft_K_combined':
            if choice2 == 'time':
                trainX_concat = concat_time_freq(data_train, k_ratio=1,norm =True)
                data_test = concat_time_freq(data_test, k_ratio=1,norm = True)
                ## Save signals to file
                np_path = './savedrfft_K_combined_time/UWave_k1'
            else:
                trainX_concat = concat_time_freq_channel(data_train, k_ratio=1)
                data_test = concat_time_freq_channel(data_test, k_ratio=1)
                ## Save signals to file
                np_path = './savedrfft_K_combined_freq/UWave_k1'
        else:
            trainX_concat = concat_time_freq_channel_stft(data_train, k_ratio=1)
            data_test = concat_time_freq_channel_stft(data_test, k_ratio=1)
            ## Save signals to file
            np_path = './savedstft_K/UWave_k1'
        data_train, data_val, label_train, label_val = train_test_split(trainX_concat, label_train, test_size=0.1, random_state=0)
    else:
        data_train, data_val, label_train, label_val = train_test_split(data_train, label_train, test_size=0.1, random_state=0)
        ## Save signals to file
        np_path = './saved/UWave'
    print(data_train.shape, label_train.shape)
    print(data_val.shape, label_val.shape)
    print(data_test.shape, label_test.shape)
    
    if not os.path.exists(np_path):
        os.mkdir(np_path)

    with open(np_path + '/x_train.pkl', 'wb') as f:
        pickle.dump(data_train.astype('float64'), f)
    with open(np_path + '/x_test.pkl', 'wb') as f:
        pickle.dump(data_test.astype('float64'), f)
    with open(np_path + '/x_val.pkl', 'wb') as f:
        pickle.dump(data_val.astype('float64'), f)

    with open(np_path + '/state_train.pkl', 'wb') as f:
        pickle.dump(label_train - 1, f)
    with open(np_path + '/state_test.pkl', 'wb') as f:
        pickle.dump(label_test - 1, f)
    with open(np_path + '/state_val.pkl', 'wb') as f:
        pickle.dump(label_val - 1, f)
    return data_train, data_test, label_train, label_test
        
def process_uwave_with_fft(k_components=3):
    
    """
    处理UWave数据集并应用FFT预处理
    """
    print("Loading UWave dataset...")
    data_train, data_test, label_train, label_test = load_uwave()
    
    print(f"原始数据形状:")
    print(f"训练集: {data_train.shape}")  # (samples, 315, 3)
    print(f"测试集: {data_test.shape}")
    
    # 应用FFT预处理
    print(f"\n应用FFT预处理 (k={k_components})...")
    
    # 转置为 (samples, channels, time_points) 用于FFT处理
    data_train_t = np.transpose(data_train, (0, 2, 1))  # (samples, 3, 315)
    data_test_t = np.transpose(data_test, (0, 2, 1))
    
    # FFT分解
    decomposed_train = apply_fft_decomposition_to_dataset(
        data_train_t, 
        k=k_components,
        exclude_dc=True,
        normalize_magnitude=False,
        include_negative_freq=True,
        min_magnitude_threshold=0
    )
    decomposed_test = apply_fft_decomposition_to_dataset(
        data_test_t, 
        k=k_components,
        exclude_dc=True,
        normalize_magnitude=False,
        include_negative_freq=True,
        min_magnitude_threshold=0
    )
    
    print(f"FFT分解后形状:")
    print(f"训练集: {decomposed_train.shape}")  # (samples, 9, 315)
    print(f"测试集: {decomposed_test.shape}")
    
    # 重构信号
    reconstructed_train = reconstruct_fft_signals(decomposed_train, k=k_components)
    reconstructed_test = reconstruct_fft_signals(decomposed_test, k=k_components)
    
    # 转置回原始格式 (samples, time_points, channels)
    reconstructed_train_final = np.transpose(reconstructed_train, (0, 2, 1))  # (samples, 315, 3)
    reconstructed_test_final = np.transpose(reconstructed_test, (0, 2, 1))
    
    print(f"重构后形状:")
    print(f"训练集: {reconstructed_train_final.shape}")
    print(f"测试集: {reconstructed_test_final.shape}")
    
    # 验证重构质量
    print("\n验证重构质量...")
    print("训练集:")
    verify_reconstruction_quality(data_train, reconstructed_train_final)
    print("测试集:")
    verify_reconstruction_quality(data_test, reconstructed_test_final)
    
    # 数据集划分
    data_train_final, data_val_final, label_train, label_val = train_test_split(
        reconstructed_train_final, label_train, test_size=0.1, random_state=0
    )
    
    print(f"\n最终数据形状:")
    print(f"训练集: {data_train_final.shape}")
    print(f"验证集: {data_val_final.shape}")
    print(f"测试集: {reconstructed_test_final.shape}")
    
    ## Save signals to file
    save_path = './savedfft/UWave/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    with open(save_path + 'x_train.pkl', 'wb') as f:
        pickle.dump(data_train_final.astype('float64'), f)
    with open(save_path + 'x_test.pkl', 'wb') as f:
        pickle.dump(reconstructed_test_final.astype('float64'), f)
    with open(save_path + 'x_val.pkl', 'wb') as f:
        pickle.dump(data_val_final.astype('float64'), f)

    with open(save_path + 'state_train.pkl', 'wb') as f:
        pickle.dump(label_train - 1, f)
    with open(save_path + 'state_test.pkl', 'wb') as f:
        pickle.dump(label_test - 1, f)
    with open(save_path + 'state_val.pkl', 'wb') as f:
        pickle.dump(label_val - 1, f)
    
    print(f"\nFFT预处理完成! 数据保存到: {save_path}")
    
    return data_train_final, reconstructed_test_final, data_val_final, label_train, label_test, label_val
    
if __name__ == "__main__":
    #################################################FFT分解重构################################################
    # process_uwave_with_fft(k_components=2)
    ###############################1.origin时域输入#####2.频域输入#####3.频域、时域##############################
    # load_uwave()
    # load_uwave('rfft_K',None)
    load_uwave('rfft_K_combined','time')
    # load_uwave('rfft_K_combined','channel')
    # load_uwave('stft_K', 'channel')
    # load_uwave('origin',None)