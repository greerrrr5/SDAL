import os
import numpy as np
import pandas as pd
import pickle
import sys
from sklearn.model_selection import train_test_split
from scipy.io.arff import loadarff
from sklearn.preprocessing import StandardScaler
from fft_func import *

# https://github.com/zhihanyue/ts2vec/datautils
def load_UEA(dataset):
    train_path = os.path.join(UEA_SOURCE, dataset, dataset + "_TRAIN.arff")
    test_path = os.path.join(UEA_SOURCE, dataset, dataset + "_TEST.arff")
    train_data = loadarff(train_path)[0]
    test_data = loadarff(test_path)[0]
    
    def extract_data(data):
        res_data = []
        res_labels = []
        for t_data, t_label in data:
            t_data = np.array([ d.tolist() for d in t_data ])
            t_label = t_label.decode("utf-8")
            res_data.append(t_data)
            res_labels.append(t_label)
        return np.array(res_data).swapaxes(1, 2), np.array(res_labels)
    
    train_X, train_y = extract_data(train_data)
    test_X, test_y = extract_data(test_data)
    
    # 用 0 填充缺失值 ==========
    if np.isnan(train_X).any():
        train_X = np.nan_to_num(train_X, nan=0.0)
    if np.isnan(test_X).any():
        test_X = np.nan_to_num(test_X, nan=0.0)
    # ========================================

    # 标准化（仅中心化，避免除零）
    scaler = StandardScaler(with_std=False)
    scaler.fit(train_X.reshape(-1, train_X.shape[-1]))
    train_X = scaler.transform(train_X.reshape(-1, train_X.shape[-1])).reshape(train_X.shape)
    test_X = scaler.transform(test_X.reshape(-1, test_X.shape[-1])).reshape(test_X.shape)
    
    labels = np.unique(train_y)
    transform = { k : i for i, k in enumerate(labels)}
    train_y = np.vectorize(transform.get)(train_y)
    test_y = np.vectorize(transform.get)(test_y)
    return train_X, train_y, test_X, test_y

if __name__ == "__main__":
    
    dataset_name = "InsectWingbeat" 
    UEA_SOURCE = '/data/liujiali/dataset/Multivariate_arff/' 

    data_train, label_train, data_test, label_test = load_UEA(dataset_name)
    
    
    data_train = data_train.transpose(0, 2, 1)  # (25000, 200, 22)
    data_test = data_test.transpose(0, 2, 1)    # (25000, 200, 22)
    
    ################################################频域、时域 time拼接输入###########################################
    data_train = concat_time_freq(data_train, k_ratio=1, norm=True)
    data_test = concat_time_freq(data_test, k_ratio=1, norm=True)
    path = './savedrfft_K_combined_time/InsectWingbeat_k1/'
    print(f"时频拼接后训练集形状: {data_train.shape}") # (样本, 通道, 时频总长度)
    data_train, data_val, label_train, label_val = train_test_split(data_train, label_train, test_size=0.1, random_state=0)
    ################################################time输入###########################################
    # data_train, data_val, label_train, label_val = train_test_split(data_train, label_train, test_size=0.1, random_state=0)
    # print(f"原始训练集形状: {data_train.shape}")  # (样本, 通道, 时间点)
    # path = './saved/InsectWingbeat/'
    # ============ 🧪 数据完整性检查 ============
    # print("\n" + "="*60)
    # print("🔍 [数据完整性检查]")
    # print("="*60)
    # print(f"训练集 X 中 NaN 数量: {np.isnan(data_train).sum()}")
    # print(f"训练集 X 中 Inf 数量: {np.isinf(data_train).sum()}")
    # print(f"验证集 X 中 NaN 数量: {np.isnan(data_val).sum()}")
    # print(f"测试集 X 中 NaN 数量: {np.isnan(data_test).sum()}")
    # print(f"训练集 y 中是否有 NaN: {np.isnan(label_train).any()}")
    # print(f"训练集 y 取值范围: [{label_train.min()}, {label_train.max()}]")
    # print(f"训练集 X 均值: {data_train.mean():.6f}, 标准差: {data_train.std():.6f}")
    # print("="*60 + "\n")
    # ==========================================
    if not os.path.exists(path):
        os.makedirs(path)

    files = {
        'x_train.pkl': data_train,
        'x_test.pkl': data_test,
        'x_val.pkl': data_val,
        'state_train.pkl': label_train,
        'state_test.pkl': label_test,
        'state_val.pkl': label_val
    }

    for filename, obj in files.items():
        with open(os.path.join(path, filename), 'wb') as f:
            pickle.dump(obj.astype('float64') if 'x_' in filename else obj.astype('int64'), f)
