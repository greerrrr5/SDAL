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
    prefix = '/data/liujiali/dataset/DailySports/data/'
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

            
if __name__ == "__main__":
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
    # print("\n" + "="*50)
    # print(f"🚀 [dailysports 最终数据集维度报告]")
    # print(f"--> 最终训练集特征 (trainX) 维度: {trainX.shape}  (样本数, 时频总长度, 通道数)")
    # print(f"--> 最终训练集标签 (trainy) 维度: {trainy.shape}")
    # print(f"--> 最终测试集特征 (testX)  维度: {testX.shape}  (样本数, 时频总长度, 通道数)")
    # print(f"--> 最终测试集标签 (testy)  维度: {testy.shape}")
    # print(f"--> 最终val 维度: {train_sub_label.shape}  (样本数, 时频总长度, 通道数)")
    # print(f"--> 最终val 维度: {test_sub_label.shape}")
    # print("="*50 + "\n")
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
