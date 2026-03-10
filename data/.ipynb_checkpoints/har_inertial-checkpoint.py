# -*- coding: UTF-8 -*-
import numpy as np
from numpy import dstack
from pandas import read_csv
import pickle
import os
from sklearn.model_selection import train_test_split
from fft_func import *

def map_elements_to_sorted_indices(arr):
    # Extract unique elements and sort them
    unique_elements = np.unique(arr)
    sorted_elements = np.sort(unique_elements)

    # Create a dictionary mapping each element to its index in the sorted array
    element_to_index = {element: index for index, element in enumerate(sorted_elements, start=1)}

    # Map each element in the original array to its corresponding index
    mapped_arr = np.array([[element_to_index[element[0]]] for element in arr])

    return mapped_arr

# load a single file as a numpy array
def load_file(filepath):
    # dataframe = read_csv(filepath, header=None, delim_whitespace=True)
    dataframe = read_csv(filepath, header=None, sep='\s+')
    return dataframe.values


# load a list of files, such as x, y, z data for a given variable
def load_group(filenames, prefix=''):
    loaded = list()
    for name in filenames:
        data = load_file(prefix + name)
        loaded.append(data)
    # stack group so that features are the 3rd dimension
    loaded = dstack(loaded)
    return loaded


# load a dataset group, such as train or test
def load_dataset(group, prefix=''):
    filepath = prefix + group + '/Inertial Signals/'
    # load all 9 files as a single array
    filenames = list()
    # total acceleration
    filenames += ['total_acc_x_' + group + '.txt', 'total_acc_y_' + group + '.txt', 'total_acc_z_' + group + '.txt']
    # body acceleration
    filenames += ['body_acc_x_' + group + '.txt', 'body_acc_y_' + group + '.txt', 'body_acc_z_' + group + '.txt']
    # body gyroscope
    filenames += ['body_gyro_x_' + group + '.txt', 'body_gyro_y_' + group + '.txt', 'body_gyro_z_' + group + '.txt']
    # load input data
    X = load_group(filenames, filepath)
    # load class outputs
    y = load_file(prefix + group + '/y_' + group + '.txt')
    # load subjects
    sub = load_file(prefix + group + f'/subject_{group}' + '.txt')
    sub = map_elements_to_sorted_indices(sub)
    return X, y, sub

# # load all train
# trainX, trainy = load_dataset('train', 'raw_datasets/HAR_data/')
# print(trainX.shape, trainy.shape)
# # load all test
# testX, testy = load_dataset('test', 'raw_datasets/HAR_data/')
# print(testX.shape, testy.shape)


if __name__ == "__main__":
    # prefix = '/home/qzz/Datasets/MTS-datasets/HAR_data/'
    prefix = '/home/liujiali/dataset/HAR_data/'
    #################################################FFT分解重构################################################
    # 加载数据
    # trainX_origin, trainy_origin, train_sub_label = load_dataset('train', prefix)
    # testX_origin, testy_origin, test_sub_label = load_dataset('test', prefix)
    # # 添加FFT预处理
    # k_components = 3
    # print("应用FFT预处理...")
    
    # # 处理训练集
    # trainX_transposed = np.transpose(trainX_origin, (0, 2, 1))
    # decomposed_train = apply_fft_decomposition_to_dataset(trainX_transposed, k=k_components)
    # trainX_fft = reconstruct_fft_signals(decomposed_train, k=k_components)
    # trainX = np.transpose(trainX_fft, (0, 2, 1))
    
    # # 处理测试集  
    # testX_transposed = np.transpose(testX_origin, (0, 2, 1))
    # decomposed_test = apply_fft_decomposition_to_dataset(testX_transposed, k=k_components)
    # testX_fft = reconstruct_fft_signals(decomposed_test, k=k_components)
    # testX = np.transpose(testX_fft, (0, 2, 1))
    
    # print(f"FFT处理后形状 - 训练集: {trainX.shape}, 测试集: {testX.shape}")
    # trainX, valX, trainy, valy, train_sub_label, val_sub_label = train_test_split(trainX, trainy_origin, train_sub_label,                                                                            test_size=0.1, random_state=0)
    # path = './savedfft/HAR_inertial'
    # if not os.path.exists(path):
    #     os.makedirs(path)

    # with open(path + '/x_train.pkl', 'wb') as f:
    #     pickle.dump(trainX, f)
    # with open(path + '/x_test.pkl', 'wb') as f:
    #     pickle.dump(testX, f)
    # with open(path + '/x_val.pkl', 'wb') as f:
    #     pickle.dump(valX, f)
    # with open(path + '/state_train.pkl', 'wb') as f:
    #     pickle.dump(trainy-1, f)
    # with open(path + '/state_test.pkl', 'wb') as f:
    #     pickle.dump(testy_origin-1, f)
    # with open(path + '/state_val.pkl', 'wb') as f:
    #     pickle.dump(valy-1, f)
    # with open(path + '/subject_label_train.pkl', 'wb') as f:
    #     pickle.dump(train_sub_label-1, f)
    # with open(path + '/subject_label_val.pkl', 'wb') as f:
    #     pickle.dump(val_sub_label-1, f)
    # with open(path + '/subject_label_test.pkl', 'wb') as f:
    #     pickle.dump(test_sub_label-1, f)
    # verify_reconstruction_quality(trainX_origin, trainX)
    # verify_reconstruction_quality(testX_origin, testX)
    ################################################频域输入###########################################
    # load all train
    # trainX, trainy, train_sub_label = load_dataset('train', prefix)
    # trainX_freq = to_freq_domain(trainX, k_ratio=1)
    # trainX, valX, trainy, valy, train_sub_label, val_sub_label = train_test_split(trainX_freq, trainy, train_sub_label,
    #                                                                               test_size=0.1, random_state=0)
    # # Save signals to file
    # path = './savedrfft_K/HAR_inertial_k1'
    # print(trainX.shape, trainy.shape, train_sub_label.shape)
    # print(valX.shape, valy.shape, val_sub_label.shape)
    # # load all test
    # testX, testy, test_sub_label = load_dataset('test', prefix)
    # testX = to_freq_domain(testX, k_ratio=1)
    # print(testX.shape, testy.shape)
    ################################################频域、时域time拼接输入###########################################
    # load all train
    trainX, trainy, train_sub_label = load_dataset('train', prefix)
    trainX_concat = concat_time_freq(trainX, k_ratio=1,norm = True)
    trainX, valX, trainy, valy, train_sub_label, val_sub_label = train_test_split(trainX_concat, trainy, train_sub_label,
                                                                                  test_size=0.1, random_state=0)
    # Save signals to file
    path = './savedrfft_K_combined_time/HAR_inertial_k1'
    print(trainX.shape, trainy.shape, train_sub_label.shape)
    print(valX.shape, valy.shape, val_sub_label.shape)
    # load all test
    testX, testy, test_sub_label = load_dataset('test', prefix)
    testX = concat_time_freq(testX, k_ratio=1,norm = True)
    print(testX.shape, testy.shape)
    ################################################频域(幅度谱,相位谱)、时域time拼接输入+###########################################
    # # load all train
    # trainX, trainy, train_sub_label = load_dataset('train', prefix)
    # trainX_concat = concat_time_freq(trainX, k_ratio=1, include_phase=True, phase_weight=0.1)
    # trainX, valX, trainy, valy, train_sub_label, val_sub_label = train_test_split(trainX_concat, trainy, train_sub_label,
    #                                                                               test_size=0.1, random_state=0)
    # # Save signals to file
    # path = './savedfreq_combined_time/HAR_inertial_k1_nonorm'
    # print(trainX.shape, trainy.shape, train_sub_label.shape)
    # print(valX.shape, valy.shape, val_sub_label.shape)
    # # load all test
    # testX, testy, test_sub_label = load_dataset('test', prefix)
    # testX = concat_time_freq(testX, k_ratio=1,norm = False)
    # print(testX.shape, testy.shape)
    ################################################频域、时域channel拼接输入###########################################
    # # load all train
    # trainX, trainy, train_sub_label = load_dataset('train', prefix)
    # trainX_concat = concat_time_freq_channel(trainX, k_ratio=1)
    # trainX, valX, trainy, valy, train_sub_label, val_sub_label = train_test_split(trainX_concat, trainy, train_sub_label,
    #                                                                               test_size=0.1, random_state=0)
    
    # # --- Test ---
    # testX, testy, test_sub_label = load_dataset('test', prefix)
    # testX = concat_time_freq_channel(testX, k_ratio=1)
    # # Save signals to file
    # path = './savedrfft_K_combined_freq/HAR_inertial_k1'
    ################################################频域、时域stftchannel拼接输入###########################################
    # # load all train
    # trainX, trainy, train_sub_label = load_dataset('train', prefix)
    # trainX_concat = concat_time_freq_channel_stft(trainX, k_ratio=1)
    # trainX, valX, trainy, valy, train_sub_label, val_sub_label = train_test_split(trainX_concat, trainy, train_sub_label,
    #                                                                               test_size=0.1, random_state=0)
    
    # # --- Test ---
    # testX, testy, test_sub_label = load_dataset('test', prefix)
    # testX = concat_time_freq_channel_stft(testX, k_ratio=1)
    # # Save signals to file
    # path = './savedstft_K/HAR_inertial_k1'
    ################################################origin时域输入##############################################
    # load all train
    # trainX, trainy, train_sub_label = load_dataset('train', prefix)
    # trainX, valX, trainy, valy, train_sub_label, val_sub_label = train_test_split(trainX, trainy, train_sub_label,
    #                                                                               test_size=0.1, random_state=0)
    # # Save signals to file
    # path = './saved/HAR_inertial'
    # print(trainX.shape, trainy.shape, train_sub_label.shape)
    # print(valX.shape, valy.shape, val_sub_label.shape)
    # # load all test
    # testX, testy, test_sub_label = load_dataset('test', prefix)
    # print(testX.shape, testy.shape)
    ###########################################################################################################
    

    if not os.path.exists(path):
        os.makedirs(path)

    with open(path + '/x_train.pkl', 'wb') as f:
        pickle.dump(trainX, f)
    with open(path + '/x_test.pkl', 'wb') as f:
        pickle.dump(testX, f)
    with open(path + '/x_val.pkl', 'wb') as f:
        pickle.dump(valX, f)
    with open(path + '/state_train.pkl', 'wb') as f:
        pickle.dump(trainy-1, f)
    with open(path + '/state_test.pkl', 'wb') as f:
        pickle.dump(testy-1, f)
    with open(path + '/state_val.pkl', 'wb') as f:
        pickle.dump(valy-1, f)
    with open(path + '/subject_label_train.pkl', 'wb') as f:
        pickle.dump(train_sub_label-1, f)
    with open(path + '/subject_label_val.pkl', 'wb') as f:
        pickle.dump(val_sub_label-1, f)
    with open(path + '/subject_label_test.pkl', 'wb') as f:
        pickle.dump(test_sub_label-1, f)