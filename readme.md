# SDAL

This repository contains the official implementation of the **SDAL** method. The framework and environmental configurations are built upon the [TSCIL](https://github.com/zqiao11/TSCIL) project.

The overall architecture of SDAL is illustrated below:

![SDAL Framework](plot/SDAL.png)

## 🛠 Environment Setup

The environment requirements are consistent with the [TSCIL](https://github.com/zqiao11/TSCIL) framework. Please ensure you have the necessary dependencies installed.


## 📂 Data Configuration

The project utilizes two main data sources depending on the algorithm being executed. You must manually toggle the data path in `utils/setup_elements.py` before running the experiments. And `/data` can be downloaded in [Google Drive](https://drive.google.com/drive/folders/1kylh_VRsJI7qKYf0NVRzsm4U9o1dbWrB?usp=sharing).
### 1. Data Path for SDAL

For our proposed **SDAL** method, please use the combined time-frequency data:

* **Path:** `/data/savedrfft_K_combined_time/`
* **Processing Note:** The data for SDAL can be processed using the functions defined in `fft_func.py`. The specific implementation and transformation logic are integrated within the individual data processing scripts in `data/` for each dataset.
### 2. Data Path for Baselines

For reproducing other algorithms (including AnaCP and DSAL), please use the standard saved data:

* **Path:** `/data/saved/`


## 🚀 Running Experiments

### 1. Proposed Method: SDAL

To run the experiments for the SDAL method:

1. Open `utils/setup_elements.py`.
2. Ensure the `data_path` dictionary points to the `/data/savedrfft_K_combined_time/` directories (uncomment the corresponding lines).
3. Execute the following commands:

```bash
chmod +x shell/SDAL_all_exp.sh
nohup shell/SDAL_all_exp.sh &

```

### 2. Reproducing Baselines (AnaCP, DSAL, etc.)

To reproduce the results of other algorithms:

1. Open `utils/setup_elements.py`.
2. Ensure the `data_path` dictionary points to the `/data/saved/` directories.
3. Execute the following commands:

```bash
chmod +x shell/reproduce_all_exp.sh
nohup shell/reproduce_all_exp.sh &

```
## 📊 Supported Datasets

The framework supports the following time-series:

* **UCI-HAR**
* **UWave**
* **DailySports**
* **GRABMyo**
* **WISDM**
* **InsectWingbeat**

## Acknowledgments

This code is based on the open-source [TSCIL](https://github.com/zqiao11/TSCIL) repository. We thank the authors for their contribution to the community.
