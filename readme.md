<a name="readme-top"></a>
# Spectral-Regulated Dual-Domain Analytic Learning for Time-Series Class-Incremental Learning

[![ACM TKDD](https://img.shields.io/badge/ACM%20TKDD-2026-blue?logo=acm)](https://doi.org/10.1145/3862856)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg?logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=PyTorch&logoColor=white)]()

This is the official PyTorch implementation of our ACM TKDD 2026 paper: **[Spectral-Regulated Dual-Domain Analytic Learning for Time-Series Class-Incremental Learning (SDAL)](https://doi.org/10.1145/3862856)**.

[SDAL](https://doi.org/10.1145/3862856) is a replay-free analytic continual learning framework for time-series classification, consisting of three main modules: Time-Frequency Representational Expansion (TFRE), Covariance Conditioning Specrtral Regularization (CCR), and Recursive Discriminative Analytic Learning (RDAL). 

The overall architecture of [SDAL](https://doi.org/10.1145/3862856) is illustrated below:

![SDAL Framework](plot/SDAL.png)

## 🛠 Environment Setup

The environment requirements are consistent with the [TSCIL](https://github.com/zqiao11/TSCIL) framework. Please ensure you have the necessary dependencies installed.

## 📊 Supported Datasets

The framework supports the following time-series:

1. [UCI-HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
2. [UWAVE](http://www.timeseriesclassification.com/description.php?Dataset=UWaveGestureLibraryAll)
3. [Dailysports](https://archive.ics.uci.edu/ml/datasets/daily+and+sports+activities) 
4. [WISDM](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset)
5. [GrabMyo](https://physionet.org/content/grabmyo/1.0.2/)
6. [InsectWingbeat](https://timeseriesclassification.com/description.php?Dataset=InsectWingbeat)

<p align="right">(<a href="#readme-top">back to top</a>)</p>



## 📂 Data Configuration

The project utilizes two main data sources depending on the algorithm being executed. You must manually toggle the data path in `utils/setup_elements.py` before running the experiments. And `/data` can be downloaded in [Google Drive](https://drive.google.com/drive/folders/1kylh_VRsJI7qKYf0NVRzsm4U9o1dbWrB?usp=sharing).

### 1. Data Path for SDAL

For our proposed [SDAL](https://doi.org/10.1145/3862856) method, please use the combined time-frequency data:

* **Path:** `/data/savedrfft_K_combined_time/`
* **Processing Note:** The data for SDAL can be processed using the functions defined in `fft_func.py`. The specific implementation and transformation logic are integrated within the individual data processing scripts in `data/` for each dataset.
### 2. Data Path for Baselines

For reproducing other algorithms (including AnaCP and DSAL), please use the standard saved data:

* **Path:** `/data/saved/`

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## 🚀 Running Experiments

### 1. Proposed Method: SDAL

To run the experiments for the [SDAL](https://doi.org/10.1145/3862856) method:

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

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Acknowledgments

This code is based on the open-source [TSCIL](https://github.com/zqiao11/TSCIL) repository. We thank the authors for their contribution to the community.

## Citation

```
@article{10.1145/3862856,
author = {Liu, Jiali and Gao, Zijian and Zhang, Xinran and Yang, Cheng and Liu, Xuan and Xu, Kele and Li, Zhiwei},
title = {Spectral-Regulated Dual-Domain Analytic Learning for Time-Series Class-Incremental Learning},
year = {2026},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
issn = {1556-4681},
url = {https://doi.org/10.1145/3862856},
doi = {10.1145/3862856},
abstract = {The effective management of evolving data streams necessitates Time-Series Class-Incremental Learning (TSCIL), yet existing paradigms struggle to balance computational efficiency against the challenges posed by data non-stationarity. While replay-free Analytic Learning (AL) offers a non-gradient alternative for recursive knowledge accumulation, its efficacy is constrained by an inherent rigidity in representational plasticity. Unlike iterative optimization, AL-based solvers typically operate within a static feature space, making them susceptible to representation collapse and numerical ill-conditioning under the stochastic drift of temporal signals. To address these vulnerabilities, we propose SDAL, a decoupled stability-centric framework for robust analytical stream learning. Recognizing that the limited plasticity of AL requires a more expressive data foundation, we introduce Time-Frequency Dual-Domain Representational Expansion (TFRE). By projecting raw sequences into a high-dimensional joint space of temporal transients and spectral periodicities, TFRE enriches the original representational primitives to mitigate inter-class manifold overlaps. To maintain mathematical integrity, we implement Covariance-Corrected Spectral Regularization (CCR), which stabilizes the closed-form update by imposing structural constraints on the feature covariance matrix, thereby suppressing numerical divergence. Furthermore, we develop Recursive Discriminant Analytic Learning (RDAL) to explicitly maximize class separability by embedding Fisher-like objectives into the analytical framework. Empirical evaluations shows that SDAL achieves state-of-the-art performance while eliminating replay overhead and reducing privacy risks associated with historical data storage, offering a scalable paradigm for continuous learning in non-stationary environments.},
note = {Just Accepted},
journal = {ACM Trans. Knowl. Discov. Data},
month = dec,
keywords = {Time-Series Classification, Class-Incremental Learning, Numerical Stability, Analytic Learning}
}
```

## Contact
For any issues/questions regarding the repo, please contact the following.

Jiali Liu - liujialigreer@163.com

<p align="right">(<a href="#readme-top">back to top</a>)</p>
