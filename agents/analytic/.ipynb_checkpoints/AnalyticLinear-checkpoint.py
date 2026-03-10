# -*- coding: utf-8 -*-
"""
Basic analytic linear modules for the analytic continual learning [1-5].

References:
[1] Zhuang, Huiping, et al.
    "ACIL: Analytic class-incremental learning with absolute memorization and privacy protection."
    Advances in Neural Information Processing Systems 35 (2022): 11602-11614.
[2] Zhuang, Huiping, et al.
    "GKEAL: Gaussian Kernel Embedded Analytic Learning for Few-Shot Class Incremental Task."
    Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023.
[3] Zhuang, Huiping, et al.
    "DS-AL: A Dual-Stream Analytic Learning for Exemplar-Free Class-Incremental Learning."
    Proceedings of the AAAI Conference on Artificial Intelligence. Vol. 38. No. 15. 2024.
[4] Zhuang, Huiping, et al.
    "G-ACIL: Analytic Learning for Exemplar-Free Generalized Class Incremental Learning"
    arXiv preprint arXiv:2403.15706 (2024).
[5] Fang, Di, et al.
    "AIR: Analytic Imbalance Rectifier for Continual Learning."
    arXiv preprint arXiv:2408.10349 (2024).
"""

import torch
from torch.nn import functional as F
from typing import Optional, Union
from abc import abstractmethod, ABCMeta


class AnalyticLinear(torch.nn.Linear, metaclass=ABCMeta):
    def __init__(
        self,
        in_features: int,
        gamma: float = 1e-1,
        bias: bool = False,
        device: Optional[Union[torch.device, str, int]] = None,
        dtype=torch.double,
    ) -> None:
        super(torch.nn.Linear, self).__init__()  # Skip the Linear class
        factory_kwargs = {"device": device, "dtype": dtype}
        self.gamma: float = gamma
        self.bias: bool = bias
        self.dtype = dtype

        # Linear Layer
        if bias:
            in_features += 1
        weight = torch.zeros((in_features, 0), **factory_kwargs)
        self.register_buffer("weight", weight)

    @torch.inference_mode()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.weight)
        if self.bias:
            X = torch.cat((X, torch.ones(X.shape[0], 1).to(X)), dim=-1)
        return X @ self.weight

    @property
    def in_features(self) -> int:
        if self.bias:
            return self.weight.shape[0] - 1
        return self.weight.shape[0]

    @property
    def out_features(self) -> int:
        return self.weight.shape[1]

    def reset_parameters(self) -> None:
        # Following the equation (4) of ACIL, self.weight is set to \hat{W}_{FCN}^{-1}
        self.weight = torch.zeros((self.weight.shape[0], 0)).to(self.weight)

    @abstractmethod
    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        raise NotImplementedError()

    def update(self) -> None:
        assert torch.isfinite(self.weight).all(), (
            "Pay attention to the numerical stability! "
            "A possible solution is to increase the value of gamma. "
            "Setting self.dtype=torch.double also helps."
        )


class RecursiveLinear(AnalyticLinear):
    def __init__(
        self,
        in_features: int,
        gamma: float = 1e-1,
        bias: bool = False,
        device: Optional[Union[torch.device, str, int]] = None,
        dtype=torch.double,
    ) -> None:
        super().__init__(in_features, gamma, bias, device, dtype)
        factory_kwargs = {"device": device, "dtype": dtype}

        # ACIL 原有结构
        self.R: torch.Tensor
        R = torch.eye(self.weight.shape[0], **factory_kwargs) / self.gamma
        self.register_buffer("R", R)

        # # ==================== DEBUG START ====================
        # # 你的 K 矩阵初始化
        # self.register_buffer("K_debug", torch.eye(self.weight.shape[0], **factory_kwargs) * self.gamma)
        # self.debug_count = 0 
        # # ===================== DEBUG END =====================

    @torch.no_grad()
    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        X, Y = X.to(self.weight), Y.to(self.weight)
        if self.bias:
            X = torch.cat((X, torch.ones(X.shape[0], 1).to(X)), dim=-1)

        num_targets = Y.shape[1]
        if num_targets > self.out_features:
            increment_size = num_targets - self.out_features
            tail = torch.zeros((self.weight.shape[0], increment_size)).to(self.weight)
            self.weight = torch.cat((self.weight, tail), dim=1)
        elif num_targets < self.out_features:
            increment_size = self.out_features - num_targets
            tail = torch.zeros((Y.shape[0], increment_size)).to(Y)
            Y = torch.cat((Y, tail), dim=1)

        # ACIL 原有逻辑
        K_small = torch.inverse(torch.eye(X.shape[0]).to(X) + X @ self.R @ X.T)
        self.R -= self.R @ X.T @ K_small @ X @ self.R
        
        # # ==================== DEBUG START ====================
        # # 1. 更新你的 K 矩阵
        # self.K_debug += X.T @ X
        # # 2. 保存当前状态
        # self.save_debug_matrices()
        # # ===================== DEBUG END =====================

        self.weight += self.R @ X.T @ (Y - X @ self.weight)

    # ==================== DEBUG METHODS ====================
    # def save_debug_matrices(self):
    #     """保存 R 和 K 到绝对路径文件"""
    #     import os
    #     # 修改为你指定的绝对路径
    #     base_dir = "/data/liujiali/Documents/gitLib/TSCIL/"
    #     save_path = os.path.join(base_dir, "debug_matrices")
        
    #     # 确保目录存在（如果父目录不存在也会递归创建）
    #     if not os.path.exists(save_path):
    #         os.makedirs(save_path, exist_ok=True)
            
    #     # 使用 .cpu() 避免占用显存，保存 R 和 K_debug
    #     state = {
    #         "R": self.R.detach().cpu(),
    #         "K": self.K_debug.detach().cpu(),
    #         "iter": self.debug_count
    #     }
        
    #     # 生成完整文件路径
    #     file_name = f"matrix_step_{self.debug_count}.pt"
    #     full_file_path = os.path.join(save_path, file_name)
        
    #     torch.save(state, full_file_path)
        
    #     # 可选：打印日志确认保存位置（只在第一次保存时打印，避免刷屏）
    #     if self.debug_count == 0:
    #         print(f"Debug matrices will be saved to: {full_file_path}")
            
    #     self.debug_count += 1
    # =======================================================

class DualDomainRecursiveLinear(AnalyticLinear):
    def __init__(self, in_features, gamma=1e-1, lambda_0=1.0, lambda_1=1.0, bias=False, device=None, dtype=torch.double):
        super().__init__(in_features, gamma, bias, device, dtype)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.lambda_0 = lambda_0
        self.lambda_1 = lambda_1
        
        # 1. 初始化 K 矩阵 (对应你的 K_1 = gamma*I + ...)
        # 注意：在第一个任务开始前，我们先预设为 gamma * I
        self.register_buffer("K", torch.eye(self.weight.shape[0], **factory_kwargs) * self.gamma)
        
        # 2. 注册递归统计量
        self.register_buffer("N_prev", torch.tensor(0.0, **factory_kwargs))
        self.register_buffer("S_prev", torch.zeros((self.weight.shape[0], 1), **factory_kwargs))
        self.register_buffer("C_prev", torch.zeros((self.weight.shape[0], self.weight.shape[0]), **factory_kwargs))

    @torch.no_grad()
    def fit(self, X: torch.Tensor, Y: torch.Tensor) -> None:
        X, Y = X.to(self.weight), Y.to(self.weight)
        if self.bias:
            X = torch.cat((X, torch.ones(X.shape[0], 1).to(X)), dim=-1)

        # 1. 类别扩展：确保 self.weight 的列数能对齐当前任务的总类别数
        num_targets = Y.shape[1]
        if num_targets > self.out_features:
            increment_size = num_targets - self.out_features
            tail = torch.zeros((self.weight.shape[0], increment_size), device=self.weight.device, dtype=self.weight.dtype)
            self.weight = torch.cat((self.weight, tail), dim=1)
        
        # 2. 标签补全：如果当前 Batch 的 Y 维度不足（比如还没见到后面的类），向右补零
        # 这是为了确保 (X.t() @ Y_full - Q_t @ self.weight) 矩阵维度一致
        if num_targets < self.out_features:
            y_tail = torch.zeros((Y.shape[0], self.out_features - Y.shape[1]), device=Y.device, dtype=Y.dtype)
            Y_full = torch.cat((Y, y_tail), dim=1)
        else:
            Y_full = Y

        # --- 核心数学实现 ---
        N_t = X.shape[0]
        # S_t 维度: [d, 1]
        S_t = X.t() @ torch.ones((N_t, 1), device=X.device, dtype=X.dtype)
        H_t_H = X.t() @ X
        
        # 预计算 HTY [d, num_classes]，这是消灭 N*N 矩阵的关键
        # 使用原始 Y (非补全的)，因为拉普拉斯只看当前 Batch 的类别关系
        HTY = X.t() @ Y.to(X.dtype) 
        
        # 优化项 1: 计算 term_Ln (类内)
        # 1.1 得到当前 Batch 各类的样本数
        class_counts = Y.sum(dim=0) # [num_classes]
        # 1.2 将样本数映射回每个样本，得到 D_n_vec
        # Y 是 One-hot，相乘后能精准把每个样本对应的类大小提取出来
        D_n_vec = (Y @ class_counts.unsqueeze(1)).flatten() 
        
        # 1.3 结合律计算：X.t() @ Dn @ X - (X.t() @ Y) @ (Y.t() @ X)
        term_Ln = (X.t() * D_n_vec) @ X - (HTY @ HTY.t())
        
        # 优化项 2: 计算 term_Lm (类间)
        # D_m_vec = N_t - D_n_vec
        D_m_vec = N_t - D_n_vec
        # X.t() @ Dm @ X - (X.t() @ (J - Y@Y.t()) @ X)
        # 其中 X.t() @ J @ X 实际上等于 S_t @ S_t.t()
        term_Lm = (X.t() * D_m_vec) @ X - (S_t @ S_t.t() - HTY @ HTY.t())

        # 3. 计算 Q_t (使用该 Batch 进入前的 N_prev, S_prev, C_prev)
        # 注意：这里的 term_inter 对应公式中的 N_t*C_t-1 - S_t*S_t-1^T - S_t-1*S_t^T
        term_inter = N_t * self.C_prev - self.S_prev @ S_t.t() - S_t @ self.S_prev.t()
        
        Q_t = (1 - self.lambda_1 * self.N_prev) * H_t_H + \
              self.lambda_0 * term_Ln - \
              self.lambda_1 * term_Lm - \
              self.lambda_1 * term_inter
        
        # 4. 更新 K 矩阵及其逆
        self.K += Q_t
        # 5. 更新权重 (使用 torch.linalg.solve 代替 torch.inverse)
        # 计算残差 (Residual): HTY_batch - Q_t * weight_prev
        residual = X.t() @ Y_full - Q_t @ self.weight
        
        # 求解线性方程组 K * delta_W = residual，得到权重增量
        # 这种方式比 K_inv @ residual 稳定得多，尤其是在特征多重共线性严重的 GrabMyo 数据集上
        delta_W = torch.linalg.solve(self.K, residual)
        
        self.weight += delta_W
        # deletd by greer 26-02-02
        # # 如果特征维度 d 较大，建议使用 torch.linalg.solve 代替 inverse 以提高稳定性
        # K_inv = torch.inverse(self.K)
        
        # # 5. 更新权重 (Delta Rule 形式)
        # # 使用补全后的 Y_full
        # self.weight += K_inv @ (X.t() @ Y_full - Q_t @ self.weight)
        
        # 6. 【关键】更新递归统计量，供下一个 Batch 使用
        self.N_prev += N_t
        self.S_prev += S_t
        self.C_prev += H_t_H
        
class GeneralizedARM(AnalyticLinear):
    """Analytic Re-weighting Module (ARM) for generalized CIL."""

    def __init__(
        self,
        in_features: int,
        gamma: float = 1e-1,
        bias: bool = False,
        device: Optional[Union[torch.device, str, int]] = None,
        dtype=torch.double,
    ) -> None:
        super().__init__(in_features, gamma, bias, device, dtype)
        factory_kwargs = {"device": device, "dtype": dtype}

        weight = torch.zeros((in_features, 0), **factory_kwargs)
        self.register_buffer("weight", weight)

        A = torch.zeros((0, in_features, in_features), **factory_kwargs)
        self.register_buffer("A", A)

        C = torch.zeros((in_features, 0), **factory_kwargs)
        self.register_buffer("C", C)

        self.cnt = torch.zeros(0, dtype=torch.int, device=device)

    @property
    def out_features(self) -> int:
        return self.C.shape[1]

    @torch.inference_mode()
    def fit(self, X: torch.Tensor, y: torch.Tensor) -> None:
        X = X.to(self.weight)
        # Bias
        if self.bias:
            X = torch.concat((X, torch.ones(X.shape[0], 1)), dim=-1)

        # GCIL
        num_targets = int(y.max()) + 1
        if num_targets > self.out_features:
            increment_size = num_targets - self.out_features
            torch.cuda.empty_cache()
            # Increment C
            tail = torch.zeros((self.C.shape[0], increment_size)).to(self.weight)
            self.C = torch.concat((self.C, tail), dim=1)
            # Increment cnt
            tail = torch.zeros((increment_size,)).to(self.cnt)
            self.cnt = torch.concat((self.cnt, tail))
            # Increment A
            tail = torch.zeros((increment_size, self.in_features, self.in_features))
            self.A = torch.concat((self.A, tail.to(self.A)))
            torch.cuda.empty_cache()
        else:
            num_targets = self.out_features

        # ACIL
        Y = F.one_hot(y, max(num_targets, num_targets)).to(self.C)
        self.C += X.T @ Y

        # Label Balancing
        y_labels, label_cnt = torch.unique(y, sorted=True, return_counts=True)
        y_labels, label_cnt = y_labels.to(self.cnt.device), label_cnt.to(
            self.cnt.device
        )
        self.cnt[y_labels] += label_cnt

        # Accumulate
        for i in range(num_targets):
            X_i = X[y == i]
            self.A[i] += X_i.T @ X_i

    @torch.inference_mode()
    def update(self):
        cnt_inv = 1 / self.cnt.to(self.dtype)
        cnt_inv[torch.isinf(cnt_inv)] = 0  # replace inf with 0
        cnt_inv *= len(self.cnt) / cnt_inv.sum()

        weighted_A = torch.sum(cnt_inv[:, None, None].mul(self.A), dim=0)
        A = weighted_A + self.gamma * torch.eye(self.in_features).to(self.A)
        C = self.C.mul(cnt_inv[None, :])

        self.weight = torch.inverse(A) @ C
