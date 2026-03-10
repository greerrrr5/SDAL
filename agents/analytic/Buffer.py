# -*- coding: utf-8 -*-
"""
Buffer layers for the analytic learning based CIL [1-4].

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
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Callable
from abc import ABCMeta, abstractmethod
import math

activation_t = Union[Callable[[torch.Tensor], torch.Tensor], torch.nn.Module]


class Buffer(torch.nn.Module, metaclass=ABCMeta):
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError()


class RandomBuffer(torch.nn.Linear, Buffer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device=None,
        dtype=torch.float,
        activation: Optional[activation_t] = torch.relu_,
    ) -> None:
        super(torch.nn.Linear, self).__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.in_features = in_features
        self.out_features = out_features
        self.activation: activation_t = (
            torch.nn.Identity() if activation is None else activation
        )

        W = torch.empty((out_features, in_features), **factory_kwargs)
        b = torch.empty(out_features, **factory_kwargs) if bias else None

        # Using buffer instead of parameter
        self.register_buffer("weight", W)
        self.register_buffer("bias", b)

        # Random Initialization
        self.reset_parameters()

    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(self.weight)
        return self.activation(super().forward(X))

class FreqRandomBuffer(nn.Module):
    """
    Frequency-domain Random Feature Expansion Layer.
    Converts time-domain features to frequency domain (via FFT),
    applies normalization and random linear projection to high-dimensional space.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device=None,
        dtype=torch.float,
        activation: Optional[Callable] = torch.relu_,
        use_amplitude: bool = True,     # True: use magnitude spectrum; False: use real part
        freq_reduction: float = 0.5,    # use first N*freq_reduction frequencies
        normalize: bool = True
    ):
        super(FreqRandomBuffer, self).__init__()
        factory_kwargs = {"device": device, "dtype": dtype}

        self.in_features = in_features
        self.out_features = out_features
        self.activation = torch.nn.Identity() if activation is None else activation
        self.use_amplitude = use_amplitude
        self.freq_reduction = freq_reduction
        self.normalize = normalize

        # 创建随机投影矩阵（固定，不可学习）
        W = torch.empty((out_features, int(in_features * freq_reduction)), **factory_kwargs)
        nn.init.normal_(W, mean=0.0, std=1.0 / (in_features ** 0.5))
        self.register_buffer("weight", W)

        b = torch.zeros(out_features, **factory_kwargs) if bias else None
        if b is not None:
            self.register_buffer("bias", b)

        print(f"✅ [FreqRandomBuffer] initialized: in={in_features}, out={out_features}, freq_reduction={freq_reduction}")

    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        X: [batch, in_features]
        1. Convert to frequency domain (1D FFT)
        2. Take amplitude or real part
        3. Normalize (optional)
        4. Random projection + activation
        """    
        # (1) FFT along feature dimension
        if X.device.type == "cuda":
            freq_X = torch.fft.rfft(X.cpu(), dim=1).to(X.device)
        else:
            freq_X = torch.fft.rfft(X, dim=1)
        # freq_X = torch.fft.rfft(X, dim=1)  # [batch, in_features//2 + 1]
        freq_X = freq_X[:, :int(self.in_features * self.freq_reduction)]

        # (2) Use amplitude or real part
        if self.use_amplitude:
            freq_X = torch.abs(freq_X)
        else:
            freq_X = freq_X.real

        # (3) Optional normalization (to avoid scale explosion)
        if self.normalize:
            freq_X = F.layer_norm(freq_X, freq_X.shape[1:])

        # (4) Linear projection using random weights
        proj = F.linear(freq_X, self.weight, self.bias if hasattr(self, "bias") else None)

        # (5) Activation
        return self.activation(proj)

class FourierRandomBuffer(nn.Module):
    def __init__(self, in_features, out_features, sigma=1.0, normalize=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.normalize = normalize

        # rfft 输出长度
        self.freq_dim = in_features // 2 + 1

        # 随机权重矩阵（real part）
        W = torch.randn(self.freq_dim, out_features) / (self.freq_dim ** 0.5)
        self.register_buffer("W", W)
        self.register_buffer("b", 2 * math.pi * torch.rand(out_features))

        self.sigma = sigma

    def forward(self, X):
        # X: [B, in_features]
        if X.device.type == "cuda":
            freq_X = torch.fft.rfft(X.cpu(), dim=1).to(X.device)
        else:
            freq_X = torch.fft.rfft(X, dim=1)
        freq_X = torch.abs(freq_X)             # 取幅度谱

        if self.normalize:
            freq_X = F.layer_norm(freq_X, freq_X.shape[1:])

        # 映射
        proj = torch.cos(freq_X @ self.W / self.sigma + self.b)
        return proj

class ResidualFourier(nn.Module):
    """
    Residual-enhanced Fourier Random Feature Expansion Layer.
    保留原始时域特征，通过 learnable α 平衡原特征与Fourier映射。
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        sigma: float = 1.0,
        normalize: bool = True,
        learn_alpha: bool = True,
        init_alpha: float = 0.5,
        freeze_fourier: bool = True,
    ):
        super().__init__()
        self.fourier = FourierRandomBuffer(
            in_features=in_dim,
            out_features=out_dim,
            sigma=sigma,
            normalize=normalize,
        )

        # 若维度不同则线性映射 skip 分支
        if out_dim != in_dim:
            self.skip_proj = nn.Linear(in_dim, out_dim, bias=False)
        else:
            self.skip_proj = nn.Identity()

        # learnable α
        if learn_alpha:
            self.alpha = nn.Parameter(torch.tensor(init_alpha))
        else:
            self.register_buffer("alpha", torch.tensor(init_alpha))

        # Optionally freeze Fourier
        if freeze_fourier:
            for p in self.fourier.parameters():
                p.requires_grad = False

        print(f"✅ [ResidualFourier] in={in_dim}, out={out_dim}, σ={sigma}, α={init_alpha}, norm={normalize}")

    def forward(self, x):
        # 原特征
        skip = self.skip_proj(x)
        # Fourier 映射特征
        f_feat = self.fourier(x)
        # 残差融合
        return self.alpha * f_feat + (1 - self.alpha) * skip

class MultiLayerRandomBuffer(Buffer):
    def __init__(
        self,
        in_features: int,
        out_features: int, # 最终输出给解析头的维度
        num_layers: int = 3, # 推荐 3 层
        device=None,
        dtype=torch.float,
        activation: Optional[activation_t] = torch.relu_,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.num_layers = num_layers
        self.activation = torch.nn.Identity() if activation is None else activation

        # 为了保证特征能够混合且不丢失信息，中间层维度通常保持与 buffer_size 一致
        # 或者逐层递增，这里简化处理，让每一层都输出 out_features 维度
        self.layers = torch.nn.ModuleList()
        
        current_in = in_features
        for i in range(num_layers):
            W = torch.empty((out_features, current_in), **factory_kwargs)
            b = torch.empty(out_features, **factory_kwargs)
            
            # 使用 register_buffer 确保这些权重不参与反向传播，且随模型保存
            self.register_buffer(f"weight_{i}", W)
            self.register_buffer(f"bias_{i}", b)
            
            # 随机初始化 (可以使用 He 初始化或 Xavier 初始化)
            torch.nn.init.kaiming_uniform_(getattr(self, f"weight_{i}"), a=math.sqrt(5))
            torch.nn.init.uniform_(getattr(self, f"bias_{i}"), -0.1, 0.1)
            
            # 下一层输入就是当前层的输出
            current_in = out_features

    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.to(getattr(self, "weight_0"))
        res = X
        for i in range(self.num_layers):
            W = getattr(self, f"weight_{i}")
            b = getattr(self, f"bias_{i}")
            # 计算线性变换：XW^T + b
            res = torch.nn.functional.linear(res, W, b)
            # 每一层都经过激活函数（最后一层可以考虑不加，但我建议加，以保持非线性）
            res = self.activation(res)
        return res
        
class GaussianKernel(Buffer):
    def __init__(
        self, mean: torch.Tensor, sigma: float = 1, device=None, dtype=torch.float
    ) -> None:
        super().__init__()
        self.device = device
        self.dtype = dtype
        factory_kwargs = {"device": device, "dtype": dtype}
        assert len(mean.shape) == 2, "The mean should be a 2D tensor."
        mean = mean[None, :, :].to(**factory_kwargs)
        beta = 1 / (2 * (sigma**2))
        self.register_buffer("mean", mean)
        self.register_buffer("beta", torch.tensor(beta, **factory_kwargs))

    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = torch.square_(torch.cdist(X.to(self.mean), self.mean))
        return torch.exp_(X.mul_(-self.beta))

    def init(self, X: torch.Tensor, size: Optional[int] = None) -> None:
        if size is not None:
            if size <= X.shape[0]:
                idx = torch.randperm(size).to(X.device)
                X = X[idx]
            else:
                # The buffer size is suggested to be greater than the number of initial samples.
                # Generate center vectors randomly
                n_require = size - X.shape[0]
                W_proj = torch.normal(mean=0, std=1, size=(n_require, X.shape[0])).to(X)
                W_proj /= torch.sum(W_proj, dim=0)
                X = torch.cat([X, W_proj @ X], dim=0)
        self.mean = X.to(self.mean)
