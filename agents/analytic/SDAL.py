# -*- coding: utf-8 -*-
"""
Implementation of the ACIL [1] and the G-ACIL [2].
The G-ACIL is a generalization of the ACIL in the generalized setting.
For the popular setting, the G-ACIL is equivalent to the ACIL.

References:
[1] Zhuang, Huiping, et al.
    "ACIL: Analytic class-incremental learning with absolute memorization and privacy protection."
    Advances in Neural Information Processing Systems 35 (2022): 11602-11614.
[2] Zhuang, Huiping, et al.
    "G-ACIL: Analytic Learning for Exemplar-Free Generalized Class Incremental Learning"
    arXiv preprint arXiv:2403.15706 (2024).
"""

import torch
from os import path
from tqdm import tqdm
from torch._prims_common import DeviceLikeType
from .Buffer import RandomBuffer
from torch.nn import DataParallel
from .Learner import Learner, loader_t
from .AnalyticLinear import AnalyticLinear, RecursiveLinear, DualDomainRecursiveLinear

class SDAL(torch.nn.Module):
    def __init__(
        self,
        backbone_output: int,
        activation_func = None,
        backbone: torch.nn.Module = torch.nn.Flatten(),
        buffer_size: int = 8192,
        gamma: float = 1e-3,
        lambda_0: float = 1.0,
        lambda_1: float = 1.0,
        device=None,
        dtype=torch.double,
        linear_type: type[AnalyticLinear] = DualDomainRecursiveLinear,
    ) -> None:
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.backbone = backbone
        self.backbone_output = backbone_output
        self.buffer_size = buffer_size
        self.buffer = RandomBuffer(
            backbone_output, 
            buffer_size, 
            activation=activation_func, 
            **factory_kwargs
        )
        self.analytic_linear = linear_type(
            in_features=buffer_size, 
            gamma=2*gamma, 
            lambda_0=lambda_0, 
            lambda_1=lambda_1, 
            **factory_kwargs
        )
        self.eval()
        
    @torch.no_grad()
    def feature_expansion(self, X: torch.Tensor) -> torch.Tensor:
        out = self.backbone(X)
        return self.buffer(out.to(self.analytic_linear.weight.dtype))
        
    @torch.no_grad()
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.analytic_linear(self.feature_expansion(X))
        
    @torch.no_grad()
    def fit(self, X: torch.Tensor, y: torch.Tensor, **kwargs) -> None:
        Y = torch.nn.functional.one_hot(y)
        X = self.feature_expansion(X)
        self.analytic_linear.fit(X, Y)
        
    @torch.no_grad()
    def update(self) -> None:
        if hasattr(self.analytic_linear, 'update'):
            self.analytic_linear.update()