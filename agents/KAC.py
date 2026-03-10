# -*- coding: UTF-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from agents.base import BaseLearner
from models.kac_clf import KACLayer 
from utils.optimizer import set_optimizer

class KACLearner(BaseLearner):
    def __init__(self, model, args):
        super(KACLearner, self).__init__(model, args)
        self.feature_dim = self.model.head.in_features
        self.num_grids = args.num_grids # 从 args 获取网格数，默认8
        
        # 初始替换：在构造函数中就将 head 替换为 KACLayer
        kac_head = KACLayer(
            input_dim=self.feature_dim,
            output_dim=self.model.head.out_features,
            num_grids=self.num_grids
        )
        # 将 KAC 挂载到原模型的 head 属性上
        self.model.head = kac_head
        self.model.to(self.device)

    def before_task(self, y_train):
        """
        重写准备工作：
        KAC 的维度扩展不能简单用 update_head，因为它内部有特殊的权重复用逻辑。
        """
        self.task_now += 1
        self.classes_in_task = list(set(y_train.tolist()))
        n_new_classes = len(self.classes_in_task)
        
        if self.task_now == 0:
            # 第一个任务：如果初始维度不对，在这里调整
            # 假设初始 head 已经由 __init__ 替换
            pass
        else:
            # 增量任务：手动扩展 KAC 的 spline_linear 权重
            self._expand_kac_head(n_new_classes)
            
            # 重新设置优化器以包含新添加的参数
            self.model.to(self.device)
            self.optimizer = set_optimizer(self.model, self.args, task_now=self.task_now)

        # 保持基类的 Criterion 初始化逻辑
        if self.args.criterion == 'BCE':
            from utils.utils import BinaryCrossEntropy
            self.criterion = BinaryCrossEntropy(dim=self.model.head.spline_linear.out_features, device=self.device)
        else:
            self.criterion = torch.nn.CrossEntropyLoss()

    def _expand_kac_head(self, n_new):
        """
        KAC 权重的“缝合”手术：
        保持旧类别的映射不变，为新类别初始化新的样条权重。
        """
        kac_layer = self.model.head
        old_dim = kac_layer.spline_linear.out_features
        new_dim = old_dim + n_new
        
        # KAC 样条层的输入维度是 input_dim * num_grids
        in_features_combined = self.feature_dim * self.num_grids
        
        # 1. 备份旧权重
        old_weight = kac_layer.spline_linear.weight.data # [old_dim, in_combined]
        
        # 2. 创建新层
        new_spline_linear = nn.Linear(in_features_combined, new_dim, bias=False)
        
        # 3. 初始化新权重并缝合
        # 使用 KAC 推荐的截断正态分布初始化
        nn.init.trunc_normal_(new_spline_linear.weight.data, mean=0, std=0.1)
        new_spline_linear.weight.data[:old_dim, :] = old_weight
        
        # 4. 替换
        kac_layer.spline_linear = new_spline_linear
        self.model.to(self.device)

    def train_epoch(self, dataloader, epoch):
        """
        实现具体的训练逻辑。可以直接调用基类的 cross_entropy_epoch_run。
        """
        # 注意：这里返回的参数个数要根据你基类里 cross_entropy_epoch_run 的最新实现来匹配
        # 你的基类现在返回：avg_total_loss, avg_ce_loss, avg_decorr_loss, epoch_acc
        res = self.cross_entropy_epoch_run(dataloader=dataloader, epoch=epoch, mode='train')
        
        # 为了兼容 learn_task 里的接收：epoch_loss_train, epoch_acc_train
        # 我们取第一个（总损失）和最后一个（准确率）
        return res[0], res[-1]