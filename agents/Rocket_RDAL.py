# agents/Rocket_RDAL.py
import torch
import torch.nn as nn
import numpy as np
from ray import tune
from sklearn.metrics import confusion_matrix
import seaborn as sn
import matplotlib.pyplot as plt
import pandas as pd
import os, sys
from agents.base import BaseLearner
from .analytic.SDAL import SDAL as AnalyticSDAL
from .analytic.utils import set_weight_decay
from utils.data import Dataloader_from_numpy
from utils.utils import EarlyStopping
from utils.optimizer import set_optimizer, adjust_learning_rate
from torch.optim import lr_scheduler
from .analytic.AnalyticLinear import DualDomainRecursiveLinear
from agents.analytic.Buffer import ResidualFourier,FourierRandomBuffer, MultiLayerRandomBuffer
from .rocket.rocket_functions import generate_kernels, apply_kernels

class RocketLearner(BaseLearner):
    def __init__(self, model, args):
        super().__init__(model, args)
        self.args=args
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(args.device, non_blocking=True)
        # 初始化 task 相关属性
        self.num_tasks = -1
        self.task_now = -1
        args.tsne = False
        self.Acc_tasks = {'valid': {}, 'test': {}}
        self.training_mse_history = []  # 每个任务后的训练MSE损失
        self.final_test_acc_history = []  # 每个任务后的最终测试精度
        # rocket
        self.kernels = None
        # 保持原有的临时列表（用于当前任务）
        if self.cf_matrix:
            self.y_pred_cf, self.y_true_cf = [], []  # Collected results for Confusion matrix
        # ToDO: Consider the case that class order can change!
        self.learned_classes = []  
        self.classes_in_task = []
        
    def before_task(self, y_train):
        self.task_now += 1
        self.classes_in_task = list(set(y_train.tolist()))
        n_new_classes = len(self.classes_in_task)
        assert n_new_classes > 1, "A task must contain more than 1 class"
        if self.args.verbose:
            print('\n--> Task {}: {} classes in total'.format(self.task_now, len(self.learned_classes + self.classes_in_task)))

        torch.cuda.empty_cache()
            
    def learn_task(self, task):
        (x_train, y_train), (x_val, y_val), _ = task
        self.before_task(y_train)
        # 26-06-28
        ################################## rocket ################################## 
        if x_train.ndim == 3:
            B_tr, L_tr, C_tr = x_train.shape
            B_va, L_va, C_va = x_val.shape
            
            # 先将其彻底拉平成 2D 矩阵
            x_train_2d = x_train.reshape(B_tr, -1)
            x_val_2d = x_val.reshape(B_va, -1)
        else:
            x_train_2d = x_train
            x_val_2d = x_val
        x_train_2d = np.ascontiguousarray(x_train_2d, dtype=np.float64)
        x_val_2d = np.ascontiguousarray(x_val_2d, dtype=np.float64)
        # =========================================================================
        if self.task_now == 0:
            # 仅在 Task 0 时，根据输入序列的长度，随机生成 10,000 个静态卷积核
            input_length = x_train_2d.shape[-1]
            num_kernels = getattr(self.args, "num_kernels", 10000)
            if self.args.verbose:
                print(f"[ROCKET] Initializing {num_kernels} random static kernels. Sequence Length: {input_length}")
            self.kernels = generate_kernels(input_length, num_kernels)
            # 由于每个 Kernel 产出 ppv 和 max 两个特征，所以转换后的真实特征维度是 num_kernels * 2
            self.rocket_feat_dim = num_kernels * 2
            if self.args.verbose:
                print(f"[MiniRocket] Success. Feature dimension allocated: {self.rocket_feat_dim}")
        if self.args.verbose:
            print(f"[ROCKET] Transforming training and validation arrays via Numba parallel kernels...")
        x_train_rocket = apply_kernels(x_train_2d, self.kernels)
        x_val_rocket = apply_kernels(x_val_2d, self.kernels)
        ################################## rocket ##################################
        
        train_dataloader = Dataloader_from_numpy(x_train_rocket, y_train, self.args.batch_size, shuffle=True)
        val_dataloader = Dataloader_from_numpy(x_val_rocket, y_val, self.args.batch_size, shuffle=False)
        if self.task_now == 0:    
            torch.cuda.empty_cache()
            self.combined_backbone = nn.Identity().to(self.args.device)
            self.rdal = AnalyticSDAL(
                backbone_output=self.rocket_feat_dim,
                backbone=self.combined_backbone,
                buffer_size=self.args.buffer_size,
                gamma=self.args.gamma,
                lambda_0=self.args.lambda_0,
                lambda_1=self.args.lambda_1,
                device=self.args.device,
                dtype=torch.double,
                activation_func = torch.relu_,
            )
        self.rdal.eval()
        for x, y in train_dataloader:
            x, y = x.to(self.args.device), y.to(self.args.device)
            if y.size == 1:
                y.unsqueeze()
            self.rdal.fit(x, y, increase_size=len(self.classes_in_task))
        self.rdal.update()

 
    def evaluate(self, task_stream, path=None):
        """评估增量学习任务，完全排除task0"""
        if self.task_now == 0:  # 基础训练完成后初始化
            self.num_tasks = task_stream.n_tasks
            self.Acc_tasks = {'valid': np.zeros((self.num_tasks, self.num_tasks)),
                              'test': np.zeros((self.num_tasks, self.num_tasks))}
        self.rdal.eval()
        eval_modes = ['valid', 'test']
        
        for mode in eval_modes:
            if self.args.verbose:
                print('\n ======== Evaluate on {} set ========'.format(mode))
            for i in range(self.task_now + 1):
                # 获取评估数据 - 注意：task_stream.tasks的索引可能需要调整
                (x_eval_raw, y_eval) = task_stream.tasks[i][1] if mode == 'valid' else task_stream.tasks[i][2]
                # rocket
                if x_eval_raw.ndim == 3:
                    x_eval_2d = x_eval_raw.reshape(x_eval_raw.shape[0], -1)
                else:
                    x_eval_2d = x_eval_raw
                x_eval_2d = np.ascontiguousarray(x_eval_2d, dtype=np.float64)
                x_eval_rocket = apply_kernels(x_eval_2d, self.kernels)
                eval_dataloader_i = Dataloader_from_numpy(x_eval_rocket, y_eval, self.batch_size, shuffle=False)
                #########
                # eval_dataloader_i = Dataloader_from_numpy(x_eval, y_eval, self.batch_size, shuffle=False)

                if self.cf_matrix and self.task_now+1 == self.num_tasks and mode == 'test':  # Collect results for CM
                    eval_loss_i, eval_acc_i = self.test_for_cf_matrix(eval_dataloader_i)
                else:
                    eval_loss_i, _,_,eval_acc_i = self.cross_entropy_epoch_run(eval_dataloader_i, mode='test')

                if self.args.verbose:
                    print('Task {}: Accuracy == {}, Test CE Loss == {} ;'.format(i, eval_acc_i, eval_loss_i))
                self.Acc_tasks[mode][self.task_now][i] = np.around(eval_acc_i, decimals=2)

            # 打印精度矩阵
            if self.task_now + 1== self.num_tasks and self.args.verbose:
                with np.printoptions(suppress=True):
                    print('Accuracy matrix of all tasks:')
                    print(self.Acc_tasks[mode])
        # TSNE可视化
        if self.args.tsne and not self.args.tune:
            tsne_path = path + 't{}'.format(self.task_now)
            super().feature_space_tsne_visualization(task_stream, path=tsne_path)
        
    def cross_entropy_epoch_run(self, dataloader, epoch=None, mode='val'):
        total = 0
        correct = 0
        epoch_total_loss = 0  # 总损失
        epoch_ce_loss = 0     # 交叉熵损失
        batch_count = 0

        self.rdal.eval()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)

            if y.size == 1:
                y.unsqueeze()
            with torch.no_grad():
                outputs = self.rdal(x)
                ce_loss = self.criterion(outputs, y)
                # 验证模式下，总损失就是交叉熵损失
                epoch_total_loss += ce_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()

               # 计算平均值
        avg_total_loss = epoch_total_loss / (batch_id+1) 
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        return avg_total_loss, None, None, epoch_acc
    
    def cross_entropy_epoch_runforval(self, dataloader, epoch=None, mode='val'):
        total = 0
        correct = 0
        epoch_total_loss = 0  # 总损失
        epoch_ce_loss = 0     # 交叉熵损失
        batch_count = 0

        self.model.eval()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)

            if y.size == 1:
                y.unsqueeze()
            with torch.no_grad():
                outputs = self.model(x)
                ce_loss = self.criterion(outputs, y)

                # 累加交叉熵损失
                epoch_ce_loss += ce_loss.item()
                # 验证模式下，总损失就是交叉熵损失
                epoch_total_loss += ce_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()

        # 计算平均值
        avg_total_loss = epoch_total_loss / (batch_id+1) 
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        return avg_total_loss, None, None, epoch_acc
   
    def train_epoch(self, dataloader, epoch):
        """在初始化阶段执行基础训练fortrain"""        
        total = 0
        correct = 0
        epoch_total_loss = 0.0  # 统一命名为total_loss
        epoch_ce_loss = 0.0      # 交叉熵损失
        batch_count = 0


        self.model.train()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)

            # 处理y维度
            if y.size == 1:
                y.unsqueeze()

            self.optimizer.zero_grad()
            outputs = self.model(x)

            # 获取特征（假设您的模型有encoder方法）
            features = self.model.feature(x)
            ce_loss = self.criterion(outputs, y)

            # 反向传播
            total_loss.backward()
            self.optimizer_step(epoch)

            # 累加损失
            epoch_total_loss += total_loss.item()
            epoch_ce_loss += ce_loss_val.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            batch_correct = prediction.eq(y).sum().item()
            correct += batch_correct

        # 计算平均值
        avg_total_loss = epoch_total_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        avg_ce_loss = epoch_ce_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        # 返回2个值：总损失、准确率（这种情况下总损失=CE损失）
        return avg_total_loss, None, None,epoch_acc
        
    def test_for_cf_matrix(self, dataloader):
        total = 0
        correct = 0
        epoch_loss = 0.0
        ce_loss = torch.nn.CrossEntropyLoss()
        
        # 使用rdal进行评估
        self.rdal.eval()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)
    
            if y.size == 1:
                y.unsqueeze()
    
            with torch.no_grad():
                outputs = self.rdal(x)
                step_loss = ce_loss(outputs, y)
    
                predictions = (torch.max(torch.exp(outputs), 1)[1]).data.cpu().numpy()
                labels = y.data.cpu().numpy()
                self.y_pred_cf.extend(predictions)  # Save Prediction
                self.y_true_cf.extend(labels)  # Save Truth

            epoch_loss += step_loss
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()
        
        epoch_acc = 100.0 * (correct / total)
        epoch_loss /= (batch_id + 1)  # avg loss of a mini batch
    
        return epoch_loss, epoch_acc