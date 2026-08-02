# agents/MiniRocket_RDAL.py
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
from .minirocket.minirocket_multivariate import fit as fit_minirocket
from .minirocket.minirocket_multivariate import transform as transform_minirocket

class MiniRocketLearner(BaseLearner):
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
        # minirocket
        self.minirocket_parameters = None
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
       
        ################################## rocket ################################## 
        x_train = x_train.astype(np.float32)
        x_val = x_val.astype(np.float32)
        if x_train.ndim == 3 and x_train.shape[1] > x_train.shape[2]: 
            # 举例：如果是 [Batch, 128, 9] -> 转为 [Batch, 9, 128]
            x_train = np.transpose(x_train, (0, 2, 1))
            x_val = np.transpose(x_val, (0, 2, 1))
        # =========================================================================
        if self.task_now == 0:
            num_kernels = getattr(self.args, "num_kernels", 10000)
            if self.args.verbose:
                print(f"[MiniRocket] Initializing Multivariate parameters with {num_kernels} kernels...")
            
            # fit_minirocket 会返回多变量核的全部权重、偏置分位数以及随机通道组合元组
            self.minirocket_parameters = fit_minirocket(x_train, num_features=num_kernels)
            
            # 动态跑一次 transform，以精准获取多变量特征变换后的确切维度（输出层宽度）
            dummy_feat = transform_minirocket(x_train[:2], self.minirocket_parameters)
            self.rocket_feat_dim = dummy_feat.shape[-1]
            
            if self.args.verbose:
                print(f"[MiniRocket] Success. Feature dimension allocated: {self.rocket_feat_dim}")
                
        if self.args.verbose:
            print(f"[MiniRocket] Transforming multivariate training and validation arrays...")
        x_train_rocket = transform_minirocket(x_train, self.minirocket_parameters)
        x_val_rocket = transform_minirocket(x_val, self.minirocket_parameters)
       # =========================================================================
        train_dataloader = Dataloader_from_numpy(x_train_rocket, y_train, self.args.batch_size, shuffle=True)
        val_dataloader = Dataloader_from_numpy(x_val_rocket, y_val, self.args.batch_size, shuffle=False)
        # 26-06-28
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
    def train_epoch(self, dataloader, epoch):
        """在初始化阶段执行基础训练fortrain"""        
        total = 0
        correct = 0
        epoch_total_loss = 0.0  # 统一命名为total_loss
        epoch_ce_loss = 0.0      # 交叉熵损失
        epoch_decorr_loss = 0.0  # 解相关损失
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
            total_loss, ce_loss_val, decorr_loss = decorr_criterion(features, ce_loss)

            # 反向传播
            total_loss.backward()
            self.optimizer_step(epoch)

            # 累加损失
            epoch_total_loss += total_loss.item()
            epoch_ce_loss += ce_loss_val.item()
            epoch_decorr_loss += decorr_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            batch_correct = prediction.eq(y).sum().item()
            correct += batch_correct

        # 计算平均值
        avg_total_loss = epoch_total_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        avg_ce_loss = epoch_ce_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        avg_decorr_loss = epoch_decorr_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        # 根据是否启用解相关损失返回不同的值
        if decorr_criterion is not None:
            # 返回4个值：总损失、CE损失、解相关损失、准确率
            return avg_total_loss, avg_ce_loss, avg_decorr_loss, epoch_acc
        else:
            # 返回2个值：总损失、准确率（这种情况下总损失=CE损失）
            return avg_total_loss, None, None,epoch_acc
    def cross_entropy_epoch_run(self, dataloader, epoch=None, mode='val'):
        total = 0
        correct = 0
        epoch_total_loss = 0  # 总损失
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
           
    def evaluate(self, task_stream, path=None):
        """评估增量学习任务，完全排除task0"""
        if self.task_now == 0:  # 基础训练完成后初始化
            self.num_tasks = task_stream.n_tasks
            # 初始化矩阵时排除task0，所以矩阵大小是 (num_tasks-1) x (num_tasks-1)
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
                # minirocket #
                x_eval_raw = x_eval_raw.astype(np.float32)
                if x_eval_raw.ndim == 3 and x_eval_raw.shape[1] > x_eval_raw.shape[2]:
                    x_eval_raw = np.transpose(x_eval_raw, (0, 2, 1))
                x_eval_rocket = transform_minirocket(x_eval_raw, self.minirocket_parameters)    
                eval_dataloader_i = Dataloader_from_numpy(x_eval_rocket, y_eval, self.batch_size, shuffle=False)
                #########
                # eval_dataloader_i = Dataloader_from_numpy(x_eval, y_eval, self.batch_size, shuffle=False)

                if self.cf_matrix and self.task_now+1 == self.num_tasks and mode == 'test': 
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