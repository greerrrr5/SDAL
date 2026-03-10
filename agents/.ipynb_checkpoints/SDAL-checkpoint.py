# agents/ACIL.py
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
from utils.utils import EarlyStopping, DecorrelationLoss, NormDecorrelationLoss
from utils.optimizer import set_optimizer, adjust_learning_rate
from torch.optim import lr_scheduler
from .analytic.AnalyticLinear import DualDomainRecursiveLinear
from agents.analytic.Buffer import ResidualFourier,FourierRandomBuffer, MultiLayerRandomBuffer

class SDALLearner(BaseLearner):
    def __init__(self, model, args):
        super().__init__(model, args)
        self.args=args
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(args.device, non_blocking=True)
        # 初始化 task 相关属性
        self.num_tasks = -1
        self.task_now = -1
        args.tsne = True
        self.Acc_tasks = {'valid': {}, 'test': {}}
        self.spectrum_history = []  # 每个任务后的特征谱数据
        self.training_mse_history = []  # 每个任务后的训练MSE损失
        self.final_test_acc_history = []  # 每个任务后的最终测试精度
        # 保持原有的临时列表（用于当前任务）
        if self.cf_matrix:
            self.y_pred_cf, self.y_true_cf = [], []  # Collected results for Confusion matrix
        if not self.args.tune:
            self.ckpt_path = args.exp_path + '/ckpt_r{}.pt'.format(self.run_id)
        else:
            # To avoid conflicts between multiple running trials
            self.ckpt_path = args.exp_path + '/ckpt_{}_r{}.pt'.format(os.getpid(), self.run_id)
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
        train_dataloader = Dataloader_from_numpy(x_train, y_train, self.args.batch_size, shuffle=True)
        val_dataloader = Dataloader_from_numpy(x_val, y_val, self.args.batch_size, shuffle=False) 
        
        if self.task_now == 0:
            if self.args.base_train:
                # acil base_training set-up
                if self.args.separate_decay:
                    params = set_weight_decay(self.model, self.args.weight_decay)
                else:
                    params = model.parameters()    
                self.optimizer = set_optimizer(self.model, self.args, task_now=self.task_now)
                self.scheduler = lr_scheduler.OneCycleLR(optimizer=self.optimizer,
                                             steps_per_epoch=len(train_dataloader),
                                             epochs=self.epochs,
                                             max_lr=self.args.lr)
           
                if self.args.earlystop:
                    patience = self.args.patience
                else:
                    patience = 1000000
                early_stopping = EarlyStopping(path=self.ckpt_path, patience=patience, mode='min', verbose=False)                
                    
                for epoch in range(self.args.epochs):
                    epoch_loss_train, _,_,epoch_acc_train = self.train_epoch(train_dataloader, epoch=epoch)
                    epoch_loss_val, _,_,epoch_acc_val = self.cross_entropy_epoch_runforSDAL(val_dataloader, 
                                                                                    mode='val')
                    if self.args.lradj != 'TST':
                        adjust_learning_rate(self.optimizer, self.scheduler, epoch + 1, self.args)
                    if self.args.verbose:
                        super().epoch_loss_printer(epoch, epoch_acc_train, epoch_loss_train)
                        super().epoch_loss_printer(epoch, epoch_acc_val, epoch_loss_val)
                        
                    early_stopping(epoch_loss_val, self.model)
                    if early_stopping.early_stop:
                        if self.args.verbose:
                            print("Early stopping")
                        break
            else:# 不基础训练也保存pt
                torch.save(self.model.state_dict(), self.ckpt_path)       

            torch.cuda.empty_cache()
            if self.model.input_norm is not None:
                # 按照数据流顺序：先 norm，再 encoder
                self.combined_backbone = nn.Sequential(
                    self.model.input_norm,
                    self.model.encoder
                )
            else:
                self.combined_backbone = self.model.encoder
            self.acil = AnalyticSDAL(
                backbone_output=self.args.feature_dim,
                backbone=self.combined_backbone,
                buffer_size=self.args.buffer_size,
                gamma=self.args.gamma,
                lambda_0=self.args.lambda_0,
                lambda_1=self.args.lambda_1,
                device=self.args.device,
                dtype=torch.double,
                activation_func = torch.relu_,
            )
            self.acil.eval()
            for x, y in train_dataloader:
                x, y = x.to(self.args.device), y.to(self.args.device)
                if y.size == 1:
                    y.unsqueeze()
                self.acil.fit(x, y, increase_size=len(self.classes_in_task))
            self.acil.update()

        else:
            self.acil.eval()
            for x, y in train_dataloader:
                x, y = x.to(self.args.device), y.to(self.args.device)
                if y.size == 1:
                    y.unsqueeze()
                self.acil.fit(x, y, increase_size = len(self.classes_in_task))
            self.acil.update()
    
    def evaluate(self, task_stream, path=None):
        """评估增量学习任务，完全排除task0"""
        if self.task_now == 0:  # 基础训练完成后初始化
            self.num_tasks = task_stream.n_tasks
            # 初始化矩阵时排除task0，所以矩阵大小是 (num_tasks-1) x (num_tasks-1)
            self.Acc_tasks = {'valid': np.zeros((self.num_tasks, self.num_tasks)),
                              'test': np.zeros((self.num_tasks, self.num_tasks))}
        self.acil.eval()
        eval_modes = ['valid', 'test']
        
        for mode in eval_modes:
            if self.args.verbose:
                print('\n ======== Evaluate on {} set ========'.format(mode))
            for i in range(self.task_now + 1):
                # 获取评估数据 - 注意：task_stream.tasks的索引可能需要调整
                (x_eval, y_eval) = task_stream.tasks[i][1] if mode == 'valid' else task_stream.tasks[i][2]
                eval_dataloader_i = Dataloader_from_numpy(x_eval, y_eval, self.batch_size, shuffle=False)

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
        epoch_decorr_loss = 0 # 解相关损失
        batch_count = 0

        # 初始化解相关损失计算器（如果需要）
        decorr_criterion = None
        if self.args.Normdecorr:
            decorr_criterion = NormDecorrelationLoss(lambda_decorr=self.args.lambda_Normdecorr)

        self.acil.eval()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)

            if y.size == 1:
                y.unsqueeze()
            with torch.no_grad():
                outputs = self.acil(x)
                ce_loss = self.criterion(outputs, y)

                # 累加交叉熵损失
                epoch_ce_loss += ce_loss.item()

                # 计算解相关损失（如果需要）
                if decorr_criterion is not None:
                    
                    features = self.model.feature(x)
                    # features = self.model.encoder(x)
                    _, _, decorr_loss = decorr_criterion(features, outputs, ce_loss)
                    epoch_decorr_loss += decorr_loss.item()
                    # 验证模式下，总损失就是交叉熵损失
                    epoch_total_loss += ce_loss.item()
                else:
                    epoch_total_loss += ce_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()

               # 计算平均值
        avg_total_loss = epoch_total_loss / (batch_id+1) 
        avg_ce_loss = epoch_ce_loss / (batch_id+1)  if batch_count > 0 else 0.0
        avg_decorr_loss = epoch_decorr_loss / (batch_id+1)  if batch_count > 0 else 0.0
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        # 根据是否启用解相关损失返回不同的值
        if decorr_criterion is not None:
            # 返回4个值：总损失、CE损失、解相关损失、准确率
            return avg_total_loss, avg_ce_loss, avg_decorr_loss, epoch_acc
        else:
            # 返回2个值：总损失、准确率（这种情况下总损失=CE损失）
            return avg_total_loss, None, None, epoch_acc
    
    def cross_entropy_epoch_runforSDAL(self, dataloader, epoch=None, mode='train'):
        total = 0
        correct = 0
        epoch_total_loss = 0  # 总损失
        epoch_ce_loss = 0     # 交叉熵损失
        epoch_decorr_loss = 0 # 解相关损失
        batch_count = 0

        # 初始化解相关损失计算器（如果需要）
        decorr_criterion = None
        if self.args.Normdecorr:
            decorr_criterion = NormDecorrelationLoss(lambda_decorr=self.args.lambda_Normdecorr)

       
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

                # 计算解相关损失（如果需要）
                if decorr_criterion is not None:
                    features = self.model.encoder(x)
                    _, _, decorr_loss = decorr_criterion(features, outputs, ce_loss)
                    epoch_decorr_loss += decorr_loss.item()
                    # 验证模式下，总损失就是交叉熵损失
                    epoch_total_loss += ce_loss.item()
                else:
                    epoch_total_loss += ce_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()

        # 计算平均值
        avg_total_loss = epoch_total_loss / (batch_id+1) 
        avg_ce_loss = epoch_ce_loss / (batch_id+1)  if batch_count > 0 else 0.0
        avg_decorr_loss = epoch_decorr_loss / (batch_id+1)  if batch_count > 0 else 0.0
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        # 根据是否启用解相关损失返回不同的值
        if decorr_criterion is not None:
            # 返回4个值：总损失、CE损失、解相关损失、准确率
            return avg_total_loss, avg_ce_loss, avg_decorr_loss, epoch_acc
        else:
            # 返回2个值：总损失、准确率（这种情况下总损失=CE损失）
            return avg_total_loss, None, None, epoch_acc
   
    def train_epoch(self, dataloader, epoch):
        """在初始化阶段执行基础训练"""        
        total = 0
        correct = 0
        epoch_total_loss = 0.0  # 统一命名为total_loss
        epoch_ce_loss = 0.0      # 交叉熵损失
        epoch_decorr_loss = 0.0  # 解相关损失
        batch_count = 0

        # 初始化解相关损失计算器（如果需要）
        decorr_criterion = None
        if self.args.Normdecorr:
            decorr_criterion = NormDecorrelationLoss(lambda_decorr=self.args.lambda_Normdecorr)

        self.model.train()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)

            # 处理y维度
            if y.size == 1:
                y.unsqueeze()

            self.optimizer.zero_grad()
            outputs = self.model(x)

            if decorr_criterion is not None:
                # 获取特征（假设您的模型有encoder方法）
                features = self.model.feature(x)
                # features = self.model.encoder(x)
                ce_loss = self.criterion(outputs, y)
                total_loss, ce_loss_val, decorr_loss = decorr_criterion(features, outputs, ce_loss)

                # 反向传播
                total_loss.backward()
                self.optimizer_step(epoch)

                # 累加损失
                epoch_total_loss += total_loss.item()
                epoch_ce_loss += ce_loss_val.item()
                epoch_decorr_loss += decorr_loss.item()
            else:
                ce_loss = self.criterion(outputs, y)
                ce_loss.backward()
                self.optimizer_step(epoch)

                # 累加损失（这种情况下总损失就是CE损失）
                epoch_total_loss += ce_loss.item()
                epoch_ce_loss += ce_loss.item()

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
        
    def test_for_cf_matrix(self, dataloader):
        total = 0
        correct = 0
        epoch_loss = 0.0
        ce_loss = torch.nn.CrossEntropyLoss()
        
        # 使用ACIL进行评估
        self.acil.eval()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)
    
            if y.size == 1:
                y.unsqueeze()
    
            with torch.no_grad():
                outputs = self.acil(x)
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