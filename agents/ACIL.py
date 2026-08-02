# agents/ACIL.py
import torch
import torch.nn as nn
import numpy as np
from ray import tune
from sklearn.metrics import confusion_matrix
import seaborn as sn
import matplotlib.pyplot as plt
import pandas as pd
from agents.base import BaseLearner
from .analytic.ACIL import ACIL as AnalyticACIL
from .analytic.utils import set_weight_decay
from utils.data import Dataloader_from_numpy
from utils.utils import EarlyStopping, NormDecorrelationLoss
from utils.optimizer import set_optimizer, adjust_learning_rate
from torch.optim import lr_scheduler
from .analytic.AnalyticLinear import RecursiveLinear
import os,sys
from utils.utils import save_pickle

class ACILLearner(BaseLearner):
    def __init__(self, model, args):
        super().__init__(model, args)
        self.args=args
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(args.device, non_blocking=True)
        # 初始化 task 相关属性
        self.num_tasks = -1
        self.task_now = -1
        args.tsne = False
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
        if self.args.verbose:
            print('\n--> Task {}: {} classes in total'.format(self.task_now, len(self.learned_classes + self.classes_in_task)))
        # ##================== GPU 显存测量改造 ==================##
        if self.args.GPU and torch.cuda.is_available():
            # 进入新任务前彻底重置显存跟踪，抹平上一任务的残留缓存底噪
            torch.cuda.reset_peak_memory_stats(self.args.device)
        # ##======================================================##
            
    def learn_task(self, task):
        (x_train, y_train), (x_val, y_val), _ = task
        self.before_task(y_train)
        train_dataloader = Dataloader_from_numpy(x_train, y_train, self.args.batch_size, shuffle=True)
        val_dataloader = Dataloader_from_numpy(x_val, y_val, self.args.batch_size, shuffle=False) 
        
        if self.task_now == 0:
            # if self.args.base_train:
            # ACIL base_training set-up
            if self.args.separate_decay:
                params = set_weight_decay(self.model, self.args.weight_decay)
            else:
                params = self.model.parameters()
            if self.args.Adam:
                self.optimizer = set_optimizer(self.model, self.args, task_now=self.task_now)
                self.scheduler = lr_scheduler.OneCycleLR(optimizer=self.optimizer,
                                             steps_per_epoch=len(train_dataloader),
                                             epochs=self.epochs,
                                             max_lr=self.args.lr)
            else:
                self.optimizer = torch.optim.SGD(params, lr=self.args.lr, momentum=self.args.momentum,
                                          weight_decay=self.args.weight_decay,)
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=1e-6)
            if self.args.earlystop:
                patience = self.args.patience
            else:
                patience = 1000000
            early_stopping = EarlyStopping(path=self.ckpt_path, patience=patience, mode='min', verbose=False)
            #- GPU experiment 1 -#
            if self.args.GPU:
                self.start_gpu_timer()
            for epoch in range(self.args.epochs):
                epoch_loss_train, _,_,epoch_acc_train = self.train_epoch(train_dataloader, epoch=epoch)
                if not self.args.Adam:
                    self.scheduler.step()
                epoch_loss_val, _,_,epoch_acc_val = self.cross_entropy_epoch_runforval(val_dataloader, 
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
            #- GPU experiment 1 -#
            if self.args.GPU:
                self.stop_and_record_timer('base_backbone_time')
                # ##================== 显存测量补丁 1 ==================##
                if hasattr(self, 'record_current_task_peak_memory'):
                    self.record_current_task_peak_memory()
                # ##====================================================##
            # else:# 不基础训练也保存pt
            #     torch.save(self.model.state_dict(), self.ckpt_path)       
            self.model.load_state_dict(torch.load(self.ckpt_path, map_location=self.args.device))
            
            torch.cuda.empty_cache()
            if self.model.input_norm is not None:
                # 按照数据流顺序：先 norm，再 encoder
                self.combined_backbone = nn.Sequential(
                    self.model.input_norm,
                    self.model.encoder
                )
            else:
                self.combined_backbone = self.model.encoder
            self.ACIL = AnalyticACIL(
                backbone_output=self.args.feature_dim,
                backbone=self.combined_backbone,
                buffer_size=self.args.buffer_size,
                gamma = self.args.gamma,
                device=self.args.device,
                dtype=torch.double,
            )
            if self.args.GPU and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.args.device)
        #- GPU experiment 2 -#
        if self.args.GPU:
            self.start_gpu_timer()
        self.ACIL.eval()
        for x, y in train_dataloader:
            x, y = x.to(self.args.device), y.to(self.args.device)
            if y.size == 1:
                y.unsqueeze()
            self.ACIL.fit(x, y, increase_size=len(self.classes_in_task))
        self.ACIL.update()
        #- GPU experiment 2 -#
        if self.args.GPU:
            self.stop_and_record_timer(key=None, is_incremental=True)
            if hasattr(self, 'record_current_task_peak_memory'):
                self.record_current_task_peak_memory()
    def evaluate(self, task_stream, path=None):
        """评估增量学习任务，完全排除task0"""
        if self.task_now == 0:  # 基础训练完成后初始化
            self.num_tasks = task_stream.n_tasks
            self.Acc_tasks = {'valid': np.zeros((self.num_tasks, self.num_tasks)),
                              'test': np.zeros((self.num_tasks, self.num_tasks))}
        self.ACIL.eval()
        eval_modes = ['valid', 'test']
        
        for mode in eval_modes:
            #- GPU experiment 3 -#
            if mode == 'test' and self.args.GPU:
                self.start_gpu_timer()
                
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
            #- GPU experiment 3 -#
            if mode == 'test' and self.args.GPU:
                self.stop_and_record_timer(key=None, is_inference=True)
                
            # 打印精度矩阵
            if self.task_now + 1== self.num_tasks and self.args.verbose:
                with np.printoptions(suppress=True):
                    print('Accuracy matrix of all tasks:')
                    print(self.Acc_tasks[mode])
                if mode == 'test' and self.args.GPU:  # 确保只在全量测试完打包一次，规避 valid 的干扰
                    cost_data = {
                        'base_backbone_bp_time': self.base_backbone_time,
                        'task_0_base_analytic_time': self.incremental_update_times[0],
                        'avg_recursive_update_time_1_to_T': np.mean(self.incremental_update_times[1:]),
                        'avg_inference_time_per_eval_cycle': np.mean(self.inference_times),
                        'max_peak_gpu_memory_mb': np.max(self.peak_memories),
                        'full_fit_time_array': self.incremental_update_times
                    }
                    pkl_name = f'/cost_stats_r{self.run_id}.pkl' if not self.args.tune else f'/cost_stats_{os.getpid()}_r{self.run_id}.pkl'
                    save_path = self.args.exp_path + pkl_name
                    save_pickle(cost_data, save_path)

        # TSNE可视化
        if self.args.tsne and not self.args.tune:
            tsne_path = path + 't{}'.format(self.task_now)
            super().feature_space_tsne_visualization(task_stream, path=tsne_path)

    def cross_entropy_epoch_run(self, dataloader, epoch=None, mode='val'):
        total = 0
        correct = 0
        epoch_total_loss = 0  # 总损失]
        batch_count = 0
        
        self.ACIL.eval()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)

            if y.size == 1:
                y.unsqueeze()
            with torch.no_grad():
                outputs = self.ACIL(x)
                ce_loss = self.criterion(outputs, y)

                epoch_total_loss += ce_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()

               # 计算平均值
        avg_total_loss = epoch_total_loss / (batch_id+1) 
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        return avg_total_loss, None, None, epoch_acc
    def cross_entropy_epoch_runforval(self, dataloader, epoch=None, mode='train'):
        total = 0
        correct = 0
        epoch_total_loss = 0  # 总损失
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

                epoch_total_loss += ce_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()

        # 计算平均值
        avg_total_loss = epoch_total_loss / (batch_id+1) 
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        return avg_total_loss, None, None, epoch_acc
    # def train_epoch(self, dataloader, epoch):
    #     """在初始化阶段执行基础训练"""        
    #     total = 0
    #     correct = 0
    #     epoch_total_loss = 0.0  # 统一命名为total_loss
    #     batch_count = 0

    #     self.model.train()

    #     for batch_id, (x, y) in enumerate(dataloader):
    #         x, y = x.to(self.device), y.to(self.device)
    #         total += y.size(0)

    #         # 处理y维度
    #         if y.size == 1:
    #             y.unsqueeze()

    #         self.optimizer.zero_grad()
    #         outputs = self.model(x)
         
    #         ce_loss = self.criterion(outputs, y)
    #         ce_loss.backward()
    #         self.optimizer_step(epoch)

    #         # 累加损失（这种情况下总损失就是CE损失）
    #         epoch_total_loss += ce_loss.item()

    #         # 计算准确率
    #         prediction = torch.argmax(outputs, dim=1)
    #         batch_correct = prediction.eq(y).sum().item()
    #         correct += batch_correct

    #     # 计算平均值
    #     avg_total_loss = epoch_total_loss /  (batch_id+1)  if batch_count > 0 else 0.0
    #     epoch_acc = 100. * (correct / total) if total > 0 else 0.0

    #     return avg_total_loss, None, None,epoch_acc
    def train_epoch(self, dataloader, epoch):
        """在初始化阶段执行基础训练"""        
        total = 0
        correct = 0
        epoch_total_loss = 0.0  # 统一命名为total_loss
        epoch_ce_loss = 0.0      # 交叉熵损失
        epoch_decorr_loss = 0.0  # 解相关损失

        # 初始化解相关损失计算器（如果需要）
        decorr_criterion = None
        # if self.args.Normdecorr:
        #     decorr_criterion = NormDecorrelationLoss(lambda_decorr=self.args.lambda_Normdecorr)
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
        avg_total_loss = epoch_total_loss /  (batch_id+1) 
        avg_ce_loss = epoch_ce_loss /  (batch_id+1)  
        avg_decorr_loss = epoch_decorr_loss /  (batch_id+1) 
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0
        return avg_total_loss, None, None, epoch_acc
    def test_for_cf_matrix(self, dataloader):
        total = 0
        correct = 0
        epoch_loss = 0.0
        ce_loss = torch.nn.CrossEntropyLoss()
        
        # 使用ACIL进行评估
        self.ACIL.eval()

        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            total += y.size(0)
    
            if y.size == 1:
                y.unsqueeze()
    
            with torch.no_grad():
                outputs = self.ACIL(x)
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
