# -*- coding: UTF-8 -*-
import torch
import torch.nn as nn
import numpy as np
from agents.base import BaseLearner
from models.anacp import AnaCP 
from utils.optimizer import set_optimizer, adjust_learning_rate
from torch.optim import lr_scheduler
from utils.utils import EarlyStopping, NormDecorrelationLoss
from utils.data import Dataloader_from_numpy
import os
from utils.utils import save_pickle

class AnaCPLearner(BaseLearner):
    def __init__(self, model, args):
        super(AnaCPLearner, self).__init__(model, args)
        self.device = torch.device(args.device)
        
        if hasattr(self.model, 'input_norm') and self.model.input_norm is not None:
            self.combined_backbone = nn.Sequential(
                self.model.input_norm,
                self.model.encoder
            )
        else:
            self.combined_backbone = self.model.encoder
            
        self.ana_engine = AnaCP(
            D=args.ana_d,
            reg=args.ana_reg,
            num_heads=args.ana_heads,
            seed=args.seed,
            device=self.device,
            samples_per_class=args.ana_samples,
            shared_cov=args.shared_cov
        )
        self.all_learned_labels = []
    def learn_task(self, task, task_stream):
        (x_train, y_train), (x_val, y_val), _ = task
        self.before_task(y_train)
        # ##================== GPU 显存测量改造 ==================##
        if self.args.GPU and torch.cuda.is_available():
            # 进入新任务前彻底重置显存跟踪，抹平上一任务的残留缓存底噪
            torch.cuda.reset_peak_memory_stats(self.args.device)
        # ##======================================================##
    
        if self.task_now == 0:
            self.num_tasks = task_stream.n_tasks
            self.Acc_tasks = {'valid': np.zeros((self.num_tasks, self.num_tasks)),
                              'test': np.zeros((self.num_tasks, self.num_tasks))}
            print(f"[DEBUG] Initialized Acc_tasks matrix for {self.num_tasks} tasks")

        # 【新增逻辑】维护原始标签的顺序
        current_unique = np.unique(y_train)
        for label in current_unique:
            if label not in self.all_learned_labels:
                self.all_learned_labels.append(label)
        train_dataloader = Dataloader_from_numpy(x_train, y_train, self.args.batch_size, shuffle=False)
        val_dataloader = Dataloader_from_numpy(x_val, y_val, self.args.batch_size, shuffle=False) 
        if self.task_now == 0:
            ##################base_training###################
            params = self.model.parameters()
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
            #- GPU experiment 1 -#
            if self.args.GPU:
                self.start_gpu_timer()    
            for epoch in range(self.args.epochs):
                epoch_loss_train, _,_,epoch_acc_train = self.train_epoch(train_dataloader, epoch=epoch)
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
            self.model.load_state_dict(torch.load(self.ckpt_path, map_location=self.args.device))
                        
        ##################feature_extraction###################
        if self.args.GPU and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.args.device)
        #- GPU experiment 2 -#
        if self.args.GPU:
            self.start_gpu_timer()
        all_features, all_labels = [], []
        self.model.eval()
        with torch.no_grad():
            for inputs, labels in train_dataloader:
                inputs = inputs.to(self.device)
                feat = self.combined_backbone(inputs)
                all_features.append(feat.view(feat.size(0), -1).cpu().numpy())
                all_labels.append(labels.numpy())
        X = np.concatenate(all_features, axis=0)
        Y = np.concatenate(all_labels, axis=0)
        # 执行更新
        
        self.ana_engine.update(X, Y)
        #- GPU experiment 2 -#
        if self.args.GPU:
            self.stop_and_record_timer(key=None, is_incremental=True)
            if hasattr(self, 'record_current_task_peak_memory'):
                self.record_current_task_peak_memory()
        print(f"DEBUG: AnaCP Classes Learned so far: {self.all_learned_labels}")

        # 保存并结束
        os.makedirs(os.path.dirname(self.ckpt_path), exist_ok=True)
        torch.save(self.model.state_dict(), self.ckpt_path)

    @torch.no_grad()
    def cross_entropy_epoch_run(self, dataloader, epoch=None, mode='train'):
        total = 0
        correct = 0
        self.model.eval() 
        
        label_map = np.array(self.all_learned_labels)
        
        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            
            feat = self.combined_backbone(x)
            feat_np = feat.view(feat.size(0), -1).cpu().numpy()
            
            preds_idx = self.ana_engine.predict(feat_np)
            
            final_preds = label_map[preds_idx]
            
            total += y.size(0)
            correct += (final_preds == y.cpu().numpy()).sum()

        acc = 100. * (correct / total) if total > 0 else 0.0
        return 0.0, acc

    @torch.no_grad()
    def test_for_cf_matrix(self, dataloader):
        total = 0
        correct = 0
        self.model.eval()
        label_map = np.array(self.all_learned_labels)
        
        for batch_id, (x, y) in enumerate(dataloader):
            x, y = x.to(self.device), y.to(self.device)
            
            feat = self.combined_backbone(x)
            feat_np = feat.view(feat.size(0), -1).cpu().numpy()
            preds_idx = self.ana_engine.predict(feat_np)
            
            final_preds = label_map[preds_idx]
            
            self.y_pred_cf.extend(final_preds.tolist())
            self.y_true_cf.extend(y.cpu().numpy().tolist())
            
            total += y.size(0)
            correct += (final_preds == y.cpu().numpy()).sum()

        acc = 100. * (correct / total)
        return 0.0, acc

    # def train_epoch(self, dataloader, epoch):
    #     return 0.0, 0.0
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
        avg_total_loss = epoch_total_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        avg_ce_loss = epoch_ce_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        avg_decorr_loss = epoch_decorr_loss /  (batch_id+1)  if batch_count > 0 else 0.0
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        return avg_total_loss, None, None,epoch_acc
    def cross_entropy_epoch_runforval(self, dataloader, epoch=None, mode='train'):
        total = 0
        correct = 0
        epoch_total_loss = 0  # 总损失
        epoch_ce_loss = 0     # 交叉熵损失
        epoch_decorr_loss = 0 # 解相关损失
        batch_count = 0

        # 初始化解相关损失计算器（如果需要）
        decorr_criterion = None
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
                epoch_total_loss += ce_loss.item()

            # 计算准确率
            prediction = torch.argmax(outputs, dim=1)
            correct += prediction.eq(y).sum().item()

        # 计算平均值
        avg_total_loss = epoch_total_loss / (batch_id+1) 
        avg_ce_loss = epoch_ce_loss / (batch_id+1)  if batch_count > 0 else 0.0
        avg_decorr_loss = epoch_decorr_loss / (batch_id+1)  if batch_count > 0 else 0.0
        epoch_acc = 100. * (correct / total) if total > 0 else 0.0

        return avg_total_loss, None, None, epoch_acc