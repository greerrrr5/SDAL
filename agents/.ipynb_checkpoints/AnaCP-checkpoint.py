# -*- coding: UTF-8 -*-
import torch
import torch.nn as nn
import numpy as np
from agents.base import BaseLearner
from models.anacp import AnaCP 
from utils.data import Dataloader_from_numpy
import os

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

        # 提取特征
        train_dataloader = Dataloader_from_numpy(x_train, y_train, self.args.batch_size, shuffle=False)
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

    def train_epoch(self, dataloader, epoch):
        return 0.0, 0.0