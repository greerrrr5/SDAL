# agents/SDAl_spectral.py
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
from utils.utils import save_pickle

CONFIG = {
    'BN': {
        'har': {
            'TFRE_False_CCR_False': 'RDAL_BN_Jun-29-19-00-17',
            'TFRE_False_CCR_True': 'SDAL_BN_Jun-29-16-16-10',
            'TFRE_True_CCR_False': 'RDAL_BN_Jun-29-22-27-41',
            'TFRE_True_CCR_True': 'SDAL_BN_Jun-26-14-08-33',
        },
        'uwave': {
            'TFRE_False_CCR_False': 'RDAL_BN_Jun-29-19-00-13',
            'TFRE_False_CCR_True': 'SDAL_BN_Jun-29-16-15-27',
            'TFRE_True_CCR_False': 'RDAL_BN_Jun-29-22-27-37',
            'TFRE_True_CCR_True': 'SDAL_BN_Jun-26-13-48-17',
        },
        'dailysports': {
            'TFRE_False_CCR_False': 'RDAL_BN_Jun-29-19-15-17',
            'TFRE_False_CCR_True': 'SDAL_BN_Jun-29-16-31-48',
            'TFRE_True_CCR_False': 'RDAL_BN_Jun-29-22-41-39',
            'TFRE_True_CCR_True': 'SDAL_BN_Jun-26-14-02-35',
        },
        'grabmyo': {
            'TFRE_False_CCR_False': 'RDAL_BN_Jun-29-19-12-44',
            'TFRE_False_CCR_True': 'SDAL_BN_Jun-29-16-32-06',
            'TFRE_True_CCR_False': 'RDAL_BN_Jun-29-22-41-29',
            'TFRE_True_CCR_True': 'SDAL_BN_Jun-26-22-46-15',
        },
        'wisdm': {
            'TFRE_False_CCR_False': 'RDAL_BN_Jun-29-19-22-36',
            'TFRE_False_CCR_True': 'SDAL_BN_Jun-29-16-41-51',
            'TFRE_True_CCR_False': 'RDAL_BN_Jun-29-22-46-19',
            'TFRE_True_CCR_True': 'SDAL_BN_Jun-26-14-23-13',
        },
    },
    'LN': {
        'har': {
            'TFRE_False_CCR_False': 'RDAL_LN_Jun-29-19-00-21',
            'TFRE_False_CCR_True': 'SDAL_LN_Jun-29-16-16-09',
            'TFRE_True_CCR_False': 'RDAL_LN_Jun-29-22-27-44',
            'TFRE_True_CCR_True': 'SDAL_LN_Jun-29-15-30-01',
        },
        'uwave': {
            'TFRE_False_CCR_False': 'RDAL_LN_Jun-29-19-00-15',
            'TFRE_False_CCR_True': 'SDAL_LN_Jun-29-16-16-06',
            'TFRE_True_CCR_False': 'RDAL_LN_Jun-29-22-27-38',
            'TFRE_True_CCR_True': 'SDAL_LN_Jun-26-13-55-48',
        },
        'dailysports': {
            'TFRE_False_CCR_False': 'RDAL_LN_Jun-29-19-16-23',
            'TFRE_False_CCR_True': 'SDAL_LN_Jun-29-16-32-18',
            'TFRE_True_CCR_False': 'RDAL_LN_Jun-29-22-42-10',
            'TFRE_True_CCR_True': 'SDAL_LN_Jun-26-14-05-12',
        },
        'grabmyo': {
            'TFRE_False_CCR_False': 'RDAL_LN_Jun-29-19-13-30',
            'TFRE_False_CCR_True': 'SDAL_LN_Jun-29-16-30-45',
            'TFRE_True_CCR_False': 'RDAL_LN_Jun-29-22-44-42',
            'TFRE_True_CCR_True': 'SDAL_LN_Jun-26-23-21-53',
        },
        'wisdm': {
            'TFRE_False_CCR_False': 'RDAL_LN_Jun-29-19-24-01',
            'TFRE_False_CCR_True': 'SDAL_LN_Jun-29-16-41-52',
            'TFRE_True_CCR_False': 'RDAL_LN_Jun-29-22-50-07',
            'TFRE_True_CCR_True': 'SDAL_LN_Jun-26-15-16-39',
        },
    }
}
class SDAL_spectralLearner(BaseLearner):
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
            
        # ToDO: Consider the case that class order can change!
        self.learned_classes = []  
        self.classes_in_task = []

        ############################ 根据实验配置自动寻找对应的权重加载路径 ############################
        bb_type = self.args.norm
        ds_name = self.args.data
            
        tfre_str = f"TFRE_{self.args.tfre}"
        ccr_str = f"CCR_{self.args.ccr}"
        cfg_key = f"{tfre_str}_{ccr_str}"
        
        # 获取基础目录与文件夹名称
        base_dir = '/data/liujiali/Documents/gitLib/TSCIL/result/tune_and_exp/'
        ds_dir_name = f"CNN_{ds_name}"

        folder_name = CONFIG[bb_type][ds_name][cfg_key]
        self.load_ckpt_path = os.path.join(base_dir, ds_dir_name, folder_name, f'ckpt_r{self.run_id}.pt')
            
        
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
            self.model.load_state_dict(torch.load(self.load_ckpt_path, map_location=self.args.device))
            torch.cuda.empty_cache()          
            if self.model.input_norm is not None:
                # 按照数据流顺序：先 norm，再 encoder
                self.combined_backbone = nn.Sequential(
                    self.model.input_norm,
                    self.model.encoder
                )
            else:
                self.combined_backbone = self.model.encoder
            self.rdal = AnalyticSDAL(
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
       
        self.rdal.eval()
        for x, y in train_dataloader:
            x, y = x.to(self.args.device), y.to(self.args.device)
            if y.size == 1:
                y.unsqueeze()
            self.rdal.fit(x, y, increase_size = len(self.classes_in_task))
        self.rdal.update()

        # ==================== 新增：提取并保存特征向量 & 谱特征 ====================
        self.extract_and_save_raw_features(train_dataloader)
        
    def extract_and_save_raw_features(self, dataloader):
        """抽取当前 Task 下训练集通过 combined_backbone 的特征向量并保存"""
        self.combined_backbone.eval()
        all_feats = []
        with torch.no_grad():
            for x, _ in dataloader:
                x = x.to(self.args.device)
                feats = self.combined_backbone(x)
                all_feats.append(feats.cpu().numpy())
                
        all_feats = np.concatenate(all_feats, axis=0) # [N, feature_dim]
        
        # 计算协方差特征值 (eigenvalues)
        cov_matrix = np.corrcoef(all_feats, rowvar=False)
        cov_matrix = np.nan_to_num(cov_matrix)
        eigenvalues = np.linalg.eigvalsh(cov_matrix)

        # 确保保存目录存在: <exp_path>/raw_features/
        save_dir = os.path.join(self.args.exp_path, 'raw_features')
        os.makedirs(save_dir, exist_ok=True)
        
        save_file = os.path.join(save_dir, f'run{self.run_id}task{self.task_now}.npz')
        np.savez(save_file, feat_backbone=all_feats, eigenvalues=eigenvalues)
        if self.args.verbose:
            print(f"--> Extracted features saved to: {save_file} (Shape: {all_feats.shape})")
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
    def train_epoch(self, dataloader, epoch):
        epoch_acc_train,epoch_loss_train, = self.cross_entropy_epoch_run(dataloader=dataloader,
                                                                          epoch=epoch,
                                                                          mode='train')
        return epoch_loss_train, epoch_acc_train