# -*- coding: UTF-8 -*-
import torch.nn as nn
from models.classifier import SingleHead, CosineLinear, SplitCosineLinear
from utils.setup_elements import input_size_match, n_classes_per_task, get_num_classes
from models.encoders import CNNEncoder, TSTEncoder
from models.utils import TransposedInstanceNorm1d
from models.acil_models.__init__ import load_backbone
import torch.nn.functional as F

class DynamicResNetWithAdapter(nn.Module):
    def __init__(self, resnet_backbone, target_size):
        super().__init__()
        self.resnet = resnet_backbone
        self.target_size = target_size
        
        # 不立即创建通道适配器，在第一次forward时创建
        self.channel_adapter = None
    
    def forward(self, x, pooling = False):
        # x: [batch, channels, length] - 1D时间序列
        batch_size, channels, length = x.shape
        
        # 如果是第一次调用，创建通道适配器
        if self.channel_adapter is None:
            self.channel_adapter = nn.Conv2d(channels, 3, kernel_size=1).to(x.device)
        
        # 1. 调整长度
        x = F.adaptive_avg_pool1d(x, self.target_size)  # [batch, channels, target_size]
        
        # 2. 扩展为2D并调整通道
        x_2d = x.unsqueeze(2)  # [batch, channels, 1, target_size]
        x_2d = self.channel_adapter(x_2d)  # [batch, 3, 1, target_size]
        
        # 3. 扩展高度维度
        x_2d = x_2d.repeat(1, 1, self.target_size, 1)  # [batch, 3, target_size, target_size]
        
        # 4. 通过ResNet
        return self.resnet(x_2d)

        
class SingleHeadModel(nn.Module):
    def __init__(self, encoder, head, input_channels, feature_dims, n_layers, seq_len, n_base_nodes, norm, input_norm, dropout):
        super(SingleHeadModel, self).__init__()

        if input_norm == 'LN':
            self.input_norm = nn.LayerNorm(input_channels, elementwise_affine=False)  # Without learnable transform
        elif input_norm == 'IN':
            self.input_norm = TransposedInstanceNorm1d(input_channels, affine=False)  # Not perform well on GrabMyo
        else:
            self.input_norm = None

        if encoder == 'CNN':
            self.encoder = CNNEncoder(input_channels, feature_dims, norm=norm, dropout=dropout, depth=n_layers)

        elif encoder == 'TST':
            self.encoder = TSTEncoder(input_channels, seq_len, n_layers=n_layers, d_model=feature_dims,
                                      d_ff=2 * feature_dims, norm=norm, attn_dropout=dropout, dropout=dropout,
                                      res_attention=True, pe='sincos')
        elif encoder.startswith('resnet'):
            backbone, input_size, self.actual_feature_dims = load_backbone(
                    name=encoder,  # 如 'resnet18', 'resnet50'等
                    pretrain=False,
                )
            self.encoder = DynamicResNetWithAdapter(backbone, input_size)
            # 更新特征维度为ResNet实际输出的维度
            feature_dims = self.actual_feature_dims
            self.input_norm = None
        else:
            raise ValueError("Backbone must be CNN or TST")

        if head == 'Linear':
            self.head = SingleHead(in_features=feature_dims, out_features=n_base_nodes)
        elif head in ['CosineLinear', 'SplitCosineLinear']:
            self.head = CosineLinear(in_features=feature_dims, out_features=n_base_nodes)
        else:
            raise ValueError("Wrong head type")
        self.head_type = head

    def feature_map(self, x):
        """
        Return the feature map produced by encoder, (N, D, L)
        """
        if self.input_norm:
            x = self.input_norm(x)
        feature_map = self.encoder(x, pooling=False)
        return feature_map

    def feature(self, x):
        """
        Return the feature vector after GAP, (N, D)
        """
        if self.input_norm:
            x = self.input_norm(x)
        feature = self.encoder(x, pooling=True)
        return feature

    def forward(self, x):        
        if self.input_norm:
            x = self.input_norm(x)
        x = self.encoder(x)
        x = self.head(x)
        return x

    def update_head(self, n_new, task_now=None):
        if self.head_type == 'SplitCosineLinear':
            assert task_now is not None
            assert task_now > 0
            if task_now == 1:
                in_features, out_features = self.head.in_features, self.head.out_features
                new_head = SplitCosineLinear(in_features, out_features, n_new)
                new_head.fc1.weight.data = self.head.weight.data
                new_head.sigma.data = self.head.sigma.data
                self.head = new_head
            else:
                in_features = self.head.in_features
                out_features1 = self.head.fc1.out_features
                out_features2 = self.head.fc2.out_features
                new_head = SplitCosineLinear(in_features, out_features1 + out_features2, n_new)
                new_head.fc1.weight.data[:out_features1] = self.head.fc1.weight.data
                new_head.fc1.weight.data[out_features1:] = self.head.fc2.weight.data
                new_head.sigma.data = self.head.sigma.data
                self.head = new_head
        else:
            self.head.increase_neurons(n_new)

# # 简化的时间序列到图像适配器
# class SimpleTimeSeriesToImageAdapter(nn.Module):
#     def __init__(self, input_channels, target_size=224):
#         super(SimpleTimeSeriesToImageAdapter, self).__init__()
#         self.target_size = target_size
        
#         # 直接创建3通道输出
#         self.adapter = nn.Sequential(
#             # 调整长度到目标尺寸
#             nn.AdaptiveAvgPool1d(target_size),
#             # 将多通道转换为3通道
#             nn.Conv1d(input_channels, 3, kernel_size=1),
#             # 扩展为2D
#             self.ExpandTo2D(target_size)
#         )
    
#     def forward(self, x):
#         # x: [batch, channels, length]
#         return self.adapter(x)
    
#     class ExpandTo2D(nn.Module):
#         def __init__(self, size):
#             super().__init__()
#             self.size = size
            
#         def forward(self, x):
#             # x: [batch, 3, length]
#             batch_size, channels, length = x.shape
            
#             # 确保通道数是3
#             assert channels == 3, f"Expected 3 channels, got {channels}"
            
#             # 创建2D图像: [batch, 3, height, width]
#             x_2d = x.unsqueeze(2)  # [batch, 3, 1, length]
            
#             # 使用插值调整到目标尺寸
#             if length != self.size:
#                 x_2d = F.interpolate(x_2d, size=(self.size, self.size), mode='bilinear', align_corners=False)
#             else:
#                 x_2d = x_2d.repeat(1, 1, self.size, 1)  # [batch, 3, height, length]
                
#             return x_2d


# # 1D到2D扩展模块
# class ExpandTo2D(nn.Module):
#     def __init__(self, size):
#         super().__init__()
#         self.size = size
        
#     def forward(self, x):
#         # x: [batch, channels, length]
#         batch_size, channels, length = x.shape
        
#         # 创建2D图像: [batch, channels, height, width]
#         # 方法1: 通过重复创建高度维度
#         x_2d = x.unsqueeze(2)  # [batch, channels, 1, length]
#         x_2d = x_2d.repeat(1, 1, self.size, 1)  # [batch, channels, height, length]
        
#         # 如果长度不等于目标尺寸，进行调整
#         if length != self.size:
#             x_2d = F.interpolate(x_2d, size=(self.size, self.size), mode='bilinear', align_corners=False)
        
#         return x_2d
# def setup_model(args):
#     Model = SingleHeadModel
#     data = args.data
#     n_offline_base_nodes = get_num_classes(args)

#     return Model(encoder=args.encoder,
#                  head=args.head,
#                  input_channels=input_size_match[data][1],
#                  feature_dims=args.feature_dim,
#                  n_layers=args.n_layers,
#                  seq_len=input_size_match[data][0],
#                  n_base_nodes=n_offline_base_nodes if args.agent == 'Offline' else n_classes_per_task[data],
#                  norm=args.norm,
#                  input_norm=args.input_norm,
#                  dropout=args.dropout,
#                  ).to(args.device)

def setup_model(args):
    Model = SingleHeadModel
    data = args.data
    n_offline_base_nodes = get_num_classes(args)
    if args.agent == 'Offline':
        n_nodes = n_offline_base_nodes
    elif args.agent == 'ACIL':
        # 对于ACIL，使用基类数量或默认值
        if args.Kphase:
            n_nodes = args.n_base_classes
        else:
            # 如果没有提供基类数量，使用原来的逻辑
            n_nodes = n_classes_per_task[data]
            print(f"[WARNING] Using default n_classes_per_task for ACIL: {n_nodes}")
    else:
        # 其他增量学习算法使用原来的逻辑
        n_nodes = n_classes_per_task[data]
    return Model(encoder=args.encoder,
                 head=args.head,
                 input_channels=input_size_match[data][1],
                 feature_dims=args.feature_dim,
                 n_layers=args.n_layers,
                 seq_len=input_size_match[data][0],
                 n_base_nodes=n_nodes,
                 norm=args.norm,
                 input_norm=args.input_norm,
                 dropout=args.dropout,
                ).to(args.device)
