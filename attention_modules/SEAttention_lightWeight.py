from torch import nn
import torch
from torchinfo import summary

""" 
轻量化注意力机制模块:
1. 混合池化(Mixed Pooling): 拼接平均池化和最大池化，捕捉不同类型的特征信息，增强模型的表达能力。
2. 1D卷积(深度可分离卷积): 替代全连接层，减少卷积计算量和参数量，同时保持对通道间关系的建模能力。(MobiileNet系列常用)
3. 动态阈值Scale(避免过度抑制次要特征）
"""
# Squeeze-and-Excitation (SE) 注意力机制模块: 
# 对于输入的特征图进行全局平均池化，生成通道注意力权重，并通过点乘方式调整输入特征图的通道权重，从而增强重要特征的表达能力。
# 在分类和检测等任务中，SE注意力机制能够显著提升模型的性能，尤其是在处理复杂图像数据时。
class SEAttention_lightWeight(nn.Module):

    def __init__(self, channel=512, reduction=16):
        super(SEAttention_lightWeight, self).__init__()
        self.channel = channel
        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1) # x -> (b, c, 1, 1)
        # 全局最大池化
        self.global_max_pool = nn.AdaptiveMaxPool2d(1) # x -> (b, c, 1, 1)

        # 混合池化后的通道数是原来的两倍
        mixed_channels = channel * 2

        # 1D卷积替代全连接层，减少参数量，每个卷积核只关注一个通道的特征，压缩通道数
        self.excitation = nn.Sequential(
            # 通道间不进行交互，保持通道独立性
            nn.Conv2d(
                in_channels = mixed_channels, 
                out_channels = mixed_channels, 
                kernel_size = 1, 
                groups = mixed_channels, # 深度可分离卷积，每个卷积核只处理一个通道，极大减少参数量
                bias = False
            ),
            nn.Hardswish(inplace=True), # 轻量化激活函数

            # 1*1卷积: 实现通道间交互，完成压缩
            nn.Conv2d(
                in_channels = mixed_channels,
                out_channels = channel // reduction, # 压缩通道数，减少计算量
                kernel_size = 1,
                bias = False
            ),
            nn.Hardswish(inplace=True),

            # 1*1卷积: 恢复通道数
            nn.Conv2d(
                in_channels = channel // reduction,
                out_channels = channel,
                kernel_size = 1,
                bias = False
            ),
            nn.Sigmoid() # 输出通道注意力权重
        )
        
        # 动态阈值，避免过度抑制次要特征，初始值为0.2，可以通过训练学习到最优的阈值
        self.theta = nn.Parameter(torch.tensor(0.2), requires_grad = True)


    def forward(self, x):

        # 混合池化Sequeeze阶段
        avg_pool = self.global_avg_pool(x) # (b, c, 1, 1)
        max_pool = self.global_max_pool(x) # (b, c, 1, 1)
        # 拼接平均池化和最大池化的结果，得到混合池化特征，捕捉不同类型的特征信息
        mixed_pool = torch.cat([avg_pool, max_pool], dim=1) # (b, 2c, 1, 1) 
        
        # 深度可分离卷积Excitation阶段
        y = self.excitation(mixed_pool) # (b, c, 1, 1) -> 注意力权重
        
        # 动态阈值调整，避免过度抑制次要特征
        theta_clamped = torch.clamp(self.theta, 0.1, 0.5) # 将theta限制在0.1, 0.5之间
        scale = y + theta_clamped * (1 - y) # 通过动态调整权重，增强重要特征的表达能力，同时保留次要特征的信息
        
        return x * scale

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    se_attention = SEAttention_lightWeight(channel=512, reduction=16).to(device)

    dummy_input = torch.randn(1, 512, 7, 7).to(device)  # 假设输入是一个批次大小为1，通道数为512，空间尺寸为7x7的张量
    output = se_attention(dummy_input)

    summary(se_attention, input_size=(1, 512, 7, 7))  # 打印模型结构和参数信息
