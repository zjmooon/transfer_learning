import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary


class CBAM(nn.Module):


    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):

        super(CBAM, self).__init__()

        #通道注意力模块
        # 全局平均池化分支
        self.channel_avg_pool = nn.AdaptiveAvgPool2d(1)  # [batch, channels, 1, 1]
        # 全局最大池化分支
        self.channel_max_pool = nn.AdaptiveMaxPool2d(1)  # [batch, channels, 1, 1]

        # 共享MLP
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1, bias=False)
        )

        # 空间注意力模块
        self.spatial_conv = nn.Conv2d(
            in_channels=2,  # 输入为2个通道
            out_channels=1,  # 输出1个通道
            kernel_size=kernel_size,
            padding=kernel_size // 2,  # 保持输出空间尺寸与输入一致
            bias=False
        )

        self.spatial_sigmoid = nn.Sigmoid()  # 将输出压缩到0~1之间，作为空间权重

    def forward(self, x):

        # 通道注意力计算
        avg_pool = self.channel_avg_pool(x)  # [B, C, 1, 1]
        max_pool = self.channel_max_pool(x)  # [B, C, 1, 1]

        # MLP学习通道权重
        avg_out = self.channel_mlp(avg_pool)  # [B, C, 1, 1]
        max_out = self.channel_mlp(max_pool)  # [B, C, 1, 1]

        # 相加后通过sigmoid得到通道注意力权重，在0-1之间
        channel_att = F.sigmoid(avg_out + max_out)  # [B, C, 1, 1]

        # 特征图与通道权重逐通道相乘
        x = x * channel_att  # [B, C, H, W]

        # 空间注意力计算
        avg_pool_spatial = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        max_pool_spatial, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]

        # 拼接两个池化
        spatial_input = torch.cat([avg_pool_spatial, max_pool_spatial], dim=1)  # [B, 2, H, W]

        # 通过卷积和sigmoid得到空间注意力权重
        spatial_att = self.spatial_sigmoid(self.spatial_conv(spatial_input))  # [B, 1, H, W]

        # 特征图与空间权重逐元素相乘
        x = x * spatial_att  # [B, C, H, W]

        return x
    
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cbam = CBAM(in_channels=512, reduction_ratio=16, kernel_size=7).to(device)

    dummy_input = torch.randn(1, 512, 7, 7).to(device)  # 假设输入是一个批次大小为1，通道数为512，空间尺寸为7x7的张量
    output = cbam(dummy_input)
    
    summary(cbam, input_size=(1, 512, 7, 7))  # 打印模型结构和参数信息