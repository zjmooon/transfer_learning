import torch
import torch.nn as nn
import math
from torchinfo import summary

class ECA(nn.Module):

    def __init__(self, c1, gamma=2, b=1):

        super().__init__()

        k = int(abs((math.log2(c1) + b) / gamma))
        k = k if k % 2 else k + 1  # 保证k是奇数

        # 全局平均池化：将空间维度压缩为1x1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 1D卷积捕获通道间局部依赖
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=k,
            padding=(k-1) // 2,  # 保持通道数不变
            bias=False
        )

        # sigmoid激活函数得到注意力权重
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        # [B, C, 1, 1]
        y = self.avg_pool(x)

        # [B, 1, C]
        y = y.squeeze(-1).transpose(-1, -2)

        y = self.conv(y)

        # [B, C, 1, 1]
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)

        # 特征图与权重逐通道相乘
        return x * y.expand_as(x)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eca = ECA(c1=512, gamma=2, b=1).to(device)

    dummy_input = torch.randn(1, 512, 7, 7).to(device)  # 假设输入是一个批次大小为1，通道数为512，空间尺寸为7x7的张量
    output = eca(dummy_input)

    summary(eca, input_size=(1, 512, 7, 7))  # 打印模型结构和参数信息