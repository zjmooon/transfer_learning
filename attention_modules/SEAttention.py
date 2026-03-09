from torch import nn
import torch
from torchinfo import summary


# Squeeze-and-Excitation (SE) 注意力机制模块: 
# 对于输入的特征图进行全局平均池化，生成通道注意力权重，并通过点乘方式调整输入特征图的通道权重，从而增强重要特征的表达能力。
# 在分类和检测等任务中，SE注意力机制能够显著提升模型的性能，尤其是在处理复杂图像数据时。
class SEAttention(nn.Module):
    def __init__(self, channel=512, reduction=16):
        super(SEAttention, self).__init__()
        # 平均池化层
        self.avgpooling = nn.AdaptiveAvgPool2d(1)
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # 平均池化
        y = self.avgpooling(x).view(b, c)
        # 全连接层
        y = self.fc(y).view(b, c, 1, 1)
        # 注意力机制 (点乘)
        return x * y.expand_as(x)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    se_attention = SEAttention(channel=512, reduction=16).to(device)

    dummy_input = torch.randn(1, 512, 7, 7).to(device)  # 假设输入是一个批次大小为1，通道数为512，空间尺寸为7x7的张量
    output = se_attention(dummy_input)

    summary(se_attention, input_size=(1, 512, 7, 7))  # 打印模型结构和参数信息
