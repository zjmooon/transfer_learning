import torch
import torch.nn as nn
from torchinfo import summary


def autopad(k, p=None):
    """YOLOv5 中的自动 padding 逻辑：默认为 kernel_size // 2"""
    # k 可以是 int 或元组
    if p is None:
        if isinstance(k, int):
            p = k // 2
        else:
            p = [x // 2 for x in k]
    return p


class Conv(nn.Module):
    """YOLOv5 中的标准卷积模块：Conv2d + BatchNorm + SiLU"""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False) 
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """YOLOv5 中的 Bottleneck：1x1 降维 -> 3x3 升维 + 残差"""

    def __init__(self, c1, c2, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_, c2, 3, 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3(nn.Module):
    """
    YOLOv5中的C3模块
    特点：将输入分成两个分支，一个直接连接到输出，另一个经过多个Bottleneck后再融合
    """
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):

        super().__init__()

        c_ = int(c2 * e)  # 中间通道数
        self.cv1 = Conv(c1, c_, 1, 1)  # 分支1：降维卷积
        self.cv2 = Conv(c1, c_, 1, 1)  # 分支2：降维卷积
        self.cv3 = Conv(2 * c_, c2, 1, 1)  # 融合卷积
        # 堆叠n个Bottleneck
        self.m = nn.Sequential(*[Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)])

    def forward(self, x):
        # 分支1：直接通过cv1
        # 分支2：通过cv2后再经过n个Bottleneck
        # 最后拼接两个分支，通过cv3融合
        return self.cv3(torch.cat((self.m(self.cv2(x)), self.cv1(x)), dim=1))


if __name__ == "__main__":

    x = torch.randn(2, 64, 64, 64)
    c3 = C3(64, 128, n=3)

    summary(c3, input_size=(2, 64, 64, 64))

    # 前向传播
    # output = c3(x)
    # print(f"输入形状: {x.shape}")
    # print(f"输出形状: {output.shape}")