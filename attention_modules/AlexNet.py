import torch
import torch.nn as nn
from torchinfo import summary

class AlexNet(nn.Module):
    def __init__(self, num_classes=1000):
        super(AlexNet, self).__init__()
        # 特征提取层
        self.features = nn.Sequential(
            # 第一层：卷积 -> ReLU -> 最大池化
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # 第二层：卷积 -> ReLU -> 最大池化
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            # 第三层：卷积 -> ReLU
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # 第四层：卷积 -> ReLU
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            
            # 第五层：卷积 -> ReLU -> 最大池化
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        # 自适应平均池化，确保输出大小为 6x6，增强对输入尺寸的鲁棒性
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        # 全连接分类层
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        # 展平处理
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# 测试模型
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlexNet(num_classes=1000).to(device)
    
    # 模拟输入 (Batch Size=1, Channels=3, Height=224, Width=224)
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    output = model(dummy_input)

    summary(model, input_size=(1, 3, 224, 224))

    # print(dummy_input)
    # print(f"模型输出形状: {output.shape}") # 预期: [1, 1000]




""" 
ReLU：给网络加“非线性”，让模型能学更复杂的特征，同时缓解梯度消失、训练更快。
MaxPool2d：做空间下采样，缩小特征图尺寸、降低计算量，并保留响应最强的特征（具有一定平移不变性）。
Dropout：训练时随机“屏蔽”一部分神经元，防止过拟合、提升泛化能力。

为什么特征提取层每层后面都接 ReLU？
在 AlexNet 里，一般是这样的结构：Conv2d -> ReLU -> (Pool)。
非线性映射：卷积本质是线性运算，如果没有 ReLU，多层卷积叠加起来还是整体线性，模型表达能力有限。ReLU(x) = max(0, x) 把模型变成分段线性，能拟合复杂函数。
缓解梯度消失：相比 sigmoid / tanh，ReLU 在正区间梯度恒为 1，反向传播时梯度不容易衰减到 0，深层网络更好训练。
稀疏激活：负数直接变 0，很多神经元在某个输入上是“沉默”的，有一定正则化效果，也让特征更加突出。
所以特征提取里几乎每个卷积后面都会立马跟 ReLU，让这一层提的特征“非线性化”后再传给下一层。

MaxPool2d 的作用？
在 AlexNet 的特征提取部分，你会看到类似：
nn.MaxPool2d(kernel_size=3, stride=2) 之类。
主要作用：
下采样 / 降维：减小特征图的高、宽，降低后续层的计算量和参数数量。
保留最强响应：在每个局部窗口里只取最大值，相当于保留该区域里“最显著”的特征，弱响应被抑制。
一定的平移不变性：小范围的平移不会改变池化结果太多，使模型对目标的小位移不太敏感。

Dropout 的作用？
在 AlexNet 经典结构里，Dropout 一般用在 分类器（全连接层）部分，有些实现也会在特征层后端用：
防止过拟合：训练时以一定概率（如 0.5）把某些神经元输出置 0，强制网络不能过度依赖某几个特征组合。
类似集成效果：每个 mini-batch 实际上在训练一个“子网络”，很多子网络共享权重，相当于在做一种“模型集成”，提升泛化能力。
只在训练时生效：model.train() 时开启随机屏蔽；model.eval() 时会关闭 Dropout，使用全部神经元的期望输出 
"""