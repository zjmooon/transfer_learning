import torch
import torch.nn as nn
from torchvision import models

# 1. 定义模型结构 (必须与保存权重时的结构完全一致)
model = models.mobilenet_v3_small(weights=None) 
num_ftrs = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(num_ftrs, 2)

# 2. 加载 .pth 权重
weights_path = 'Models/ant_bee_model_mobilenet_small_finetuned.pth'
model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
model.eval() # 切换到评估模式

# 示例输入：batch size 为 1 的 3 通道 224x224 图像
# 注意：TensorRT 推理时使用的 batch size 必须与此处定义的 shapes 兼容
dummy_input = torch.randn(1, 3, 224, 224, requires_grad=True) 

# 定义模型的输入和输出名称
input_names = [ "input_image" ]
output_names = [ "output_scores" ]

# 导出 ONNX 模型
onnx_path = 'Models/mobilenet_small_model.onnx'
torch.onnx.export(model,
                  dummy_input,
                  onnx_path,
                  export_params=True,  # 导出训练的权重参数
                  opset_version=17,    # ONNX 算子集版本，推荐使用最新稳定版
                  do_constant_folding=True, # 执行常量折叠优化
                  input_names=input_names,
                  output_names=output_names)
                  # 动态轴配置 (如果想使用不同的 batch size)
                #   dynamic_axes={'input_image' : {0 : 'batch_size'},
                #                 'output_scores' : {0 : 'batch_size'}})

print(f"ONNX model saved to {onnx_path}")