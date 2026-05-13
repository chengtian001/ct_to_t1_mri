import torch
from generator import Generator

# 创建模型
model = Generator()

# 模拟输入 batch
x = torch.randn(1, 1, 256, 256)  # batch_size=1, 1通道, 256x256

# 前向传播
y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)