import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os

from generator import Generator
from discriminator import Discriminator
from dataset_loader import CTMRIDataset, transform

# ------------------------
# 1. 路径（绝对路径）
# ------------------------
base_dir = r"D:\CITY\word\archive (6)\Paired MRI (T1, T2) and CT Scans Dataset"
ct_dir = os.path.join(base_dir, "CT")
mri_dir = os.path.join(base_dir, "T1-MRI")

# ------------------------
# 2. 参数
# ------------------------
batch_size = 4
epochs = 10  # 测试流程先少跑
lr = 2e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------
# 3. 数据集
# ------------------------
dataset = CTMRIDataset(ct_dir, mri_dir, transform=transform)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

print(f"Dataset size: {len(dataset)} slices")

# ------------------------
# 4. 模型
# ------------------------
G = Generator().to(device)
D = Discriminator().to(device)

# ------------------------
# 5. 损失函数
# ------------------------
criterion_GAN = nn.BCEWithLogitsLoss()
criterion_L1 = nn.L1Loss()

# ------------------------
# 6. 优化器
# ------------------------
optimizer_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

# ------------------------
# 7. 创建输出目录
# ------------------------
os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# ------------------------
# 8. 训练循环
# ------------------------
for epoch in range(epochs):
    for i, (ct, t1) in enumerate(loader):

        ct = ct.to(device)
        t1 = t1.to(device)

        # ====== 训练 Discriminator ======
        optimizer_D.zero_grad()

        D_real = D(ct, t1)
        fake_t1 = G(ct)
        D_fake = D(ct, fake_t1.detach())

        # 动态生成 label
        real_label = torch.ones_like(D_real).to(device)
        fake_label = torch.zeros_like(D_fake).to(device)

        loss_D_real = criterion_GAN(D_real, real_label)
        loss_D_fake = criterion_GAN(D_fake, fake_label)

        loss_D = (loss_D_real + loss_D_fake) * 0.5
        loss_D.backward()
        optimizer_D.step()

        # ====== 训练 Generator ======
        optimizer_G.zero_grad()

        D_fake_for_G = D(ct, fake_t1)
        real_label_G = torch.ones_like(D_fake_for_G).to(device)

        loss_G_GAN = criterion_GAN(D_fake_for_G, real_label_G)
        loss_G_L1 = criterion_L1(fake_t1, t1) * 100

        loss_G = loss_G_GAN + loss_G_L1
        loss_G.backward()
        optimizer_G.step()

        if (i + 1) % 10 == 0:
            print(f"[Epoch {epoch+1}/{epochs}] "
                  f"Step {i+1}/{len(loader)} "
                  f"D Loss: {loss_D.item():.4f} "
                  f"G Loss: {loss_G.item():.4f}")

    # 保存每个 epoch 的生成结果
    fake_img = fake_t1 * 0.5 + 0.5
    real_img = t1 * 0.5 + 0.5

    save_image(fake_img, f"results/fake_epoch_{epoch+1}.png")
    save_image(real_img, f"results/real_epoch_{epoch+1}.png")

    print(f"Epoch {epoch+1} finished, images saved in 'results/'")

# ------------------------
# 9. 保存模型
# ------------------------
torch.save(G.state_dict(), "checkpoints/G.pth")
torch.save(D.state_dict(), "checkpoints/D.pth")

print("Training finished! Models saved in 'checkpoints/'")