import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import os
import random

from generator import Generator
from discriminator import Discriminator
from dataset_loader import CTMRIDataset, transform

# =====================================================
# 1. 路径
# =====================================================
base_dir = r"D:\CITY\word\archive (6)\Paired MRI (T1, T2) and CT Scans Dataset"
ct_dir = os.path.join(base_dir, "CT")
mri_dir = os.path.join(base_dir, "T1-MRI")

# =====================================================
# 2. 参数
# =====================================================
batch_size = 1
epochs = 25
lr = 2e-4
lambda_L1 = 100

device = torch.device("cpu")
print("device:", device)

# =====================================================
# 3. 数据集
# =====================================================
dataset = CTMRIDataset(ct_dir, mri_dir, transform=transform)

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

print(f"Dataset size: {len(dataset)} slices")

# =====================================================
# 4. 模型
# =====================================================
G = Generator().to(device)
D = Discriminator().to(device)

# =====================================================
# 5. Loss
# =====================================================
criterion_GAN = nn.BCEWithLogitsLoss()
criterion_L1 = nn.L1Loss()

# =====================================================
# 6. Optimizer
# =====================================================
optimizer_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

# =====================================================
# 7. 输出目录
# =====================================================
os.makedirs("results_25epoch", exist_ok=True)
os.makedirs("checkpoints_25epoch", exist_ok=True)

# =====================================================
# 8. ⭐ 改动重点：随机可视化样本
# =====================================================
def get_random_sample(dataset, n=4):
    idxs = random.sample(range(len(dataset)), n)
    cts, reals = [], []

    for i in idxs:
        ct, real = dataset[i]
        cts.append(ct)
        reals.append(real)

    return torch.stack(cts), torch.stack(reals)

# =====================================================
# 9. best model
# =====================================================
best_loss = 999999

# =====================================================
# 10. Training
# =====================================================
for epoch in range(epochs):

    G.train()
    D.train()

    total_G_loss = 0
    total_D_loss = 0

    # ⭐ 每个 epoch 重新抽一组 CT 用于可视化（关键修改点）
    fixed_ct, fixed_real = get_random_sample(dataset, n=1)

    fixed_ct = fixed_ct.to(device)
    fixed_real = fixed_real.to(device)

    for i, (ct, t1) in enumerate(loader):

        ct = ct.to(device)
        t1 = t1.to(device)

        # =========================
        # Train D
        # =========================
        optimizer_D.zero_grad()

        fake_t1 = G(ct)

        D_real = D(ct, t1)
        D_fake = D(ct, fake_t1.detach())

        real_label = torch.ones_like(D_real).to(device)
        fake_label = torch.zeros_like(D_fake).to(device)

        loss_D = (
            criterion_GAN(D_real, real_label) +
            criterion_GAN(D_fake, fake_label)
        ) * 0.5

        loss_D.backward()
        optimizer_D.step()

        # =========================
        # Train G
        # =========================
        optimizer_G.zero_grad()

        D_fake_for_G = D(ct, fake_t1)

        loss_G_GAN = criterion_GAN(
            D_fake_for_G,
            torch.ones_like(D_fake_for_G).to(device)
        )

        loss_G_L1 = criterion_L1(fake_t1, t1) * lambda_L1

        loss_G = loss_G_GAN + loss_G_L1

        loss_G.backward()
        optimizer_G.step()

        total_G_loss += loss_G.item()
        total_D_loss += loss_D.item()

        if (i + 1) % 20 == 0:
            print(
                f"[Epoch {epoch+1}/{epochs}] "
                f"Step {i+1}/{len(loader)} "
                f"D Loss: {loss_D.item():.4f} "
                f"G Loss: {loss_G.item():.4f}"
            )

    # =====================================================
    # Epoch Summary
    # =====================================================
    avg_G = total_G_loss / len(loader)
    avg_D = total_D_loss / len(loader)

    print("\n====================================")
    print(f"Epoch {epoch+1} Finished")
    print(f"Average G Loss: {avg_G:.4f}")
    print(f"Average D Loss: {avg_D:.4f}")
    print("====================================\n")

    # =====================================================
    # best model
    # =====================================================
    if avg_G < best_loss:
        best_loss = avg_G
        torch.save(G.state_dict(), "checkpoints_25epoch/G_best.pth")
        print("Best model updated!\n")

    # =====================================================
    # ⭐ 可视化（已改成随机CT）
    # =====================================================
    G.eval()

    with torch.no_grad():

        fake_fixed = G(fixed_ct)

        ct_img = fixed_ct * 0.5 + 0.5
        fake_img = fake_fixed * 0.5 + 0.5
        real_img = fixed_real * 0.5 + 0.5

        comparison = torch.cat(
            [ct_img, fake_img, real_img],
            dim=3
        )

        save_image(
            comparison,
            f"results_25epoch/epoch_{epoch+1}.png"
        )

    print(f"Saved: results_25epoch/epoch_{epoch+1}.png\n")

# =====================================================
# 11. 保存最终模型
# =====================================================
torch.save(G.state_dict(), "checkpoints_25epoch/G_final.pth")
torch.save(D.state_dict(), "checkpoints_25epoch/D_final.pth")

print("Training Finished!")