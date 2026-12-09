"""
EMNIST ByClass 训练脚本
模型: 784 -> ReLU(64) -> Softmax(62)
数据集: EMNIST ByClass (0-9 A-Z a-z = 62类)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import os

NUM_CLASSES = 62
BATCH_SIZE = 128
EPOCHS = 10
LR = 0.001
HIDDEN_DIM = 64
INPUT_DIM = 784

# EMNIST 方向修正: 旋转 -90° + 水平翻转
transform = transforms.Compose([
    transforms.Lambda(lambda img: transforms.functional.hflip(
        transforms.functional.rotate(img, -90))),
    transforms.ToTensor(),
])

class CharNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


def main():
    print("=" * 60)
    print("EMNIST ByClass CharNet Training")
    print(f"  784 -> ReLU({HIDDEN_DIM}) -> Softmax({NUM_CLASSES})")
    print("=" * 60)

    data_dir = os.path.join(os.path.dirname(__file__), 'emnist_data')

    # 下载 EMNIST ByClass
    print("\nLoading EMNIST ByClass dataset...")
    train_set = datasets.EMNIST(
        root=data_dir, split='byclass', train=True,
        download=True, transform=transform)
    test_set = datasets.EMNIST(
        root=data_dir, split='byclass', train=False,
        download=True, transform=transform)

    print(f"  Train: {len(train_set)}, Test: {len(test_set)}")
    print(f"  Classes: {len(train_set.classes)}")

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False)

    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CharNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Device: {device}")

    # 训练
    best_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        batches = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1

        # 评估
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)

        acc = correct / total
        avg_loss = total_loss / max(batches, 1)

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(),
                       os.path.join(os.path.dirname(__file__), 'model_data', 'emnist_weights.pth'))

        print(f"Epoch {epoch+1:2d}/{EPOCHS}: "
              f"loss={avg_loss:.4f}, acc={acc*100:.2f}%"
              f"{' *best' if acc==best_acc else ''}")

    print(f"\nFinal best accuracy: {best_acc*100:.2f}%")

    # 导出 numpy 权重
    model.load_state_dict(torch.load(
        os.path.join(os.path.dirname(__file__), 'model_data', 'emnist_weights.pth'),
        map_location='cpu'))
    state = model.state_dict()

    W1 = state['net.1.weight'].numpy().astype(np.float32)
    B1 = state['net.1.bias'].numpy().astype(np.float32)
    W2 = state['net.3.weight'].numpy().astype(np.float32)
    B2 = state['net.3.bias'].numpy().astype(np.float32)

    print(f"\nExported weights:")
    print(f"  W1: {W1.shape}, B1: {B1.shape}")
    print(f"  W2: {W2.shape}, B2: {B2.shape}")

    npz_path = os.path.join(os.path.dirname(__file__), 'model_data', 'emnist_weights.npz')
    np.savez(npz_path, W1=W1, B1=B1, W2=W2, B2=B2)
    print(f"\nSaved to: {npz_path}")
    print(f"Flash usage: {(W1.size+W2.size+B1.size+B2.size)*4:,} bytes")

    return best_acc


if __name__ == '__main__':
    main()
