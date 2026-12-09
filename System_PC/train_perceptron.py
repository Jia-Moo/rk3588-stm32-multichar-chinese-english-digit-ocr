"""
单层感知机训练脚本
模型结构: 784 输入 -> 10 输出 (softmax 分类器)
损失函数: 交叉熵
优化器: mini-batch SGD
"""

import numpy as np
import os
import sys

# 添加当前目录到路径以导入 mnist_loader
sys.path.insert(0, os.path.dirname(__file__))
from mnist_loader import load_mnist_flat


def softmax(logits):
    """稳定版 Softmax"""
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def cross_entropy_loss(probs, labels):
    """交叉熵损失"""
    N = len(labels)
    # 防止 log(0)
    probs = np.clip(probs, 1e-12, 1.0)
    log_probs = -np.log(probs[np.arange(N), labels])
    return np.mean(log_probs)


def accuracy(probs, labels):
    """计算准确率"""
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == labels)


class PerceptronModel:
    """单层感知机: y = softmax(x @ W.T + b)"""

    def __init__(self, input_dim=784, output_dim=10):
        # Xavier 初始化
        scale = np.sqrt(2.0 / (input_dim + output_dim))
        self.W = np.random.randn(output_dim, input_dim).astype(np.float32) * scale
        self.b = np.zeros(output_dim, dtype=np.float32)

        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, X):
        """前向传播
        X: (N, 784)
        返回: probs (N, 10) softmax 概率
        """
        logits = X @ self.W.T + self.b  # (N, 10)
        return softmax(logits)

    def train(self, X_train, y_train, X_test, y_test,
              epochs=50, lr=0.01, batch_size=128, verbose=True):
        """mini-batch SGD 训练"""
        N = len(X_train)
        indices = np.arange(N)

        train_losses = []
        test_accs = []

        for epoch in range(epochs):
            # 随机打乱
            np.random.shuffle(indices)

            total_loss = 0
            num_batches = 0

            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch_idx = indices[start:end]
                batch_X = X_train[batch_idx]  # (B, 784)
                batch_y = y_train[batch_idx]  # (B,)
                B = len(batch_y)

                # 前向
                probs = self.forward(batch_X)  # (B, 10)

                # 损失
                loss = cross_entropy_loss(probs, batch_y)
                total_loss += loss
                num_batches += 1

                # 反向传播（softmax + 交叉熵梯度）
                # dL/dlogit = probs - one_hot(y)
                d_logits = probs.copy()
                d_logits[np.arange(B), batch_y] -= 1.0
                d_logits /= B  # 取平均梯度

                # dL/dW = d_logits.T @ X
                dW = d_logits.T @ batch_X  # (10, 784)
                db = d_logits.sum(axis=0)  # (10,)

                # 更新
                self.W -= lr * dW
                self.b -= lr * db

            # 每个 epoch 后评估
            train_loss = total_loss / num_batches
            test_probs = self.forward(X_test)
            test_acc = accuracy(test_probs, y_test)

            train_losses.append(train_loss)
            test_accs.append(test_acc)

            if verbose and (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1:3d}/{epochs}: "
                      f"Train Loss = {train_loss:.4f}, "
                      f"Test Acc = {test_acc:.4f}")

        return train_losses, test_accs

    def evaluate(self, X, y):
        """评估模型"""
        probs = self.forward(X)
        acc = accuracy(probs, y)
        return acc

    def get_weights(self):
        """获取权重和偏置"""
        return self.W.copy(), self.b.copy()


def main():
    """训练入口"""
    print("=" * 60)
    print("单层感知机 (Perceptron) MNIST 训练")
    print("=" * 60)

    # 加载数据
    print("\n加载 MNIST 数据...")
    (X_train, y_train), (X_test, y_test) = load_mnist_flat()

    # 创建模型
    print("创建模型: 784 -> 10 (softmax)")
    model = PerceptronModel(input_dim=784, output_dim=10)

    # 统计参数数量
    total_params = model.W.size + model.b.size
    print(f"参数总量: {total_params} (W: {model.W.shape}, b: {model.b.shape})")

    # 训练
    print(f"\n开始训练 (50 epochs, lr=0.01, batch=128)...")
    train_losses, test_accs = model.train(
        X_train, y_train, X_test, y_test,
        epochs=50, lr=0.01, batch_size=128, verbose=True
    )

    # 最终评估
    final_acc = model.evaluate(X_test, y_test)
    print(f"\n最终测试准确率: {final_acc:.4f} ({final_acc*100:.2f}%)")

    # 保存训练好的权重
    W, b = model.get_weights()
    model_dir = os.path.join(os.path.dirname(__file__), 'model_data')
    os.makedirs(model_dir, exist_ok=True)
    np.savez(os.path.join(model_dir, 'perceptron_weights.npz'), W=W, b=b)
    print(f"权重已保存到 model_data/perceptron_weights.npz")

    return model, final_acc


if __name__ == '__main__':
    model, acc = main()
