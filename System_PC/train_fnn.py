"""
两层全连接神经网络 (FNN) 训练脚本
模型结构: 784 -> ReLU(64) -> Softmax(10)
损失函数: 交叉熵
优化器: Adam
"""

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from mnist_loader import load_mnist_flat


def softmax(logits):
    """稳定版 Softmax"""
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def relu(x):
    """ReLU 激活函数"""
    return np.maximum(0.0, x)


def relu_derivative(x):
    """ReLU 导数"""
    return (x > 0).astype(np.float32)


def accuracy(probs, labels):
    """计算准确率"""
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == labels)


class AdamOptimizer:
    """Adam 优化器（简化版，用于单层参数）"""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def update(self, param, grad):
        """更新参数"""
        if self.m is None:
            self.m = np.zeros_like(param)
            self.v = np.zeros_like(param)

        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad * grad

        # 偏差修正
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)

        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class FNNModel:
    """两层 FNN: 784 -> ReLU(64) -> Softmax(10)"""

    def __init__(self, input_dim=784, hidden_dim=64, output_dim=10):
        # He 初始化（适合 ReLU）
        self.W1 = np.random.randn(hidden_dim, input_dim).astype(np.float32) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)

        # Xavier 初始化（适合 softmax）
        scale = np.sqrt(2.0 / (hidden_dim + output_dim))
        self.W2 = np.random.randn(output_dim, hidden_dim).astype(np.float32) * scale
        self.b2 = np.zeros(output_dim, dtype=np.float32)

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

    def forward(self, X, training=True):
        """前向传播

        参数:
            X: (N, 784) 输入
            training: 训练模式（未使用 dropout，留作扩展）

        返回:
            probs: (N, 10) softmax 概率
        """
        # 第一层
        self.z1 = X @ self.W1.T + self.b1   # (N, 64)
        self.a1 = relu(self.z1)               # (N, 64) ReLU

        # 第二层
        self.z2 = self.a1 @ self.W2.T + self.b2  # (N, 10)
        probs = softmax(self.z2)                 # (N, 10)

        return probs

    def backward(self, X, y):
        """反向传播，计算梯度

        参数:
            X: (N, 784) 输入
            y: (N,) 标签

        返回:
            grads: 包含所有参数梯度的元组
        """
        B = len(y)

        # 计算 softmax 输出层的前向（复用 self.probs）
        probs = self.forward(X)

        # dL/dz2 = probs - one_hot(y)
        d_z2 = probs.copy()
        d_z2[np.arange(B), y] -= 1.0
        d_z2 /= B

        # Layer 2 梯度
        d_W2 = d_z2.T @ self.a1        # (10, 64)
        d_b2 = d_z2.sum(axis=0)         # (10,)

        # dL/da1 = d_z2 @ W2
        d_a1 = d_z2 @ self.W2           # (N, 64)

        # ReLU 反向
        d_z1 = d_a1 * relu_derivative(self.z1)  # (N, 64)

        # Layer 1 梯度
        d_W1 = d_z1.T @ X               # (64, 784)
        d_b1 = d_z1.sum(axis=0)          # (64,)

        return d_W1, d_b1, d_W2, d_b2

    def train(self, X_train, y_train, X_test, y_test,
              epochs=30, lr=0.001, batch_size=128, verbose=True):
        """Adam 训练 FNN"""
        N = len(X_train)
        indices = np.arange(N)

        # 为每层创建独立的 Adam 优化器
        adam_W1 = AdamOptimizer(lr=lr)
        adam_b1 = AdamOptimizer(lr=lr)
        adam_W2 = AdamOptimizer(lr=lr)
        adam_b2 = AdamOptimizer(lr=lr)

        test_accs = []

        for epoch in range(epochs):
            np.random.shuffle(indices)
            total_loss = 0
            num_batches = 0

            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch_idx = indices[start:end]
                batch_X = X_train[batch_idx]
                batch_y = y_train[batch_idx]
                B = len(batch_y)

                # 前向
                probs = self.forward(batch_X)

                # 损失
                probs_clip = np.clip(probs, 1e-12, 1.0)
                log_probs = -np.log(probs_clip[np.arange(B), batch_y])
                loss = np.mean(log_probs)
                total_loss += loss
                num_batches += 1

                # 反向传播
                d_W1, d_b1, d_W2, d_b2 = self.backward(batch_X, batch_y)

                # Adam 更新
                self.W1 = adam_W1.update(self.W1, d_W1)
                self.b1 = adam_b1.update(self.b1, d_b1)
                self.W2 = adam_W2.update(self.W2, d_W2)
                self.b2 = adam_b2.update(self.b2, d_b2)

            # 评估
            test_probs = self.forward(X_test)
            test_acc = accuracy(test_probs, y_test)
            test_accs.append(test_acc)

            if verbose:
                avg_loss = total_loss / num_batches
                print(f"Epoch {epoch+1:3d}/{epochs}: "
                      f"Loss = {avg_loss:.4f}, "
                      f"Test Acc = {test_acc:.4f}")

        return test_accs

    def evaluate(self, X, y):
        """评估"""
        probs = self.forward(X)
        return accuracy(probs, y)

    def get_weights(self):
        """获取所有权重和偏置"""
        return (self.W1.copy(), self.b1.copy(),
                self.W2.copy(), self.b2.copy())


def main():
    """训练入口"""
    print("=" * 60)
    print("两层 FNN (784->64->10) MNIST 训练")
    print("=" * 60)

    # 加载数据
    print("\n加载 MNIST 数据...")
    (X_train, y_train), (X_test, y_test) = load_mnist_flat()

    # 创建模型
    print("创建模型: 784 -> ReLU(64) -> Softmax(10)")
    model = FNNModel(input_dim=784, hidden_dim=64, output_dim=10)

    # 统计参数
    total = (model.W1.size + model.b1.size +
             model.W2.size + model.b2.size)
    print(f"参数总量: {total}")
    print(f"  W1: {model.W1.shape}, b1: {model.b1.shape}")
    print(f"  W2: {model.W2.shape}, b2: {model.b2.shape}")

    # 训练
    print(f"\n开始训练 (30 epochs, lr=0.001, batch=128, Adam)...")
    test_accs = model.train(
        X_train, y_train, X_test, y_test,
        epochs=30, lr=0.001, batch_size=128, verbose=True
    )

    # 最终评估
    final_acc = model.evaluate(X_test, y_test)
    print(f"\n最终测试准确率: {final_acc:.4f} ({final_acc*100:.2f}%)")

    # 保存权重
    W1, b1, W2, b2 = model.get_weights()
    model_dir = os.path.join(os.path.dirname(__file__), 'model_data')
    os.makedirs(model_dir, exist_ok=True)
    np.savez(os.path.join(model_dir, 'fnn_weights.npz'),
             W1=W1, b1=b1, W2=W2, b2=b2)
    print(f"权重已保存到 model_data/fnn_weights.npz")

    return model, final_acc


if __name__ == '__main__':
    model, acc = main()
