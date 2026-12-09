"""
MNIST 数据集加载器
支持 IDX 格式的手动解析，仅依赖 numpy 和 gzip
"""

import numpy as np
import gzip
import struct
import os
import urllib.request

# MNIST 数据集下载地址
MNIST_URLS = {
    'train_images': 'https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz',
    'train_labels': 'https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz',
    'test_images':  'https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz',
    'test_labels':  'https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz',
}

DATA_DIR = os.path.join(os.path.dirname(__file__), 'mnist_data')


def _ensure_data_dir():
    """确保数据目录存在"""
    os.makedirs(DATA_DIR, exist_ok=True)


def _download_mnist():
    """下载 MNIST 数据集（如果不存在）"""
    _ensure_data_dir()
    for name, url in MNIST_URLS.items():
        filename = os.path.join(DATA_DIR, os.path.basename(url))
        if not os.path.exists(filename):
            print(f"下载 {name} ...")
            urllib.request.urlretrieve(url, filename)
            print(f"  完成: {filename}")


def _read_idx_images(filepath):
    """读取 IDX 格式的图像文件

    IDX 文件格式:
    - 4 bytes: magic number (0x00000803)
    - 4 bytes: number of images
    - 4 bytes: number of rows
    - 4 bytes: number of cols
    - 剩余: 图像数据 (每个像素 1 byte)
    """
    with gzip.open(filepath, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        if magic != 0x803:
            raise ValueError(f"无效的图像文件 magic number: {hex(magic)}")
        buf = f.read(rows * cols * num)
        data = np.frombuffer(buf, dtype=np.uint8)
        return data.reshape(num, rows, cols)


def _read_idx_labels(filepath):
    """读取 IDX 格式的标签文件

    IDX 文件格式:
    - 4 bytes: magic number (0x00000801)
    - 4 bytes: number of items
    - 剩余: 标签数据 (每个标签 1 byte)
    """
    with gzip.open(filepath, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        if magic != 0x801:
            raise ValueError(f"无效的标签文件 magic number: {hex(magic)}")
        buf = f.read(num)
        return np.frombuffer(buf, dtype=np.uint8)


def load_mnist(normalize=True):
    """加载 MNIST 数据集

    参数:
        normalize: 是否归一化到 [0, 1]

    返回:
        (X_train, y_train), (X_test, y_test)
        X_train: (60000, 28, 28) 或 (60000, 784) 取决于后续处理
        y_train: (60000,) 标签 0~9
    """
    _download_mnist()

    # 读取训练集
    train_images = _read_idx_images(
        os.path.join(DATA_DIR, 'train-images-idx3-ubyte.gz'))
    train_labels = _read_idx_labels(
        os.path.join(DATA_DIR, 'train-labels-idx1-ubyte.gz'))

    # 读取测试集
    test_images = _read_idx_images(
        os.path.join(DATA_DIR, 't10k-images-idx3-ubyte.gz'))
    test_labels = _read_idx_labels(
        os.path.join(DATA_DIR, 't10k-labels-idx1-ubyte.gz'))

    if normalize:
        train_images = train_images.astype(np.float32) / 255.0
        test_images = test_images.astype(np.float32) / 255.0

    print(f"训练集: {train_images.shape}, 标签: {train_labels.shape}")
    print(f"测试集: {test_images.shape}, 标签: {test_labels.shape}")

    return (train_images, train_labels), (test_images, test_labels)


def load_mnist_flat():
    """加载 MNIST 并展平为 (N, 784)"""
    (X_train, y_train), (X_test, y_test) = load_mnist(normalize=True)
    X_train = X_train.reshape(-1, 784)
    X_test = X_test.reshape(-1, 784)
    return (X_train, y_train), (X_test, y_test)


if __name__ == '__main__':
    # 测试数据加载
    (X_train, y_train), (X_test, y_test) = load_mnist()
    print(f"训练集形状: {X_train.shape}, 标签形状: {y_train.shape}")
    print(f"测试集形状: {X_test.shape}, 标签形状: {y_test.shape}")
    print(f"训练集标签分布: {np.bincount(y_train)}")
    print(f"测试集标签分布: {np.bincount(y_test)}")
