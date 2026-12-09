"""
权重导出工具
将训练好的 numpy 权重导出为 C 语言 const float 数组
生成 PerceptronData.c/h 和 FNN_Data.c/h
"""

import numpy as np
import os
import sys
from datetime import datetime


def _float_to_c_str(val):
    """将单个 float 转为 C 语言字面量，保留 6 位小数"""
    return f"{val:.6f}f"


def _format_array(arr, name, indent=0):
    """将 numpy 数组格式化为 C 语言数组字符串

    参数:
        arr: numpy 数组
        name: 变量名
        indent: 缩进空格数

    返回:
        格式化后的 C 代码字符串
    """
    prefix = " " * indent
    flat = arr.flatten()

    lines = []
    # 如果是二维数组
    if arr.ndim == 2:
        lines.append(f"{prefix}/* {arr.shape[0]} x {arr.shape[1]} */")
    else:
        lines.append(f"{prefix}/* {len(arr)} */")

    # 每行最多 8 个值
    vals_per_line = 8
    for i in range(0, len(flat), vals_per_line):
        chunk = flat[i:i + vals_per_line]
        vals_str = ", ".join(_float_to_c_str(v) for v in chunk)
        if i + vals_per_line < len(flat):
            vals_str += ","
        lines.append(f"{prefix}{vals_str}")

    return "\n".join(lines)


def export_perceptron(weights_path, output_dir):
    """导出感知机权重到 PerceptronData.c/h

    参数:
        weights_path: .npz 文件路径
        output_dir: 输出目录（ST的 User/model_data/）
    """
    data = np.load(weights_path)
    W = data['W']  # (10, 784)
    b = data['b']  # (10,)

    os.makedirs(output_dir, exist_ok=True)

    # 生成头文件
    header = f"""/**
 * @file    PerceptronData.h
 * @brief   单层感知机模型权重数据
 * @note    由 export_weights.py 自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
 *          模型结构: 784 -> 10 (softmax)
 *          权重放置在 Flash 常量区 (.rodata)
 */

#ifndef __PERCEPTRON_DATA_H
#define __PERCEPTRON_DATA_H

#include "stm32f10x.h"

/** 输入维度: 28x28 = 784 */
#define PERCEPTRON_INPUT_DIM   784

/** 输出维度: 数字 0~9 = 10 */
#define PERCEPTRON_OUTPUT_DIM  10

/** 权重矩阵 W[10][784]，行优先，存储在 Flash 中 */
extern const float perceptron_weight[PERCEPTRON_OUTPUT_DIM][PERCEPTRON_INPUT_DIM];

/** 偏置向量 b[10]，存储在 Flash 中 */
extern const float perceptron_bias[PERCEPTRON_OUTPUT_DIM];

#endif /* __PERCEPTRON_DATA_H */
"""

    # 生成源文件
    source = f"""/**
 * @file    PerceptronData.c
 * @brief   单层感知机模型权重数据
 * @note    由 export_weights.py 自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
 *          权重放置在 Flash 常量区 (.rodata)，不占用 SRAM
 */

#include "PerceptronData.h"

/**
 * @brief 感知机权重矩阵 W[10][784]
 * @note  行优先: weight[i][j] 表示第 i 个输出对第 j 个输入的权重
 *        const 确保编译器将其放入 .rodata (Flash) 段
 */
const float perceptron_weight[PERCEPTRON_OUTPUT_DIM][PERCEPTRON_INPUT_DIM] = {{
{_format_array(W, 'perceptron_weight', 4)}
}};

/**
 * @brief 感知机偏置向量 b[10]
 */
const float perceptron_bias[PERCEPTRON_OUTPUT_DIM] = {{
{_format_array(b, 'perceptron_bias', 4)}
}};
"""

    # 写入文件
    h_path = os.path.join(output_dir, 'PerceptronData.h')
    c_path = os.path.join(output_dir, 'PerceptronData.c')

    with open(h_path, 'w', encoding='utf-8') as f:
        f.write(header)
    print(f"已生成: {h_path}")

    with open(c_path, 'w', encoding='utf-8') as f:
        f.write(source)
    print(f"已生成: {c_path}")

    # 验证
    print(f"  权重 W: {W.shape}, 值范围 [{W.min():.6f}, {W.max():.6f}]")
    print(f"  偏置 b: {b.shape}, 值范围 [{b.min():.6f}, {b.max():.6f}]")


def export_fnn(weights_path, output_dir):
    """导出 FNN 权重到 FNN_Data.c/h

    参数:
        weights_path: .npz 文件路径
        output_dir: 输出目录
    """
    data = np.load(weights_path)
    W1 = data['W1']  # (64, 784)
    b1 = data['b1']  # (64,)
    W2 = data['W2']  # (10, 64)
    b2 = data['b2']  # (10,)

    os.makedirs(output_dir, exist_ok=True)

    # 生成头文件
    header = f"""/**
 * @file    FNN_Data.h
 * @brief   两层全连接网络 (FNN) 模型权重数据
 * @note    由 export_weights.py 自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
 *          模型结构: 784 -> ReLU(64) -> Softmax(10)
 *          权重放置在 Flash 常量区 (.rodata)
 */

#ifndef __FNN_DATA_H
#define __FNN_DATA_H

#include "stm32f10x.h"

/** 输入维度 */
#define FNN_INPUT_DIM    784

/** 隐藏层维度 */
#define FNN_HIDDEN_DIM   64

/** 输出维度 */
#define FNN_OUTPUT_DIM   10

/** Layer1 权重 W1[64][784] */
extern const float fnn_weight1[FNN_HIDDEN_DIM][FNN_INPUT_DIM];

/** Layer1 偏置 b1[64] */
extern const float fnn_bias1[FNN_HIDDEN_DIM];

/** Layer2 权重 W2[10][64] */
extern const float fnn_weight2[FNN_OUTPUT_DIM][FNN_HIDDEN_DIM];

/** Layer2 偏置 b2[10] */
extern const float fnn_bias2[FNN_OUTPUT_DIM];

#endif /* __FNN_DATA_H */
"""

    # 生成源文件
    source = f"""/**
 * @file    FNN_Data.c
 * @brief   两层全连接网络 (FNN) 模型权重数据
 * @note    由 export_weights.py 自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
 *          所有权重为 const，编译器将其放入 Flash (.rodata)，不占用 SRAM
 *          Flash 占用: W1=200704B + b1=256B + W2=2560B + b2=40B = ~199KB
 */

#include "FNN_Data.h"

/**
 * @brief 第一层权重 W1[64][784]
 */
const float fnn_weight1[FNN_HIDDEN_DIM][FNN_INPUT_DIM] = {{
{_format_array(W1, 'fnn_weight1', 4)}
}};

/**
 * @brief 第一层偏置 b1[64]
 */
const float fnn_bias1[FNN_HIDDEN_DIM] = {{
{_format_array(b1, 'fnn_bias1', 4)}
}};

/**
 * @brief 第二层权重 W2[10][64]
 */
const float fnn_weight2[FNN_OUTPUT_DIM][FNN_HIDDEN_DIM] = {{
{_format_array(W2, 'fnn_weight2', 4)}
}};

/**
 * @brief 第二层偏置 b2[10]
 */
const float fnn_bias2[FNN_OUTPUT_DIM] = {{
{_format_array(b2, 'fnn_bias2', 4)}
}};
"""

    h_path = os.path.join(output_dir, 'FNN_Data.h')
    c_path = os.path.join(output_dir, 'FNN_Data.c')

    with open(h_path, 'w', encoding='utf-8') as f:
        f.write(header)
    print(f"已生成: {h_path}")

    with open(c_path, 'w', encoding='utf-8') as f:
        f.write(source)
    print(f"已生成: {c_path}")

    print(f"  权重 W1: {W1.shape}")
    print(f"  偏置 b1: {b1.shape}")
    print(f"  权重 W2: {W2.shape}")
    print(f"  偏置 b2: {b2.shape}")
    print(f"  Flash 占用: {W1.size*4 + b1.size*4 + W2.size*4 + b2.size*4} bytes")


def main():
    """导出主函数"""
    print("=" * 60)
    print("MNIST 模型权重 -> C 数组导出工具")
    print("=" * 60)

    # 找到权重文件
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'model_data')

    perceptron_npz = os.path.join(model_dir, 'perceptron_weights.npz')
    fnn_npz = os.path.join(model_dir, 'fnn_weights.npz')

    # 输出到 STM32 工程的 User/model_data/ 目录
    stm32_model_dir = os.path.join(
        os.path.dirname(script_dir), 'User', 'model_data')

    # 导出感知机
    if os.path.exists(perceptron_npz):
        print(f"\n[1/2] 导出感知机权重...")
        export_perceptron(perceptron_npz, stm32_model_dir)
    else:
        print(f"\n[警告] 未找到感知机权重文件: {perceptron_npz}")
        print("  请先运行 train_perceptron.py 训练模型")

    # 导出 FNN
    if os.path.exists(fnn_npz):
        print(f"\n[2/2] 导出 FNN 权重...")
        export_fnn(fnn_npz, stm32_model_dir)
    else:
        print(f"\n[警告] 未找到 FNN 权重文件: {fnn_npz}")
        print("  请先运行 train_fnn.py 训练模型")

    print(f"\n导出完成！请将生成的文件拷贝到 STM32 工程:")
    print(f"  {stm32_model_dir}")
    print(f"\n并在 Keil 工程中将 .c 文件添加到编译列表。")


if __name__ == '__main__':
    main()
