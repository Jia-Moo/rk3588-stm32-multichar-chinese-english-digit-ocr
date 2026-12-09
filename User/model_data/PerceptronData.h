/**
 * @file    PerceptronData.h
 * @brief   单层感知机模型权重数据
 * @note    由 export_weights.py 自动生成于 2026-06-07 15:30:12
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
