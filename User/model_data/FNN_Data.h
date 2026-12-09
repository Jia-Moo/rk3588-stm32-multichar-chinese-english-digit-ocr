/**
 * @file    FNN_Data.h
 * @brief   两层全连接网络 (FNN) 模型权重数据
 * @note    由 export_weights.py 自动生成于 2026-06-07 15:30:12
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
