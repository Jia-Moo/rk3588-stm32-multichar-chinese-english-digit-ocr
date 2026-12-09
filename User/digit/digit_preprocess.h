/**
 * @file    digit_preprocess.h
 * @brief   手写数字识别 — 28×28 图像预处理
 * @note    将 140×140 画布处理为 MNIST 格式的 28×28 float 归一化输入
 *          处理流程: 外接矩形 -> 20×20 等比缩放 -> 居中28×28 -> float [0,1] 归一化
 */

#ifndef __DIGIT_PREPROCESS_H
#define __DIGIT_PREPROCESS_H

#include "stm32f10x.h"
#include "digit_canvas.h"

/* ========== 预处理常量 ========== */

/** MNIST 输入尺寸 */
#define MNIST_SIZE          28

/** 等比缩放目标尺寸 (保持宽高比缩放到此尺寸内) */
#define SCALE_TARGET_SIZE   20

/* ========== 预处理诊断信息 ========== */

/**
 * @brief 预处理诊断信息结构体
 * @note  可传 NULL 跳过诊断信息收集
 */
typedef struct {
    uint8_t  success;           /**< 1=成功, 0=画布为空 */
    uint16_t bbox_x;            /**< 外接矩形左上角 X (画布坐标) */
    uint16_t bbox_y;            /**< 外接矩形左上角 Y (画布坐标) */
    uint16_t bbox_w;            /**< 外接矩形宽度 */
    uint16_t bbox_h;            /**< 外接矩形高度 */
    uint16_t scaled_w;          /**< 等比缩放后的宽度 */
    uint16_t scaled_h;          /**< 等比缩放后的高度 */
    uint16_t offset_x;          /**< 居中偏移 X (在28×28中) */
    uint16_t offset_y;          /**< 居中偏移 Y (在28×28中) */
} digit_preprocess_info_t;

/* ========== API 函数 ========== */

/**
 * @brief  将 140×140 画布预处理为 28×28 float 归一化输入
 * @param  canvas: 140×140 uint8_t 画布 (行优先)
 * @param  input_float: 输出 28×28 float 数组 (调用者预分配 784 个元素)
 * @param  info: 输出预处理诊断信息 (可传 NULL)
 * @retval 0: 成功
 * @retval -1: 画布为空 (全零，无法处理)
 * @note   input_float 需调用者预分配 MNIST_INPUT_DIM * sizeof(float) 内存
 *         处理步骤:
 *           1. 查找外接矩形 (bounding box)
 *           2. 裁剪并等比缩放到 20×20 (双线性插值)
 *           3. 居中放入 28×28 中心
 *           4. 归一化到 float [0, 1]
 */
int8_t digit_preprocess(const uint8_t canvas[CANVAS_SIZE][CANVAS_SIZE],
                        float *input_float,
                        digit_preprocess_info_t *info);

#endif /* __DIGIT_PREPROCESS_H */
