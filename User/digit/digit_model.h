/**
 * @file    digit_model.h
 * @brief   手写字符识别 — 模型定义与推理结果结构体
 * @note    支持 MNIST(10类) + EMNIST(62类)
 */

#ifndef __DIGIT_MODEL_H
#define __DIGIT_MODEL_H

#include "stm32f10x.h"

/* ========== 常量定义 ========== */

/** 最大类别数 (EMNIST 62 类: 0-9 A-Z a-z) */
#define MAX_CLASSES        62

/** Top-K 显示数量 */
#define TOP_K              3

/** 28×28 MNIST/EMNIST 输入维度 */
#define MNIST_INPUT_DIM    784

/* ========== 模型类型枚举 ========== */

typedef enum {
    MODEL_FNN        = 0,   /**< MNIST FNN: 784 -> ReLU(64) -> Softmax(10) */
    MODEL_EMNIST     = 1,   /**< EMNIST FNN: 784 -> ReLU(64) -> Softmax(62) */
    MODEL_COUNT      = 2
} digit_model_type_t;

/* ========== 推理结果结构体 ========== */

typedef struct {
    /** 预测类别编号 (0~61: 0-9,A-Z,a-z) */
    uint8_t  predicted_label;

    /** Top-K 类别编号 (降序) */
    uint8_t  top_digits[TOP_K];

    /** Top-K 置信度 (0.0~1.0) */
    float    top_confidences[TOP_K];

    /** 所有类别得分 (softmax 归一化, 前 NUM 有效) */
    float    all_scores[MAX_CLASSES];

    /** 推理耗时 (微秒) */
    uint32_t inference_time_us;

    /** 使用的模型类型 */
    digit_model_type_t model_type;
} digit_inference_result_t;

/* ========== 工具函数 ========== */

/**
 * @brief 类别编号 -> 可显示字符映射
 * @note  0-9→'0'-'9', 10-35→'A'-'Z', 36-61→'a'-'z'
 */
static char class_to_label(uint8_t idx)
{
    if (idx <= 9)      return '0' + idx;
    if (idx <= 35)     return 'A' + (idx - 10);
    if (idx <= 61)     return 'a' + (idx - 36);
    return '?';
}

/**
 * @brief 获取模型名称
 */
static const char *digit_model_name(digit_model_type_t type)
{
    switch (type) {
        case MODEL_FNN:        return "FNN";
        case MODEL_EMNIST:     return "EMNIST";
        default:               return "Unknown";
    }
}

/**
 * @brief 获取当前模型的输出类别数
 */
static uint8_t model_num_classes(digit_model_type_t type)
{
    if (type == MODEL_EMNIST) return 62;
    return 10;  /* FNN is 10-class */
}

#endif /* __DIGIT_MODEL_H */
