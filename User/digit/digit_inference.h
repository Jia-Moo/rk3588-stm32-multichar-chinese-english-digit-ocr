/**
 * @file    digit_inference.h
 * @brief   字符识别推理引擎 — MNIST(10类) + EMNIST(62类)
 */

#ifndef __DIGIT_INFERENCE_H
#define __DIGIT_INFERENCE_H

#include "stm32f10x.h"
#include "digit_model.h"

/* ========== API ========== */

void digit_inference_fnn(const float *input,
                         digit_inference_result_t *result);

void digit_inference_emnist(const float *input,
                            digit_inference_result_t *result);

void digit_inference_run(const float *input,
                         digit_model_type_t model_type,
                         digit_inference_result_t *result);

/**
 * @brief  Softmax 归一化 (可变维度)
 * @param  scores: 输入/输出数组
 * @param  n: 类别数 (10 或 62)
 */
void digit_softmax(float *scores, uint8_t n);

void digit_relu(float *x, uint16_t len);

#endif
