/**
 * @file    digit_inference.c
 * @brief   字符识别推理引擎实现 — MNIST(10类) + EMNIST(62类)
 */

#include "digit_inference.h"
#include "../model_data/FNN_Data.h"
#include "../model_data/CharNetData.h"
#include <math.h>
#include <string.h>
#include <stddef.h>

/* ========== 辅助函数 ========== */

/**
 * @brief  找 Top-K 最大索引 (通用维度)
 */
static void find_top_k(const float *arr, uint16_t len, uint8_t top_k,
                       uint8_t *indices, float *values)
{
    uint16_t i;
    uint8_t j, k;

    for (i = 0; i < top_k && i < len; i++) {
        float max_val = -1e9f;
        uint8_t max_idx = 0;
        for (j = 0; j < len; j++) {
            uint8_t already = 0;
            for (k = 0; k < i; k++) {
                if (indices[k] == j) { already = 1; break; }
            }
            if (!already && arr[j] > max_val) {
                max_val = arr[j];
                max_idx = j;
            }
        }
        indices[i] = max_idx;
        if (values != NULL) values[i] = max_val;
    }
}

/**
 * @brief  Softmax 归一化 (可变 n)
 */
void digit_softmax(float *scores, uint8_t n)
{
    float max_val = scores[0];
    float sum = 0.0f;
    uint8_t i;

    for (i = 1; i < n; i++) {
        if (scores[i] > max_val) max_val = scores[i];
    }
    for (i = 0; i < n; i++) {
        scores[i] = expf(scores[i] - max_val);
        sum += scores[i];
    }
    if (sum > 1e-12f) {
        for (i = 0; i < n; i++) scores[i] /= sum;
    }
}

void digit_relu(float *x, uint16_t len)
{
    uint16_t i;
    for (i = 0; i < len; i++) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

/* ========== MNIST 推理 ========== */

void digit_inference_fnn(const float *input,
                         digit_inference_result_t *result)
{
    float hidden[FNN_HIDDEN_DIM];
    float scores[FNN_OUTPUT_DIM];
    int i, j;

    /* Layer 1 */
    for (i = 0; i < FNN_HIDDEN_DIM; i++) {
        float sum = fnn_bias1[i];
        for (j = 0; j < FNN_INPUT_DIM; j++) {
            sum += fnn_weight1[i][j] * input[j];
        }
        hidden[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    /* Layer 2 */
    for (i = 0; i < FNN_OUTPUT_DIM; i++) {
        float sum = fnn_bias2[i];
        for (j = 0; j < FNN_HIDDEN_DIM; j++) {
            sum += fnn_weight2[i][j] * hidden[j];
        }
        scores[i] = sum;
    }

    digit_softmax(scores, FNN_OUTPUT_DIM);

    memset(result->all_scores, 0, sizeof(result->all_scores));
    memcpy(result->all_scores, scores, FNN_OUTPUT_DIM * sizeof(float));
    find_top_k(scores, FNN_OUTPUT_DIM, TOP_K,
               result->top_digits, result->top_confidences);
    result->predicted_label = result->top_digits[0];
    result->model_type = MODEL_FNN;
}

/* ========== EMNIST 推理 ========== */

void digit_inference_emnist(const float *input,
                            digit_inference_result_t *result)
{
    float hidden[EMNIST_HIDDEN_DIM];
    float scores[EMNIST_OUTPUT_DIM];
    int i, j;

    /* Layer 1: W1 @ input + b1 -> ReLU */
    for (i = 0; i < EMNIST_HIDDEN_DIM; i++) {
        float sum = emnist_bias1[i];
        for (j = 0; j < EMNIST_INPUT_DIM; j++) {
            sum += emnist_weight1[i][j] * input[j];
        }
        hidden[i] = (sum > 0.0f) ? sum : 0.0f;
    }

    /* Layer 2: W2 @ hidden + b2 -> Softmax(62) */
    for (i = 0; i < EMNIST_OUTPUT_DIM; i++) {
        float sum = emnist_bias2[i];
        for (j = 0; j < EMNIST_HIDDEN_DIM; j++) {
            sum += emnist_weight2[i][j] * hidden[j];
        }
        scores[i] = sum;
    }

    digit_softmax(scores, EMNIST_OUTPUT_DIM);

    memset(result->all_scores, 0, sizeof(result->all_scores));
    memcpy(result->all_scores, scores, EMNIST_OUTPUT_DIM * sizeof(float));
    find_top_k(scores, EMNIST_OUTPUT_DIM, TOP_K,
               result->top_digits, result->top_confidences);
    result->predicted_label = result->top_digits[0];
    result->model_type = MODEL_EMNIST;
}

/* ========== 统一入口 ========== */

void digit_inference_run(const float *input,
                         digit_model_type_t model_type,
                         digit_inference_result_t *result)
{
    switch (model_type) {
        case MODEL_EMNIST:
            digit_inference_emnist(input, result);
            break;
        default:
            digit_inference_fnn(input, result);
            break;
    }
}
