/**
 * @file    digit_preprocess.c
 * @brief   手写数字识别 — 28×28 图像预处理实现
 * @note    处理流程: bounding box -> 20×20 等比缩放 -> 居中28×28 -> float归一化
 *          所有运算使用整数，避免预处理阶段不必要的浮点开销
 */

#include "digit_preprocess.h"
#include <string.h>

/* ========== 宏定义 ========== */

#define MIN(a, b)  ((a) < (b) ? (a) : (b))
#define MAX(a, b)  ((a) > (b) ? (a) : (b))

/* ========== 内部辅助函数 ========== */

/**
 * @brief  查找笔迹的外接矩形
 * @param  canvas: 140×140 画布
 * @param  min_x, max_x: 输出 X 轴边界
 * @param  min_y, max_y: 输出 Y 轴边界
 * @retval 0: 找到, -1: 画布为空
 */
static int8_t find_bounding_box(const uint8_t canvas[CANVAS_SIZE][CANVAS_SIZE],
                                uint16_t *min_x, uint16_t *max_x,
                                uint16_t *min_y, uint16_t *max_y)
{
    uint16_t x, y;
    uint8_t found = 0;

    *min_x = CANVAS_SIZE;
    *min_y = CANVAS_SIZE;
    *max_x = 0;
    *max_y = 0;

    for (y = 0; y < CANVAS_SIZE; y++) {
        for (x = 0; x < CANVAS_SIZE; x++) {
            if (canvas[y][x] > 0) {
                if (x < *min_x) *min_x = x;
                if (x > *max_x) *max_x = x;
                if (y < *min_y) *min_y = y;
                if (y > *max_y) *max_y = y;
                found = 1;
            }
        }
    }

    return found ? 0 : -1;
}

/**
 * @brief  双线性插值采样
 * @param  canvas: 140×140 画布
 * @param  x, y: 浮点坐标 (画布坐标系)
 * @return 插值后的像素值 (0~255)
 */
static uint8_t sample_bilinear(const uint8_t canvas[CANVAS_SIZE][CANVAS_SIZE],
                                float x, float y)
{
    int16_t x0 = (int16_t)x;
    int16_t y0 = (int16_t)y;
    int16_t x1 = x0 + 1;
    int16_t y1 = y0 + 1;
    float fx, fy, q11, q21, q12, q22, r1, r2, val;

    /* 边界裁剪 */
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= CANVAS_SIZE) x1 = CANVAS_SIZE - 1;
    if (y1 >= CANVAS_SIZE) y1 = CANVAS_SIZE - 1;

    fx = x - (float)x0;
    fy = y - (float)y0;

    /* 读取四个角点 */
    q11 = (float)canvas[y0][x0];
    q21 = (float)canvas[y1][x0];
    q12 = (float)canvas[y0][x1];
    q22 = (float)canvas[y1][x1];

    /* 双线性插值 */
    r1 = q11 * (1.0f - fx) + q12 * fx;
    r2 = q21 * (1.0f - fx) + q22 * fx;
    val = r1 * (1.0f - fy) + r2 * fy;

    if (val < 0.0f) val = 0.0f;
    if (val > 255.0f) val = 255.0f;

    return (uint8_t)(val + 0.5f);
}

/* ========== 外部 API ========== */

/**
 * @brief  将 140×140 画布预处理为 28×28 float 归一化输入
 */
int8_t digit_preprocess(const uint8_t canvas[CANVAS_SIZE][CANVAS_SIZE],
                        float *input_float,
                        digit_preprocess_info_t *info)
{
    uint16_t min_x, max_x, min_y, max_y;
    uint16_t bw, bh;           /* bounding box 宽度和高度 */
    uint16_t scaled_w, scaled_h;
    uint16_t offset_x, offset_y;
    float scale_factor;
    uint8_t temp_28x28[MNIST_SIZE][MNIST_SIZE];
    uint16_t x, y;
    /* 步骤 1: 查找外接矩形 */
    if (find_bounding_box(canvas, &min_x, &max_x, &min_y, &max_y) != 0) {
        if (info != NULL) {
            memset(info, 0, sizeof(*info));
            info->success = 0;
        }
        return -1;
    }

    bw = max_x - min_x + 1;
    bh = max_y - min_y + 1;

    /* 步骤 2: 计算等比缩放尺寸 (保持宽高比, 目标 20×20) */
    if (bw >= bh) {
        scaled_w = SCALE_TARGET_SIZE;
        scaled_h = (uint16_t)((float)bh * SCALE_TARGET_SIZE / (float)bw);
        if (scaled_h < 1) scaled_h = 1;
    } else {
        scaled_h = SCALE_TARGET_SIZE;
        scaled_w = (uint16_t)((float)bw * SCALE_TARGET_SIZE / (float)bh);
        if (scaled_w < 1) scaled_w = 1;
    }

    /* 步骤 3: 计算居中偏移 */
    offset_x = (MNIST_SIZE - scaled_w) / 2;
    offset_y = (MNIST_SIZE - scaled_h) / 2;

    /* 步骤 4: 清空临时 28×28 数组 */
    memset(temp_28x28, 0, sizeof(temp_28x28));

    /* 步骤 5: 双线性插值缩放并居中 */
    scale_factor = (float)bw / (float)scaled_w;

    for (y = 0; y < scaled_h; y++) {
        for (x = 0; x < scaled_w; x++) {
            /* 缩放后的像素对应原画布中的浮点坐标 */
            float src_fx = (float)min_x + (float)x * scale_factor;
            float src_fy = (float)min_y + (float)y * scale_factor;

            uint8_t pixel = sample_bilinear(canvas, src_fx, src_fy);
            temp_28x28[y + offset_y][x + offset_x] = pixel;
        }
    }

    /* 步骤 6: 归一化到 float [0, 1]，按行优先存入 input_float */
    for (y = 0; y < MNIST_SIZE; y++) {
        for (x = 0; x < MNIST_SIZE; x++) {
            input_float[y * MNIST_SIZE + x] = (float)temp_28x28[y][x] / 255.0f;
        }
    }

    /* 步骤 7: 3×3 高斯模糊 — 模拟 MNIST 抗锯齿边缘 */
    {
        /* 滚动行缓冲: 仅缓存 3 行 (3*28*4=336 bytes), 避免栈溢出 */
        float row_buf[3][MNIST_SIZE];
        uint8_t row_idx;    /* 当前行在缓冲中的索引 (0,1,2 循环) */
        uint8_t prev_row;   /* 上一行索引 */
        uint8_t prev2_row;  /* 前两行索引 */
        uint16_t xx;

        /* 先缓存前两行原值 */
        for (xx = 0; xx < MNIST_SIZE; xx++) {
            row_buf[0][xx] = input_float[xx];                         /* y=0 */
            row_buf[1][xx] = input_float[MNIST_SIZE + xx];           /* y=1 */
        }

        /* 顶部边界行 y=0 保持原值 (已写入, 不动) */
        /* 左边/右边列在循环中保持原值 */

        /* 内部像素: 3×3 高斯核 [1 2 1; 2 4 2; 1 2 1] / 16 */
        for (y = 1; y < MNIST_SIZE - 1; y++) {
            row_idx = (y + 1) % 3;      /* y+1 行写入 row_buf */
            prev_row = y % 3;            /* y 行 */
            prev2_row = (y - 1) % 3;    /* y-1 行 */

            /* 缓存下一行原值 */
            for (xx = 0; xx < MNIST_SIZE; xx++) {
                row_buf[row_idx][xx] = input_float[(y + 1) * MNIST_SIZE + xx];
            }

            /* 左边列 x=0 保持原值 (已被覆盖无所谓, 重写回去) */
            /* 对当前行做模糊: x=1..MNIST_SIZE-2 */
            for (x = 1; x < MNIST_SIZE - 1; x++) {
                input_float[y * MNIST_SIZE + x] = (
                    row_buf[prev2_row][x - 1] * 1.0f +
                    row_buf[prev2_row][x    ] * 2.0f +
                    row_buf[prev2_row][x + 1] * 1.0f +
                    row_buf[prev_row][x - 1] * 2.0f +
                    row_buf[prev_row][x    ] * 4.0f +
                    row_buf[prev_row][x + 1] * 2.0f +
                    row_buf[row_idx ][x - 1] * 1.0f +
                    row_buf[row_idx ][x    ] * 2.0f +
                    row_buf[row_idx ][x + 1] * 1.0f
                ) / 16.0f;
            }
        }
        /* 底部边界行 y=MNIST_SIZE-1 保持原值 (未修改) */
        /* 左右边界列 x=0, x=MNIST_SIZE-1 保持原值 (未修改) */
    }

    /* 填充诊断信息 */
    if (info != NULL) {
        info->success = 1;
        info->bbox_x = min_x;
        info->bbox_y = min_y;
        info->bbox_w = bw;
        info->bbox_h = bh;
        info->scaled_w = scaled_w;
        info->scaled_h = scaled_h;
        info->offset_x = offset_x;
        info->offset_y = offset_y;
    }

    return 0;
}
