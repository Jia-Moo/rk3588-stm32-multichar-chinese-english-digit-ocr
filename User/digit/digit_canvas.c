/**
 * @file    digit_canvas.c
 * @brief   手写数字识别 — 140×140 触摸画布管理实现
 * @note    画布用于采集用户手写轨迹
 *          笔迹使用 Bresenham 线段 + 圆形填充的厚笔画算法
 */

#include "digit_canvas.h"
#include <string.h>

/* ========== 全局画布 ========== */

/** 140×140 画布数组 (全局静态，占 19600 bytes SRAM) */
uint8_t canvas_buf[CANVAS_SIZE][CANVAS_SIZE];

/* ========== 宏定义 ========== */

#define ABS(x)  ((x) > 0 ? (x) : -(x))

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif

/* ========== 内部辅助函数 ========== */

/**
 * @brief  在画布上绘制实心圆 (Bresenham 圆算法 + 水平线填充)
 * @param  cx, cy: 圆心坐标
 * @param  r: 半径
 * @param  value: 填充值
 * @note   越界像素自动裁剪
 */
static void canvas_fill_circle(int16_t cx, int16_t cy, int16_t r, uint8_t value)
{
    int16_t x = 0, y = r;
    int16_t d = 3 - 2 * r;

    while (y >= x) {
        /* 用水平线填充四分之一圆的八分对称部分 */
        int16_t y1, y2;

        /* 上半部分: cy - y 到 cy + y 对应列 */
        y1 = MAX(0, cx - x);
        y2 = MIN(CANVAS_SIZE - 1, cx + x);
        if (y1 <= y2) {
            int16_t row1 = cy - y;
            int16_t row2 = cy + y;
            if (row1 >= 0 && row1 < CANVAS_SIZE)
                memset(&canvas_buf[row1][y1], value, y2 - y1 + 1);
            if (row2 >= 0 && row2 < CANVAS_SIZE && row2 != row1)
                memset(&canvas_buf[row2][y1], value, y2 - y1 + 1);
        }

        y1 = MAX(0, cx - y);
        y2 = MIN(CANVAS_SIZE - 1, cx + y);
        if (y1 <= y2) {
            int16_t row1 = cy - x;
            int16_t row2 = cy + x;
            if (row1 >= 0 && row1 < CANVAS_SIZE)
                memset(&canvas_buf[row1][y1], value, y2 - y1 + 1);
            if (row2 >= 0 && row2 < CANVAS_SIZE && row2 != row1)
                memset(&canvas_buf[row2][y1], value, y2 - y1 + 1);
        }

        x++;
        if (d < 0) {
            d = d + 4 * x + 6;
        } else {
            d = d + 4 * (x - y) + 10;
            y--;
        }
    }
}

/* ========== 外部 API ========== */

/**
 * @brief  清空画布
 */
void digit_canvas_clear(void)
{
    memset(canvas_buf, 0x00, sizeof(canvas_buf));
}

/**
 * @brief  在画布上画一个点 (带笔迹扩粗)
 */
void digit_canvas_draw_point(uint16_t x, uint16_t y, uint8_t value)
{
    if (x >= CANVAS_SIZE || y >= CANVAS_SIZE)
        return;

    if (BRUSH_RADIUS == 0) {
        canvas_buf[y][x] = value;
    } else {
        canvas_fill_circle((int16_t)x, (int16_t)y, (int16_t)BRUSH_RADIUS, value);
    }
}

/**
 * @brief  从上一个点到当前点画线 (带笔迹扩粗)
 */
void digit_canvas_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1)
{
    int16_t dx = ABS(x1 - x0);
    int16_t dy = -ABS(y1 - y0);
    int16_t sx = x0 < x1 ? 1 : -1;
    int16_t sy = y0 < y1 ? 1 : -1;
    int16_t err = dx + dy;
    int16_t e2;

    /* 以线段起点为起始点 */
    int16_t x = x0, y = y0;

    for (;;) {
        /* 在当前点画圆 */
        canvas_fill_circle(x, y, BRUSH_RADIUS, 0xFF);

        if (x == x1 && y == y1)
            break;

        e2 = 2 * err;
        if (e2 >= dy) {
            if (x == x1) break;
            err += dy;
            x += sx;
        }
        if (e2 <= dx) {
            if (y == y1) break;
            err += dx;
            y += sy;
        }
    }
}

/**
 * @brief  检查画布是否有笔迹
 */
uint8_t digit_canvas_has_content(void)
{
    uint16_t x, y;
    for (y = 0; y < CANVAS_SIZE; y++) {
        for (x = 0; x < CANVAS_SIZE; x++) {
            if (canvas_buf[y][x] != 0x00)
                return 1;
        }
    }
    return 0;
}

/**
 * @brief  获取画布中非零像素个数
 */
uint32_t digit_canvas_get_fill_count(void)
{
    uint32_t count = 0;
    uint16_t x, y;
    for (y = 0; y < CANVAS_SIZE; y++) {
        for (x = 0; x < CANVAS_SIZE; x++) {
            if (canvas_buf[y][x] != 0x00)
                count++;
        }
    }
    return count;
}
