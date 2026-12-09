/**
 * @file    digit_canvas.h
 * @brief   手写数字识别 — 140×140 触摸画布管理
 * @note    画布用于采集用户手写轨迹，每像素 1 字节 (0=空白, 0xFF=笔迹)
 *          140×140 = 19600 bytes 放在全局静态区，不占用栈空间
 */

#ifndef __DIGIT_CANVAS_H
#define __DIGIT_CANVAS_H

#include "stm32f10x.h"

/* ========== 画布尺寸 ========== */

/** 画布边长 (像素) */
#define CANVAS_SIZE          140

/** 笔迹扩粗半径 (radius=5 对应约 11×11 笔刷, 匹配 MNIST 笔迹占比) */
#define BRUSH_RADIUS         5

/* ========== 全局画布 ========== */

/** 140×140 画布数组，全局静态分配 */
extern uint8_t canvas_buf[CANVAS_SIZE][CANVAS_SIZE];

/* ========== API 函数 ========== */

/**
 * @brief  清空画布 (全部置 0)
 */
void digit_canvas_clear(void);

/**
 * @brief  在画布上画一个点 (带笔迹扩粗)
 * @param  x: 画布 X 坐标 (0 ~ CANVAS_SIZE-1)
 * @param  y: 画布 Y 坐标 (0 ~ CANVAS_SIZE-1)
 * @param  value: 像素值 (0x00=空白, 0xFF=笔迹)
 * @note   以 (x,y) 为中心画半径为 BRUSH_RADIUS 的实心圆
 */
void digit_canvas_draw_point(uint16_t x, uint16_t y, uint8_t value);

/**
 * @brief  从上一个点到当前点画粗线 (用于连续触摸轨迹)
 * @param  x0, y0: 线段起点
 * @param  x1, y1: 线段终点
 * @note   使用 Bresenham 线段 + 圆形端点的厚笔画算法
 *         在每个线段像素点画半径为 BRUSH_RADIUS 的圆
 */
void digit_canvas_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1);

/**
 * @brief  检查画布是否有笔迹
 * @retval 1: 有笔迹, 0: 完全空白
 */
uint8_t digit_canvas_has_content(void);

/**
 * @brief  获取画布中非零像素个数
 * @retval 非零像素计数 (0 ~ 19600)
 */
uint32_t digit_canvas_get_fill_count(void);

#endif /* __DIGIT_CANVAS_H */
