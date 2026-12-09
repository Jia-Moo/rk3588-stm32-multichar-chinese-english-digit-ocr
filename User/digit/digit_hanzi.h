/**
 * @file    digit_hanzi.h
 * @brief   汉字手写识别 — 触摸轨迹采集 (STM32→PC 协同推理)
 * @note    STM32 只负责采集 LCD 坐标轨迹和发送，
 *          PC 端负责图像重建 + CASIA 模型推理
 */

#ifndef __DIGIT_HANZI_H
#define __DIGIT_HANZI_H

#include "stm32f10x.h"

/* ========== 轨迹缓冲区 ========== */

/** 最大轨迹点数 (多字手写 6 字 × 500 点 ≈ 3000 点) */
#define TRAJ_MAX_POINTS     4096

/**
 * @brief 触摸轨迹点
 */
#pragma pack(push, 1)
typedef struct {
    int16_t lcd_x;      /**< LCD 屏幕 X 坐标 */
    int16_t lcd_y;      /**< LCD 屏幕 Y 坐标 */
    uint8_t pen_state;  /**< 1=笔按下/移动, 0=抬笔结束 */
} traj_point_t;
#pragma pack(pop)

/* ========== API ========== */

/**
 * @brief  添加一个轨迹点
 * @param  lcd_x, lcd_y: LCD 屏幕坐标
 * @param  pen_state: 1=按下/移动, 0=抬笔结束
 */
void digit_traj_append(int16_t lcd_x, int16_t lcd_y, uint8_t pen_state);

/**
 * @brief  清空轨迹缓冲区
 */
void digit_traj_clear(void);

/**
 * @brief  获取当前轨迹点数
 * @retval 轨迹点数
 */
uint16_t digit_traj_get_count(void);

/**
 * @brief  获取轨迹缓冲区指针 (只读)
 * @retval 轨迹点数组首地址，NULL 表示空
 */
const traj_point_t *digit_traj_get_buffer(void);

#endif /* __DIGIT_HANZI_H */
