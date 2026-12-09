/**
 * @file    digit_hanzi.c
 * @brief   汉字手写识别 — 触摸轨迹采集实现
 */

#include "digit_hanzi.h"
#include <stddef.h>

/* ========== 轨迹缓冲区 ========== */

static traj_point_t traj_buffer[TRAJ_MAX_POINTS];
static uint16_t    traj_count = 0;

/* ========== API 实现 ========== */

void digit_traj_append(int16_t lcd_x, int16_t lcd_y, uint8_t pen_state)
{
    if (traj_count >= TRAJ_MAX_POINTS)
        return;

    traj_buffer[traj_count].lcd_x     = lcd_x;
    traj_buffer[traj_count].lcd_y     = lcd_y;
    traj_buffer[traj_count].pen_state = pen_state;
    traj_count++;
}

void digit_traj_clear(void)
{
    traj_count = 0;
}

uint16_t digit_traj_get_count(void)
{
    return traj_count;
}

const traj_point_t *digit_traj_get_buffer(void)
{
    if (traj_count == 0) return NULL;
    return traj_buffer;
}
