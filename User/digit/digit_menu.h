/**
 ******************************************************************************
 * @file    digit_menu.h
 * @brief   智能手写平台 — 主菜单系统
 * @note    顶层状态机: 主菜单 / MNIST / EMNIST / 汉字识别 / 查看信息
 ******************************************************************************
 */

#ifndef __DIGIT_MENU_H
#define __DIGIT_MENU_H

#include "stm32f10x.h"

/* ========== 菜单状态 ========== */

typedef enum {
    MENU_STATE_MAIN = 0,    /* 主菜单 */
    MENU_STATE_MNIST,       /* MNIST 数字识别 */
    MENU_STATE_EMNIST,      /* EMNIST 字母识别 */
    MENU_STATE_HANZI,       /* 汉字识别 (PC协同) */
    MENU_STATE_MULTI_HANZI, /* 多字汉字 (PC协同) */
    MENU_STATE_CHAT,        /* 手写聊天 */
    MENU_STATE_INFO,        /* 查看信息 */
} menu_state_t;

/* ========== API ========== */

void digit_menu_init(void);
void digit_menu_touch_event(int16_t prev_x, int16_t prev_y,
                            int16_t cur_x, int16_t cur_y);
void digit_menu_go_back(void);
menu_state_t digit_menu_get_state(void);

#endif /* __DIGIT_MENU_H */
