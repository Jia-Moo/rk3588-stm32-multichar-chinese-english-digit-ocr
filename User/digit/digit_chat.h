/**
 ******************************************************************************
 * @file    digit_chat.h
 * @brief   手写聊天助手 — STM32 端聊天界面
 * @note    手写输入法 + 对话显示 + PC 协同 AI 回复
 ******************************************************************************
 */

#ifndef __DIGIT_CHAT_H
#define __DIGIT_CHAT_H

#include "stm32f10x.h"

/* ========== 布局 (320×240) ========== */

#define CHAT_AREA_Y         0
#define CHAT_AREA_H         102
#define CHAT_LINE_H         18

#define INPUT_AREA_Y        104
#define INPUT_AREA_H        30

#define CHAT_WRITE_X        4
#define CHAT_WRITE_Y        138
#define CHAT_WRITE_W        190
#define CHAT_WRITE_H        94

#define CHAT_SIDE_X         200
#define CHAT_SIDE_Y         138
#define CHAT_SIDE_W         116
#define CHAT_SIDE_H         94

/* 右侧按钮行高 */
#define CHAT_BTN_H          18

/* ========== 常量 ========== */

#define CHAT_INPUT_MAX_BYTES   128
#define CHAT_LINE_MAX_BYTES    64
#define CHAT_MAX_LINES         80
#define CHAT_PAGE_LINES        5

/* ========== 状态机 ========== */

typedef enum {
    CHAT_STATE_SESSION_SELECT = 0,  /* 会话选择页 */
    CHAT_STATE_IDLE,                /* 空闲, 可以写字 */
    CHAT_STATE_WRITING,             /* 正在书写 */
    CHAT_STATE_WAIT_IME,            /* 等待 PC 返回候选字 */
    CHAT_STATE_CANDIDATE,           /* 候选字展示中 */
    CHAT_STATE_SYMBOL,              /* 符号输入页 */
    CHAT_STATE_WAIT_REPLY,          /* 等待 AI 回复 */
} chat_state_t;

/* ========== API ========== */

void digit_chat_init(void);
void digit_chat_on_reply_error(void);  /* AI回复失败时递增msg_id */
void digit_chat_touch_event(int16_t prev_x, int16_t prev_y,
                            int16_t cur_x, int16_t cur_y);
void digit_chat_on_ime_result(uint8_t gb_chars[][2], const uint8_t *confs,
                              uint8_t count);
void digit_chat_reply_begin(void);
void digit_chat_on_reply_chunk(const uint8_t *gb_bytes, uint16_t len,
                               uint8_t is_end);
void digit_chat_poll(void);  /* 主循环调用, 处理延迟TF卡写入 */

#endif /* __DIGIT_CHAT_H */
