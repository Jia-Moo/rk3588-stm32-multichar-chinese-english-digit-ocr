/**
 ******************************************************************************
 * @file    digit_chat.c
 * @brief   手写聊天助手 — STM32 端聊天界面实现 (阶段1: UI + 假Top5)
 ******************************************************************************
 */

#include "digit_chat.h"
#include "digit_ui.h"
#include "digit_menu.h"
#include "digit_hanzi.h"
#include "digit_session.h"
#include "digit_serial.h"
#include "../lcd/bsp_ili9341_lcd.h"
#include "../font/fonts.h"
#include <stdio.h>
#include <string.h>

/* ========== 颜色 ========== */
#define CHAT_BG             0xFFFF  /* 白底 */
#define CHAT_AREA_BG        0xEF7D  /* 浅灰对话区 */
#define CHAT_INPUT_BG       0xFFFF  /* 输入框白底 */
#define CHAT_WRITE_BG       0x0000  /* 手写区黑底 */
#define CHAT_TEXT           0x0000  /* 黑色文字 */
#define CHAT_TITLE          0x0193  /* 深蓝标题 */
#define CHAT_BORDER         0x0193  /* 深蓝边框 */
#define CHAT_BTN_BG         0xDEFB  /* 按钮浅灰蓝 */
#define CHAT_BTN_BORDER     0x0193  /* 按钮边框 */
#define CHAT_CANDIDATE_BG   0xFFFF  /* 候选白底 */
#define CHAT_CANDIDATE_SEL  0x041F  /* 候选选中蓝 */
#define CHAT_ME_COLOR       0x0193  /* "我" 深蓝 */
#define CHAT_AI_COLOR       0xF800  /* "AI" 红色 */

#define CHAT_AI_REPLY_MAX_BYTES  2048u  /* AI 回复缓冲区上限 */

/* ========== 符号表 (GB2312) ========== */

#define SYM_COLS  4
#define SYM_ROWS  4
#define SYM_W     55
#define SYM_H     38
#define SYM_X0    50
#define SYM_Y0    30

static const uint8_t g_symbols[SYM_ROWS * SYM_COLS][2] = {
    {0xA3,0xAC}, {0xA1,0xA3}, {0xA3,0xBF}, {0xA3,0xA1},  /* ， 。 ？ ！ */
    {0xA3,0xBA}, {0xA3,0xBB}, {0xA1,0xB0}, {0xA1,0xB1},  /* ： ； " " */
    {0xA3,0xA8}, {0xA3,0xA9}, {0xA1,0xA2}, {0xA3,0xB6},  /* （ ） 、 《 */
    {0xA3,0xB7}, {0xA1,0xAA}, {0xA1,0xAD}, {0x00,0x00},  /* 》 … — sp */
};

/* ========== 内部状态 ========== */
static chat_state_t g_chat_state = CHAT_STATE_SESSION_SELECT;
static uint8_t g_chat_debounce = 0;  /* 触摸防抖计数 */
static uint8_t g_session_creating = 0;  /* 防止 New Session 重复点击 */
static uint8_t g_chat_input[CHAT_INPUT_MAX_BYTES + 1];
static uint16_t g_chat_input_len = 0;
static uint16_t g_chat_msg_id = 1;

/* TF卡会话 */
static uint8_t  g_has_session = 0;
static char     g_session_path[SESSION_PATH_MAX];

/* 候选字 */
static uint8_t g_ime_candidates[5][2];   /* GB2312 字节 */
static uint8_t g_ime_confs[5];
static uint8_t g_ime_count = 0;

/* 对话区存储 */
static uint8_t g_chat_lines[CHAT_MAX_LINES][CHAT_LINE_MAX_BYTES];
static uint16_t g_chat_line_len[CHAT_MAX_LINES];
static uint16_t g_chat_line_count = 0;

/* AI 回复接收与显示 */
static volatile uint8_t g_ai_display_pending = 0;
static volatile uint8_t g_ai_reply_done = 0;
static uint16_t g_chat_page_start = 0;
static uint8_t  g_ai_reply_buf[CHAT_AI_REPLY_MAX_BYTES];
static volatile uint16_t g_ai_reply_len = 0;
static uint8_t  g_ai_reply_overflow = 0;

/* 暂存用户消息, 等 AI 回复后一轮一起写 TF 卡 */
static uint8_t  g_pending_user_buf[CHAT_INPUT_MAX_BYTES];
static uint16_t g_pending_user_len = 0;
static uint16_t g_pending_turn_id = 0;
static uint8_t  g_pending_user_valid = 0;

/* 会话选择页 */
static session_entry_t g_session_list[SESSION_LIST_MAX];
static int16_t  g_session_count = 0;
static int16_t  g_session_select = -1;  /* -1=未选中 */
static uint16_t g_session_scroll = 0;

/* ========== GB2312 全角标点 → ASCII 显示转换 ========== */

static uint8_t gb2312_symbol_to_ascii(uint8_t hi, uint8_t lo, uint8_t *out)
{
    uint16_t code = ((uint16_t)hi << 8) | lo;

    switch (code) {
    case 0xA3AC: *out = ','; return 1;  /* ， */
    case 0xA1A3: *out = '.'; return 1;  /* 。 */
    case 0xA3BF: *out = '?'; return 1;  /* ？ */
    case 0xA3A1: *out = '!'; return 1;  /* ！ */
    case 0xA3BA: *out = ':'; return 1;  /* ： */
    case 0xA3BB: *out = ';'; return 1;  /* ； */
    case 0xA1B0: *out = '"'; return 1;  /* " */
    case 0xA1B1: *out = '"'; return 1;  /* " */
    case 0xA3A8: *out = '('; return 1;  /* （ */
    case 0xA3A9: *out = ')'; return 1;  /* ） */
    case 0xA1A2: *out = '/'; return 1;  /* 、 */
    case 0xA3B6: *out = '<'; return 1;  /* 《 */
    case 0xA3B7: *out = '>'; return 1;  /* 》 */
    case 0xA1AA: *out = '-'; return 1;  /* — */
    case 0xA1AD: *out = '.'; return 1;  /* … */
    default:
        return 0;
    }
}

static uint16_t chat_gb2312_safe_prefix_len(const uint8_t *buf, uint16_t len)
{
    uint16_t pos, last;
    pos = 0; last = 0;
    while (pos < len) {
        if (buf[pos] < 0x80) { pos += 1; last = pos; }
        else {
            if (pos + 1 >= len) break;
            pos += 2; last = pos;
        }
    }
    return last;
}

static uint8_t is_valid_gb2312_pair(uint8_t hi, uint8_t lo)
{
    return (hi >= 0xA1 && hi <= 0xFE && lo >= 0xA1 && lo <= 0xFE);
}

static uint8_t ascii_to_gb2312(uint8_t c, uint8_t *hi, uint8_t *lo)
{
    switch (c) {
    case ',': *hi=0xA3; *lo=0xAC; return 1;
    case '.': *hi=0xA1; *lo=0xA3; return 1;
    case '?': *hi=0xA3; *lo=0xBF; return 1;
    case '!': *hi=0xA3; *lo=0xA1; return 1;
    case ':': *hi=0xA3; *lo=0xBA; return 1;
    case ';': *hi=0xA3; *lo=0xBB; return 1;
    case '(': *hi=0xA3; *lo=0xA8; return 1;
    case ')': *hi=0xA3; *lo=0xA9; return 1;
    case '\'': *hi=0xA1; *lo=0xAF; return 1;
    case '"': *hi=0xA1; *lo=0xB0; return 1;
    default: return 0;
    }
}

/* ========== 工具函数 ========== */

static uint8_t in_rect(uint16_t x, uint16_t y,
                       uint16_t rx, uint16_t ry,
                       uint16_t rw, uint16_t rh)
{
    return (x >= rx && x <= rx + rw && y >= ry && y <= ry + rh);
}

static void draw_chat_button(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                             const char *text)
{
    LCD_SetColors(CHAT_BTN_BG, CHAT_BTN_BG);
    ILI9341_DrawRectangle(x, y, w, h, 1);
    LCD_SetColors(CHAT_BTN_BORDER, CHAT_BTN_BG);
    ILI9341_DrawRectangle(x, y, w, h, 0);
    LCD_SetFont(&Font8x16);
    if (text[0]) {
        uint16_t tw = strlen(text) * 8;
        uint16_t tx = x + (w - tw) / 2;
        uint16_t ty = y + (h - 16) / 2;
        LCD_SetColors(CHAT_TEXT, CHAT_BTN_BG);
        ILI9341_DispString_EN(tx, ty, (char *)text);
    }
}

/* ========== 前向声明 ========== */

static void chat_add_line(uint16_t color, const uint8_t *text);
static void chat_add_line_bytes(const uint8_t *gb, uint16_t len);
static void chat_draw_chat_area(void);
static void chat_session_draw_page(void);
static void chat_session_touch(uint16_t x, uint16_t y);
static void chat_enter_active_chat(const char *path);

/* ========== UI 绘制 ========== */

static void chat_draw_layout(void)
{
    LCD_SetBackColor(CHAT_BG);
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    /* 对话区 — 先填浅灰底色再画蓝边框 */
    LCD_SetColors(CHAT_AREA_BG, CHAT_AREA_BG);
    ILI9341_DrawRectangle(0, CHAT_AREA_Y, LCD_X_LENGTH, CHAT_AREA_H, 1);
    LCD_SetColors(CHAT_BORDER, CHAT_AREA_BG);
    ILI9341_DrawRectangle(0, CHAT_AREA_Y, LCD_X_LENGTH, CHAT_AREA_H, 0);

    /* 输入框 — 先填白底再画蓝边框 */
    LCD_SetColors(CHAT_INPUT_BG, CHAT_INPUT_BG);
    ILI9341_DrawRectangle(0, INPUT_AREA_Y, LCD_X_LENGTH, INPUT_AREA_H, 1);
    LCD_SetColors(CHAT_BORDER, CHAT_INPUT_BG);
    ILI9341_DrawRectangle(0, INPUT_AREA_Y, LCD_X_LENGTH, INPUT_AREA_H, 0);

    /* 手写区 */
    LCD_SetColors(CHAT_WRITE_BG, CHAT_WRITE_BG);
    ILI9341_DrawRectangle(CHAT_WRITE_X, CHAT_WRITE_Y,
                          CHAT_WRITE_W, CHAT_WRITE_H, 1);

    /* 右侧功能区 — 先填白底再画蓝边框 */
    LCD_SetColors(CHAT_BG, CHAT_BG);
    ILI9341_DrawRectangle(CHAT_SIDE_X, CHAT_SIDE_Y,
                          CHAT_SIDE_W, CHAT_SIDE_H, 1);
    LCD_SetColors(CHAT_BORDER, CHAT_BG);
    ILI9341_DrawRectangle(CHAT_SIDE_X, CHAT_SIDE_Y,
                          CHAT_SIDE_W, CHAT_SIDE_H, 0);

    /* 候选区: 先填白 */
    LCD_SetColors(CHAT_CANDIDATE_BG, CHAT_CANDIDATE_BG);
    ILI9341_DrawRectangle(CHAT_SIDE_X, CHAT_SIDE_Y,
                          CHAT_SIDE_W, 30, 1);
    /* 再画蓝边框 */
    LCD_SetColors(CHAT_BORDER, CHAT_CANDIDATE_BG);
    ILI9341_DrawRectangle(CHAT_SIDE_X, CHAT_SIDE_Y,
                          CHAT_SIDE_W, 30, 0);

    /* 按钮: 4行×2列 (候选30+按键4×14+3gap=64, 刚好填满94) */
    draw_chat_button(CHAT_SIDE_X,     CHAT_SIDE_Y + 32, 54, 14, "OK");
    draw_chat_button(CHAT_SIDE_X + 58, CHAT_SIDE_Y + 32, 54, 14, "Clr");
    draw_chat_button(CHAT_SIDE_X,     CHAT_SIDE_Y + 48, 54, 14, "Sy");
    draw_chat_button(CHAT_SIDE_X + 58, CHAT_SIDE_Y + 48, 54, 14, "Del");
    draw_chat_button(CHAT_SIDE_X,     CHAT_SIDE_Y + 64, 54, 14, "Send");
    draw_chat_button(CHAT_SIDE_X + 58, CHAT_SIDE_Y + 64, 54, 14, "PgUp");
    draw_chat_button(CHAT_SIDE_X,     CHAT_SIDE_Y + 80, 54, 14, "PgDn");
    draw_chat_button(CHAT_SIDE_X + 58, CHAT_SIDE_Y + 80, 54, 14, "Back");

    /* 恢复对话区文字 (退出符号页等场景需要) */
    chat_draw_chat_area();
}

static void chat_draw_symbol_page(void);
static void chat_draw_input(void)
{
    uint16_t i, x = 4;
    uint8_t lo;
    uint16_t ch;
    char s[2];

    /* 清输入框 */
    LCD_SetColors(CHAT_INPUT_BG, CHAT_INPUT_BG);
    ILI9341_DrawRectangle(2, INPUT_AREA_Y + 2, LCD_X_LENGTH - 4, INPUT_AREA_H - 4, 1);

    if (g_chat_input_len == 0) return;

    LCD_SetFont(&Font8x16);
    i = 0;
    while (i < g_chat_input_len && x < 300) {
        uint8_t hi = g_chat_input[i];
        if (hi < 0x80) {
            s[0] = (char)hi; s[1] = '\0';
            LCD_SetColors(CHAT_TEXT, CHAT_INPUT_BG);
            ILI9341_DispString_EN(x, INPUT_AREA_Y + 7, s);
            x += 8; i += 1;
        } else {
            uint8_t asc;
            if (i + 1 >= g_chat_input_len) break;
            lo = g_chat_input[i + 1];

            /* 全角标点 → ASCII 显示 (字库不含 A1/A3 标点区) */
            if (gb2312_symbol_to_ascii(hi, lo, &asc)) {
                s[0] = (char)asc; s[1] = '\0';
                LCD_SetColors(CHAT_TEXT, CHAT_INPUT_BG);
                ILI9341_DispString_EN(x, INPUT_AREA_Y + 7, s);
                x += 8; i += 2;
            } else if (is_valid_gb2312_pair(hi, lo)) {
                ch = ((uint16_t)hi << 8) | lo;
                LCD_SetColors(CHAT_TEXT, CHAT_INPUT_BG);
                ILI9341_DispChar_CH(x, INPUT_AREA_Y + 7, ch);
                x += 18; i += 2;
            } else {
                i += 1; /* 坏字节跳过, 防止后面全部错位 */
            }
        }
    }
}

static void chat_draw_candidates(void)
{
    uint8_t i;
    /* 清候选区 */
    LCD_SetColors(CHAT_CANDIDATE_BG, CHAT_CANDIDATE_BG);
    ILI9341_DrawRectangle(CHAT_SIDE_X + 1, CHAT_SIDE_Y + 1,
                          CHAT_SIDE_W - 2, 28, 1);

    if (g_ime_count == 0) return;

    LCD_SetFont(&Font8x16);
    for (i = 0; i < g_ime_count && i < 5; i++) {
        uint16_t cx = CHAT_SIDE_X + 4 + (i * 22);
        if (g_ime_candidates[i][0] < 0x80) {
            { char s2[2]; s2[0] = (char)g_ime_candidates[i][0]; s2[1] = '\0';
            LCD_SetColors(CHAT_TEXT, CHAT_CANDIDATE_BG);
            ILI9341_DispString_EN(cx, CHAT_SIDE_Y + 8, s2);
            }
        } else {
            uint16_t ch = ((uint16_t)g_ime_candidates[i][0] << 8)
                        | g_ime_candidates[i][1];
            LCD_SetColors(CHAT_TEXT, CHAT_CANDIDATE_BG);
            ILI9341_DispChar_CH(cx, CHAT_SIDE_Y + 8, ch);
        }
    }
}

/* ========== 触摸处理 ========== */

void digit_chat_touch_event(int16_t prev_x, int16_t prev_y,
                            int16_t cur_x, int16_t cur_y)
{
    uint16_t x, y;

    /* move/press (不进符号页) */
    if (cur_x != -1 && cur_y != -1) {
        if (g_chat_state == CHAT_STATE_SYMBOL) return;
        if (g_chat_state == CHAT_STATE_SESSION_SELECT) return; /* 选择页不处理move */
        if (g_chat_state == CHAT_STATE_IDLE || g_chat_state == CHAT_STATE_WRITING) {
            if (in_rect(cur_x, cur_y, CHAT_WRITE_X, CHAT_WRITE_Y,
                        CHAT_WRITE_W, CHAT_WRITE_H)) {
                if (prev_x != -1 && prev_y != -1 &&
                    in_rect(prev_x, prev_y, CHAT_WRITE_X, CHAT_WRITE_Y,
                            CHAT_WRITE_W, CHAT_WRITE_H)) {
                    lcd_draw_line(prev_x, prev_y, cur_x, cur_y);
                    digit_traj_append((int16_t)cur_x, (int16_t)cur_y, 1);
                }
            }
        }
        return;
    }

    /* release: 无效坐标直接忽略 */
    if (prev_x < 0 || prev_y < 0) return;
    x = (uint16_t)prev_x;
    y = (uint16_t)prev_y;

    /* 会话选择页 */
    if (g_chat_state == CHAT_STATE_SESSION_SELECT) {
        chat_session_touch(x, y);
        return;
    }

    /* 手写区抬笔 */
    if (g_chat_state != CHAT_STATE_SYMBOL &&
        in_rect(x, y, CHAT_WRITE_X, CHAT_WRITE_Y, CHAT_WRITE_W, CHAT_WRITE_H)) {
        digit_traj_append((int16_t)x, (int16_t)y, 0);
        return;
    }

    /* === 符号页优先 === */
    if (g_chat_state == CHAT_STATE_SYMBOL) {
        uint8_t col, row;
        if (g_chat_debounce > 0) { g_chat_debounce--; return; }
        if (in_rect(x, y, 240, 200, 60, 24)) {
            g_chat_state = CHAT_STATE_IDLE;
            chat_draw_layout();
            chat_draw_input();
            chat_draw_candidates();
            return;
        }
        /* 必须先判断在网格内, 再算 col/row (防负坐标溢出) */
        if (!in_rect(x, y, SYM_X0, SYM_Y0, SYM_COLS * SYM_W, SYM_ROWS * SYM_H))
            return;
        col = (uint8_t)((x - SYM_X0) / SYM_W);
        row = (uint8_t)((y - SYM_Y0) / SYM_H);
        if (col < SYM_COLS && row < SYM_ROWS) {
            uint8_t si = row * SYM_COLS + col;
            if (si < SYM_ROWS * SYM_COLS &&
                g_chat_input_len < CHAT_INPUT_MAX_BYTES - 2) {
                if (g_symbols[si][0] == 0) {
                    g_chat_input[g_chat_input_len++] = ' ';
                } else {
                    g_chat_input[g_chat_input_len++] = g_symbols[si][0];
                    g_chat_input[g_chat_input_len++] = g_symbols[si][1];
                }
                g_chat_state = CHAT_STATE_IDLE;
                chat_draw_layout();
                chat_draw_input();
                chat_draw_candidates();
            }
        }
        return;
    }

    /* 候选字选择 */
    if (g_ime_count > 0 && g_chat_state == CHAT_STATE_CANDIDATE) {
        if (in_rect(x, y, CHAT_SIDE_X, CHAT_SIDE_Y, CHAT_SIDE_W, 30)) {
            uint8_t idx = (x - CHAT_SIDE_X) / 22;
            if (idx < g_ime_count && g_chat_input_len < CHAT_INPUT_MAX_BYTES - 2) {
                if (g_ime_candidates[idx][0] < 0x80) {
                    /* ASCII 单字节 */
                    g_chat_input[g_chat_input_len++] = g_ime_candidates[idx][0];
                } else {
                    /* GB2312 双字节 */
                    g_chat_input[g_chat_input_len++] = g_ime_candidates[idx][0];
                    g_chat_input[g_chat_input_len++] = g_ime_candidates[idx][1];
                }
                chat_draw_input();
                g_ime_count = 0;
                chat_draw_candidates();
                g_chat_state = CHAT_STATE_IDLE;
            }
            return;
        }
    }

    /* Clr 按钮 */
    if (in_rect(x, y, CHAT_SIDE_X + 58, CHAT_SIDE_Y + 32, 54, 14)) {
        digit_traj_clear();
        LCD_SetColors(CHAT_WRITE_BG, CHAT_WRITE_BG);
        ILI9341_DrawRectangle(CHAT_WRITE_X, CHAT_WRITE_Y, CHAT_WRITE_W, CHAT_WRITE_H, 1);
        g_ime_count = 0;
        chat_draw_candidates();
        g_chat_state = CHAT_STATE_IDLE;
        return;
    }

    /* OK 按钮 */
    if (in_rect(x, y, CHAT_SIDE_X, CHAT_SIDE_Y + 32, 54, 14)) {
        printf("[Chat] OK touched: state=%d cnt=%u\r\n",
               g_chat_state, digit_traj_get_count());
        if (g_chat_state == CHAT_STATE_IDLE || g_chat_state == CHAT_STATE_WRITING) {
            if (digit_traj_get_count() > 0) {
                g_chat_state = CHAT_STATE_WAIT_IME;
                hanzi_pc_waiting = 1;
                hanzi_pc_timeout = 0;
                printf("OK CHAT_IME\r\n");
            }
        }
        return;
    }

    /* Del 按钮 (De) */
    if (in_rect(x, y, CHAT_SIDE_X + 58, CHAT_SIDE_Y + 48, 54, 14)) {
        if (g_chat_state == CHAT_STATE_IDLE && g_chat_input_len > 0) {
            /* GB2312 双字节退格 */
            if (g_chat_input_len >= 2 &&
                g_chat_input[g_chat_input_len - 2] >= 0x80) {
                g_chat_input_len -= 2;
            } else {
                g_chat_input_len--;
            }
            chat_draw_input();
        }
        return;
    }

    /* Send 按钮 */
    if (in_rect(x, y, CHAT_SIDE_X, CHAT_SIDE_Y + 64, 54, 14)) {
        if (g_chat_state == CHAT_STATE_IDLE && g_chat_input_len > 0) {
            uint16_t i;
            uint16_t turn_id = g_chat_msg_id;
            char hex_buf[CHAT_INPUT_MAX_BYTES * 2 + 1];

            /* GB2312 → hex */
            for (i = 0; i < g_chat_input_len; i++)
                sprintf(hex_buf + i * 2, "%02X", g_chat_input[i]);
            hex_buf[g_chat_input_len * 2] = '\0';

            printf("CHAT_SEND %u %s\r\n", turn_id, hex_buf);

            /* 添加到对话区 */
            chat_add_line(CHAT_ME_COLOR, (uint8_t *)"Me");
            chat_add_line_bytes(g_chat_input, g_chat_input_len);

            /* 暂存用户消息, 等 AI 回复后一轮一起写 (防 DMA 竞态) */
            if (g_has_session && g_session_path[0]
                && g_chat_input_len <= sizeof(g_pending_user_buf)) {
                memcpy(g_pending_user_buf, g_chat_input, g_chat_input_len);
                g_pending_user_len = g_chat_input_len;
                g_pending_turn_id = turn_id;
                g_pending_user_valid = 1;
            }

            g_chat_input_len = 0;
            chat_draw_input();
            chat_draw_chat_area();
            g_chat_state = CHAT_STATE_WAIT_REPLY;
            /* g_chat_msg_id 在 CHAT_REPLY_END/ERROR 后递增 */
        }
        return;
    }

    /* Sym 按钮 → 直接进符号页 + 100ms 防抖 */
    if (in_rect(x, y, CHAT_SIDE_X, CHAT_SIDE_Y + 48, 54, 14)) {
        if (g_chat_state == CHAT_STATE_IDLE) {
            g_chat_state = CHAT_STATE_SYMBOL;
            chat_draw_symbol_page();
            g_chat_debounce = 0;
        }
        return;
    }

    /* PgUp: 向上翻页 (看更早的消息) */
    if (in_rect(x, y, CHAT_SIDE_X + 58, CHAT_SIDE_Y + 64, 54, 14)) {
        if (g_chat_page_start >= CHAT_PAGE_LINES) {
            g_chat_page_start -= CHAT_PAGE_LINES;
        } else {
            g_chat_page_start = 0;
        }
        chat_draw_chat_area();
        return;
    }

    /* PgDn: 向下翻页 (看更新的消息) */
    if (in_rect(x, y, CHAT_SIDE_X, CHAT_SIDE_Y + 80, 54, 14)) {
        uint16_t max_start;
        max_start = (g_chat_line_count > CHAT_PAGE_LINES)
                    ? g_chat_line_count - CHAT_PAGE_LINES : 0;
        if (g_chat_page_start + CHAT_PAGE_LINES <= max_start) {
            g_chat_page_start += CHAT_PAGE_LINES;
        } else {
            g_chat_page_start = max_start;
        }
        chat_draw_chat_area();
        return;
    }

    /* Back 按钮: 返回主菜单 (AI 回复已在 poll 时落盘) */
    if (in_rect(x, y, CHAT_SIDE_X + 58, CHAT_SIDE_Y + 80, 54, 14)) {
        g_chat_state = CHAT_STATE_IDLE;
        g_has_session = 0;
        g_session_path[0] = '\0';
        digit_menu_go_back();
        return;
    }
}

void digit_chat_on_ime_result(uint8_t gb_chars[][2],
                              const uint8_t *confs, uint8_t count)
{
    uint8_t i, out = 0;

    g_ime_count = 0;
    memset(g_ime_candidates, 0, sizeof(g_ime_candidates));
    memset(g_ime_confs, 0, sizeof(g_ime_confs));
    chat_draw_candidates();

    printf("[Chat] raw IME count=%d\r\n", count);

    for (i = 0; i < count && out < 5; i++) {
        uint8_t hi = gb_chars[i][0];
        uint8_t lo = gb_chars[i][1];
        printf("[Chat] raw cand%d: %02X %02X conf=%d\r\n", i, hi, lo, confs[i]);

        /* 合法 GB2312 双字节 */
        if (is_valid_gb2312_pair(hi, lo)) {
            g_ime_candidates[out][0] = hi;
            g_ime_candidates[out][1] = lo;
            g_ime_confs[out] = confs[i];
            out++;
        }
        /* 单字节值 (hi=0, 如 0021) → 交换: {lo, 0} */
        else if (hi == 0 && lo != 0) {
            if (ascii_to_gb2312(lo,
                 &g_ime_candidates[out][0],
                 &g_ime_candidates[out][1])) {
                g_ime_confs[out] = confs[i]; out++;
            } else {
                /* 非符号 ASCII 也保留 */
                g_ime_candidates[out][0] = lo;
                g_ime_candidates[out][1] = 0x00;
                g_ime_confs[out] = confs[i]; out++;
            }
        }
        /* 单字节 ASCII 高位 + 零 → 保留 ASCII */
        else if (hi < 0x80 && lo == 0x00) {
            g_ime_candidates[out][0] = hi;
            g_ime_candidates[out][1] = 0x00;
            g_ime_confs[out] = confs[i];
            out++;
        }
        else {
            printf("[Chat] drop invalid: %02X %02X\r\n", hi, lo);
        }
    }

    g_ime_count = out;
    if (out > 0) {
        g_chat_state = CHAT_STATE_CANDIDATE;
        chat_draw_candidates();
    } else {
        g_chat_state = CHAT_STATE_IDLE;
    }

    digit_traj_clear();
    LCD_SetColors(CHAT_WRITE_BG, CHAT_WRITE_BG);
    ILI9341_DrawRectangle(CHAT_WRITE_X, CHAT_WRITE_Y, CHAT_WRITE_W, CHAT_WRITE_H, 1);
    printf("[Chat] IME result: %d valid\r\n", out);
}

static void chat_add_line(uint16_t color, const uint8_t *text)
{
    uint16_t i, n;
    if (g_chat_line_count >= CHAT_MAX_LINES) {
        /* 滚动: 丢掉最旧行 */
        for (i = 0; i < CHAT_MAX_LINES - 1; i++) {
            memcpy(g_chat_lines[i], g_chat_lines[i + 1], CHAT_LINE_MAX_BYTES);
            g_chat_line_len[i] = g_chat_line_len[i + 1];
        }
        g_chat_line_count = CHAT_MAX_LINES - 1;
    }
    n = strlen((const char *)text);
    if (n >= CHAT_LINE_MAX_BYTES) n = CHAT_LINE_MAX_BYTES - 1;
    memcpy(g_chat_lines[g_chat_line_count], text, n);
    g_chat_lines[g_chat_line_count][n] = '\0';
    g_chat_line_len[g_chat_line_count] = n;
    g_chat_line_count++;
    g_chat_page_start = (g_chat_line_count > CHAT_PAGE_LINES)
                        ? g_chat_line_count - CHAT_PAGE_LINES : 0;
}

static void chat_add_one_line(const uint8_t *data, uint16_t len)
{
    if (g_chat_line_count >= CHAT_MAX_LINES) {
        uint16_t i;
        for (i = 0; i < CHAT_MAX_LINES - 1; i++) {
            memcpy(g_chat_lines[i], g_chat_lines[i + 1], CHAT_LINE_MAX_BYTES);
            g_chat_line_len[i] = g_chat_line_len[i + 1];
        }
        g_chat_line_count = CHAT_MAX_LINES - 1;
    }
    if (len >= CHAT_LINE_MAX_BYTES) len = CHAT_LINE_MAX_BYTES - 1;
    memcpy(g_chat_lines[g_chat_line_count], data, len);
    g_chat_line_len[g_chat_line_count] = len;
    g_chat_lines[g_chat_line_count][len] = '\0';
    g_chat_line_count++;
    g_chat_page_start = (g_chat_line_count > CHAT_PAGE_LINES)
                        ? g_chat_line_count - CHAT_PAGE_LINES : 0;
}

#define CHAT_LINE_MAX_PX  296   /* 320 - 两边余量 */

static void chat_add_line_bytes(const uint8_t *gb, uint16_t len)
{
    uint16_t pos, line_start, px;
    pos = 0;
    line_start = 0;
    px = 0;

    while (pos < len) {
        uint8_t hi;
        hi = gb[pos];

        /* 换行符: AI 长回复里有 \r / \n, 不能送 LCD。
           先保存当前行再换行, \r\n 合并为一个换行 */
        if (hi == '\r' || hi == '\n') {
            if (pos > line_start) {
                chat_add_one_line(gb + line_start, pos - line_start);
            } else {
                static const uint8_t empty_line[1];
                chat_add_one_line(empty_line, 0);
            }
            pos++;
            /* 兼容 Windows \r\n: 跳过紧随的 \n */
            if (hi == '\r' && pos < len && gb[pos] == '\n') {
                pos++;
            }
            line_start = pos;
            px = 0;
            continue;
        }

        /* 其他 ASCII 控制字符: 跳过不显示, 但保留前面已累积内容 */
        if (hi < 0x20 && hi != '\t') {
            pos++;
            continue;
        }

        /* 正常宽度计算 */
        if (hi < 0x80) {
            px += 8;
            pos += 1;
        } else {
            if (pos + 1 >= len) break;
            px += 16;
            pos += 2;
        }

        /* 超宽换行 */
        if (px > CHAT_LINE_MAX_PX) {
            if (hi < 0x80) {
                chat_add_one_line(gb + line_start, pos - line_start - 1);
                line_start = pos - 1;
                px = 8;
            } else {
                chat_add_one_line(gb + line_start, (pos - 2) - line_start);
                line_start = pos - 2;
                px = 16;
            }
        }
    }

    /* 剩余内容作为最后一行 */
    if (line_start < len) {
        chat_add_one_line(gb + line_start, len - line_start);
    } else if (pos == 0) {
        chat_add_one_line(gb, len);
    }
}

static void chat_draw_chat_area(void)
{
    uint16_t i, y;
    /* 清对话区 */
    LCD_SetColors(CHAT_AREA_BG, CHAT_AREA_BG);
    ILI9341_DrawRectangle(1, CHAT_AREA_Y + 1,
                          LCD_X_LENGTH - 2, CHAT_AREA_H - 2, 1);

    if (g_chat_line_count == 0) return;

    LCD_SetFont(&Font8x16);
    y = CHAT_AREA_Y + 2;
    for (i = g_chat_page_start;
         i < g_chat_line_count && y < CHAT_AREA_Y + CHAT_AREA_H - 16;
         i++) {
        uint16_t x = 2;
        uint16_t j;
        for (j = 0; j < g_chat_line_len[i] && x < 310; ) {
            uint8_t hi;
            hi = g_chat_lines[i][j];
            if (hi < 0x80) {
                /* 只显示可打印 ASCII, 控制字符跳过 (防字库越界死机) */
                if (hi >= 0x20 && hi <= 0x7E) {
                    char s1[2];
                    s1[0] = (char)hi; s1[1] = '\0';
                    LCD_SetColors(CHAT_TEXT, CHAT_AREA_BG);
                    ILI9341_DispString_EN(x, y, s1);
                    x += 8;
                }
                j += 1;
            } else if (j + 1 < g_chat_line_len[i]) {
                uint16_t ch;
                uint8_t asc_sym;
                ch = ((uint16_t)hi << 8) | g_chat_lines[i][j + 1];
                /* 全角标点 → ASCII 显示 */
                if (gb2312_symbol_to_ascii(hi, g_chat_lines[i][j + 1], &asc_sym)) {
                    char s2[2];
                    s2[0] = (char)asc_sym; s2[1] = '\0';
                    LCD_SetColors(CHAT_TEXT, CHAT_AREA_BG);
                    ILI9341_DispString_EN(x, y, s2);
                    x += 8; j += 2;
                } else {
                    LCD_SetColors(CHAT_TEXT, CHAT_AREA_BG);
                    ILI9341_DispChar_CH(x, y, ch);
                    x += 16; j += 2;
                }
            } else break;
        }
        y += CHAT_LINE_H;
    }
}

void digit_chat_reply_begin(void)
{
    g_ai_reply_len  = 0;
    g_ai_reply_done = 0;
    g_ai_display_pending = 0;
    g_ai_reply_overflow = 0;
}

void digit_chat_on_reply_chunk(const uint8_t *gb_bytes, uint16_t len,
                               uint8_t is_end)
{
    uint16_t room, copy_len;

    if (g_ai_reply_done) return;

    room = (uint16_t)(sizeof(g_ai_reply_buf) - g_ai_reply_len);
    if (room > 0) {
        if (len <= room) {
            copy_len = len;
        } else {
            /* 溢出: 安全截断, 不切半个 GB2312 汉字 */
            copy_len = chat_gb2312_safe_prefix_len(gb_bytes, room);
            g_ai_reply_overflow = 1;
        }
        if (copy_len > 0) {
            memcpy(g_ai_reply_buf + g_ai_reply_len, gb_bytes, copy_len);
            g_ai_reply_len += copy_len;
        }
    } else {
        g_ai_reply_overflow = 1;
    }
    if (is_end) {
        g_ai_reply_done = 1;
        g_ai_display_pending = 1;
    }
}

void digit_chat_on_reply_error(void)
{
    /* AI回复失败/超时: 递增msg_id避免卡住, 清 pending */
    g_chat_msg_id++;
    g_pending_user_valid = 0;
    g_pending_user_len = 0;
    g_ai_reply_len = 0;
    g_ai_reply_done = 0;
    g_ai_reply_overflow = 0;
    if (g_chat_state == CHAT_STATE_WAIT_REPLY) {
        g_chat_state = CHAT_STATE_IDLE;
    }
    printf("[Chat] Reply error, msg_id=%u\r\n", g_chat_msg_id);
}

static void chat_draw_symbol_page(void)
{
    uint8_t col, row;
    LCD_SetBackColor(CHAT_BG);
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    /* 标题 */
    LCD_SetFont(&Font16x24);
    LCD_SetColors(CHAT_TITLE, CHAT_BG);
    ILI9341_DispString_EN(120, 2, (char *)"Symbol");

    /* 符号网格 */
    for (row = 0; row < SYM_ROWS; row++) {
        for (col = 0; col < SYM_COLS; col++) {
            uint8_t si = row * SYM_COLS + col;
            uint16_t sx = SYM_X0 + col * SYM_W;
            uint16_t sy = SYM_Y0 + row * SYM_H;

            LCD_SetColors(CHAT_BORDER, CHAT_BG);
            ILI9341_DrawRectangle(sx, sy, SYM_W - 2, SYM_H - 2, 0);

            if (g_symbols[si][0] == 0) {
                LCD_SetFont(&Font8x16);
                LCD_SetColors(CHAT_TEXT, CHAT_BG);
                ILI9341_DispString_EN(sx + 18, sy + 10, (char *)"_");
            } else {
                uint16_t ch = ((uint16_t)g_symbols[si][0] << 8) | g_symbols[si][1];
                LCD_SetColors(CHAT_TEXT, CHAT_BG);
                ILI9341_DispChar_CH(sx + 18, sy + 10, ch);
            }
        }
    }

    /* Back 按钮 */
    LCD_SetColors(CHAT_BTN_BG, CHAT_BTN_BG);
    ILI9341_DrawRectangle(240, 200, 60, 24, 1);
    LCD_SetColors(CHAT_BORDER, CHAT_BTN_BG);
    ILI9341_DrawRectangle(240, 200, 60, 24, 0);
    LCD_SetFont(&Font8x16);
    LCD_SetColors(CHAT_TEXT, CHAT_BTN_BG);
    ILI9341_DispString_EN(248, 204, (char *)"Back");
    LCD_SetBackColor(CHAT_BG); /* 恢复白底, 防蓝色残留 */
}

/* ========== 会话选择页 ========== */

static void chat_session_draw_page(void)
{
    int i;
    char buf[32];

    LCD_SetBackColor(CHAT_BG);
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    /* 标题 */
    LCD_SetFont(&Font16x24);
    LCD_SetColors(CHAT_TITLE, CHAT_BG);
    ILI9341_DispString_EN(60, 4, "Chat Sessions");

    /* 新建对话按钮 */
    draw_chat_button(10, 20, 140, 22, "New Session");

    /* 历史对话标签 */
    LCD_SetFont(&Font8x16);
    LCD_SetColors(CHAT_TEXT, CHAT_BG);
    ILI9341_DispString_EN(10, 46, "History:");

    /* 列表 */
    for (i = 0; i < 8 && (g_session_scroll + i) < g_session_count; i++) {
        int idx = g_session_scroll + i;
        uint16_t y = 60 + i * 20;
        uint16_t bg = (idx == g_session_select) ? CHAT_CANDIDATE_SEL : CHAT_BG;

        LCD_SetColors(bg, bg);
        ILI9341_DrawRectangle(4, y, 312, 18, 1);

        snprintf(buf, sizeof(buf), "C%06lu  %u rounds",
                 g_session_list[idx].seq, g_session_list[idx].turn_count);
        LCD_SetFont(&Font8x16);
        LCD_SetColors(CHAT_TEXT, bg);
        ILI9341_DispString_EN(8, y + 2, buf);
    }

    /* 底部按钮 */
    draw_chat_button(10,  220, 80, 18, "Open");
    draw_chat_button(100, 220, 80, 18, "Delete");
    draw_chat_button(190, 220, 80, 18, "Back");
}

static void chat_load_msg_cb(char role, const uint8_t *gb, uint16_t len)
{
    printf("[LoadCB] role=%c len=%u\r\n", role, len);
    if (role == 'U') {
        chat_add_line(CHAT_ME_COLOR, (uint8_t *)"Me");
    } else {
        chat_add_line(CHAT_AI_COLOR, (uint8_t *)"AI");
    }
    chat_add_line_bytes(gb, len);
}

static void chat_enter_active_chat(const char *path)
{
    memset(g_session_path, 0, sizeof(g_session_path));
    if (path && path[0]) {
        strncpy(g_session_path, path, sizeof(g_session_path) - 1);
        g_session_path[sizeof(g_session_path) - 1] = '\0';
        g_has_session = 1;
    } else {
        g_has_session = 0;
    }

    g_chat_state = CHAT_STATE_IDLE;
    g_chat_input_len = 0;
    g_ime_count = 0;
    memset(g_chat_input, 0, sizeof(g_chat_input));
    memset(g_ai_reply_buf, 0, sizeof(g_ai_reply_buf));
    g_ai_reply_len = 0;
    g_ai_reply_done = 0;
    g_ai_display_pending = 0;
    g_ai_reply_overflow = 0;

    chat_draw_layout();
    chat_draw_input();
    chat_draw_candidates();
    chat_draw_chat_area();
}

void digit_chat_poll(void)
{
    uint16_t safe_len;

    if (!g_ai_display_pending) return;

    safe_len = chat_gb2312_safe_prefix_len(g_ai_reply_buf, g_ai_reply_len);

    if (g_ai_reply_overflow) {
        printf("[Chat] WARNING: AI reply overflow, max=%u\r\n",
               (unsigned)sizeof(g_ai_reply_buf));
    }

    /* 添加 AI 标签和回复内容到对话区 */
    chat_add_line(CHAT_AI_COLOR, (uint8_t *)"AI");
    if (safe_len > 0) {
        chat_add_line_bytes(g_ai_reply_buf, safe_len);
    }

    /* 合并一轮写入: U+A 共用一次 open/close, 消灭两次写之间的 DMA 竞态 */
    if (g_has_session && g_session_path[0] && safe_len > 0) {
        if (g_pending_user_valid && g_pending_turn_id == g_chat_msg_id) {
            chat_session_write_round(g_session_path, g_chat_msg_id,
                                     g_pending_user_buf, g_pending_user_len,
                                     g_ai_reply_buf, safe_len);
        } else {
            chat_session_write_msg(g_session_path, 'A',
                                   g_chat_msg_id, g_ai_reply_buf, safe_len);
        }
    }
    g_pending_user_valid = 0;
    g_pending_user_len = 0;

    /* 本轮结束 */
    g_chat_msg_id++;
    g_ai_reply_len = 0;

    chat_draw_chat_area();

    g_ai_display_pending = 0;
    g_chat_state = CHAT_STATE_IDLE;
}

static void chat_session_touch(uint16_t x, uint16_t y)
{
    /* 新建对话 */
    if (x >= 10 && x <= 150 && y >= 20 && y <= 42) {
        char path[SESSION_PATH_MAX];
        uint32_t seq;
        int ret;

        if (g_session_creating) return;
        g_session_creating = 1;

        printf("[NS] before create\r\n");

        memset(path, 0, sizeof(path));
        ret = chat_session_create(path, &seq);

        printf("[NS] after create ret=%d seq=%lu\r\n", ret, (unsigned long)seq);

        if (ret == 0) {
            path[sizeof(path) - 1] = '\0';
            g_chat_msg_id = 1;
            g_chat_line_count = 0;
            g_chat_page_start = 0;
            memset(g_chat_lines, 0, sizeof(g_chat_lines));

            digit_serial_send_chat_session_new();
            printf("[NS] before enter chat\r\n");
            chat_enter_active_chat(path);
            printf("[NS] after enter chat\r\n");
        } else {
            printf("[NS] create failed ret=%d\r\n", ret);
        }

        g_session_creating = 0;
        return;
    }

    /* 列表区域 */
    if (x >= 4 && x <= 316 && y >= 60 && y < 220) {
        int idx = g_session_scroll + (y - 60) / 20;
        if (idx >= 0 && idx < g_session_count) {
            g_session_select = (g_session_select == idx) ? -1 : idx;
            chat_session_draw_page();
        }
        return;
    }

    /* 打开 */
    if (x >= 10 && x <= 90 && y >= 220 && y <= 238) {
        if (g_session_select >= 0 && g_session_select < g_session_count) {
            const char *path = g_session_list[g_session_select].filename;
            uint16_t max_turn;
            chat_session_scan_max_turn_id(path, &max_turn);
            g_chat_msg_id = max_turn + 1;

            /* 清空显示缓冲 */
            g_chat_line_count = 0;
            g_chat_page_start = 0;
            memset(g_chat_lines, 0, sizeof(g_chat_lines));

            /* 加载最近消息到显示 */
            chat_session_load_recent(path, 40, chat_load_msg_cb);

            /* 发送上下文到PC */
            chat_session_send_context(path, 10);

            chat_enter_active_chat(path);
            printf("[Chat] Opened session: %s, max_turn=%u\r\n", path, max_turn);
        }
        return;
    }

    /* 删除 */
    if (x >= 100 && x <= 180 && y >= 220 && y <= 238) {
        if (g_session_select >= 0 && g_session_select < g_session_count) {
            chat_session_delete(g_session_list[g_session_select].filename);
            g_session_select = -1;
            g_session_count = chat_session_scan(g_session_list, SESSION_LIST_MAX);
            chat_session_draw_page();
        }
        return;
    }

    /* 返回 */
    if (x >= 190 && x <= 270 && y >= 220 && y <= 238) {
        g_session_select = -1;
        digit_menu_go_back();
        return;
    }
}

void digit_chat_init(void)
{
    if (chat_fs_is_ready()) {
        /* TF卡可用 → 显示会话选择页 */
        g_chat_state = CHAT_STATE_SESSION_SELECT;
        g_session_count = chat_session_scan(g_session_list, SESSION_LIST_MAX);
        g_session_select = -1;
        g_session_scroll = 0;
        chat_session_draw_page();
        printf("[Chat] Session select page, %d sessions\r\n", g_session_count);
    } else {
        /* 无TF卡 → 回退到原来直接进聊天 */
        g_chat_state = CHAT_STATE_IDLE;
        g_chat_input_len = 0;
        g_ime_count = 0;
        g_has_session = 0;
        g_session_path[0] = '\0';
        g_chat_msg_id = 1;
        memset(g_chat_input, 0, sizeof(g_chat_input));
        chat_draw_layout();
        chat_draw_input();
        chat_draw_candidates();
        printf("[Chat] Init (no TF card)\r\n");
    }
}
