/**
 ******************************************************************************
 * @file    digit_menu.c
 * @brief   智能手写平台 — 主菜单实现
 * @note    主菜单 / 子功能返回 / 信息页
 ******************************************************************************
 */

#include "digit_menu.h"
#include "digit_ui.h"
#include "digit_chat.h"
#include "../lcd/bsp_ili9341_lcd.h"
#include "../font/fonts.h"
#include <stdio.h>
#include <string.h>

/* ==================== GB2312 Chinese Strings ==================== */
/* 智能手写平台 */
static const uint8_t GB_TITLE[]      = {0xD6,0xC7,0xC4,0xDC,0xCA,0xD6,0xD0,0xB4,0xC6,0xBD,0xCC,0xA8,0x00};
/* 汉字识别 */
static const uint8_t GB_HANZI_RECOG[] = {0xBA,0xBA,0xD7,0xD6,0xCA,0xB6,0xB1,0xF0,0x00};
/* 关于系统 */
static const uint8_t GB_ABOUT_SYS[]   = {0xB9,0xD8,0xD3,0xDA,0xCF,0xB5,0xCD,0xB3,0x00};
/* 多字汉字 */
static const uint8_t GB_MULTI_HANZI[] = {0xB6,0xE0,0xD7,0xD6,0xBA,0xBA,0xD7,0xD6,0x00};
/* 手写聊天 */
static const uint8_t GB_CHAT[]        = {0xCA,0xD6,0xD0,0xB4,0xC1,0xC4,0xCC,0xEC,0x00};

/* ==================== Menu UI Style ==================== */

#define MENU_COLOR_BG          0xFFFF  /* 白色背景 */
#define MENU_COLOR_TITLE       0x0193  /* 深蓝标题 */
#define MENU_COLOR_SUBTITLE    0x7BEF  /* 灰色副标题 */
#define MENU_COLOR_CARD        0xF7BE  /* 浅灰白卡片底 */
#define MENU_COLOR_BORDER      0x0193  /* 深蓝边框 */
#define MENU_COLOR_STRIP       0x041F  /* 蓝色左侧竖条 */
#define MENU_COLOR_TEXT        0x0000  /* 黑色文字 */
#define MENU_COLOR_TAG         0x7BEF  /* 灰色右侧标签 */
/* 信息页按钮专用 */
#define MENU_BTN_FILL          0xDEFB  /* 浅灰蓝按钮底 */
#define MENU_BTN_TEXT          0x0000  /* 黑色按钮字 */

#define MENU_BTN_X             34
#define MENU_BTN_W             252
#define MENU_BTN_H             26
#define MENU_BTN1_Y            62
#define MENU_BTN2_Y            90
#define MENU_BTN3_Y            118
#define MENU_BTN4_Y            146
#define MENU_BTN5_Y            174
#define MENU_BTN6_Y            202

#define MENU_TITLE_Y           16
#define MENU_SUBTITLE_Y        44

/* 信息页布局 */
#define INFO_TITLE_Y           10
#define INFO_LINE_Y            35
#define INFO_LINE_H            18
#define INFO_BTN_Y             210
#define INFO_BTN_H             22
#define INFO_BTN_W             70

/* ========== 静态状态 ========== */

static menu_state_t g_menu_state = MENU_STATE_MAIN;
static uint8_t      g_info_page  = 0;

/* ========== 工具函数 ========== */

static uint8_t in_rect(uint16_t x, uint16_t y,
                       uint16_t rx, uint16_t ry,
                       uint16_t rw, uint16_t rh)
{
    return (x >= rx && x <= rx + rw && y >= ry && y <= ry + rh);
}

/**
 * @brief  卡片式菜单按钮: 浅灰底 + 深蓝细边框 + 左侧蓝竖条
 * @param  num: 编号 "01"~"04", name: 中文名, tag: 右侧标签, name_is_chinese: 1=中文字
 */
static void menu_draw_button(uint16_t x, uint16_t y,
                             const char *num,
                             const uint8_t *name,
                             const char *tag,
                             uint8_t name_is_chinese)
{
    /* 卡片底色 (填充) */
    LCD_SetColors(MENU_COLOR_CARD, MENU_COLOR_CARD);
    ILI9341_DrawRectangle(x, y, MENU_BTN_W, MENU_BTN_H, 1);

    /* 细边框 (不填充, 只画边框) */
    LCD_SetColors(MENU_COLOR_BORDER, MENU_COLOR_BG);
    ILI9341_DrawRectangle(x, y, MENU_BTN_W, 1, 1);
    ILI9341_DrawRectangle(x, y + MENU_BTN_H - 1, MENU_BTN_W, 1, 1);
    ILI9341_DrawRectangle(x, y, 1, MENU_BTN_H, 1);
    ILI9341_DrawRectangle(x + MENU_BTN_W - 1, y, 1, MENU_BTN_H, 1);

    /* 左侧蓝色竖条 */
    LCD_SetColors(MENU_COLOR_STRIP, MENU_COLOR_STRIP);
    ILI9341_DrawRectangle(x, y + 1, 5, MENU_BTN_H - 2, 1);

    /* 编号 (深蓝, 16x24) */
    LCD_SetFont(&Font16x24);
    LCD_SetColors(MENU_COLOR_TITLE, MENU_COLOR_CARD);
    ILI9341_DispString_EN(x + 18, y + 5, (char *)num);

    /* 名称 (中文用 GB2312 字节, 英文用 ASCII) */
    if (name_is_chinese) {
        LCD_SetColors(MENU_COLOR_TEXT, MENU_COLOR_CARD);
        ILI9341_DispString_CH(x + 82, y + 8, (uint8_t *)name);
    } else {
        LCD_SetFont(&Font16x24);
        LCD_SetColors(MENU_COLOR_TEXT, MENU_COLOR_CARD);
        ILI9341_DispString_EN(x + 82, y + 5, (char *)name);
    }

    /* 右侧标签 (灰色) */
    if (tag != NULL && tag[0] != '\0') {
        LCD_SetFont(&Font16x24);
        LCD_SetColors(MENU_COLOR_TAG, MENU_COLOR_CARD);
        ILI9341_DispString_EN(x + 196, y + 5, (char *)tag);
    }
}

/* ========== 主菜单绘制 ========== */

static void menu_draw_main(void)
{
    LCD_SetBackColor(MENU_COLOR_BG);
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    /* 中文主标题 (6个16x16汉字, 宽96, 居中 X=112) */
    LCD_SetColors(MENU_COLOR_TITLE, MENU_COLOR_BG);
    ILI9341_DispString_CH(112, MENU_TITLE_Y, (uint8_t *)GB_TITLE);

    /* 英文副标题 (8x16, 居中 X=72) */
    LCD_SetFont(&Font8x16);
    LCD_SetColors(MENU_COLOR_SUBTITLE, MENU_COLOR_BG);
    ILI9341_DispString_EN(72, MENU_SUBTITLE_Y, (char *)"Smart Writing Platform");

    /* 6 个卡片式按钮 */
    menu_draw_button(MENU_BTN_X, MENU_BTN1_Y, "01", "MNIST", "0-9", 0);
    menu_draw_button(MENU_BTN_X, MENU_BTN2_Y, "02", "EMNIST", "A-Z", 0);
    menu_draw_button(MENU_BTN_X, MENU_BTN3_Y, "03", GB_HANZI_RECOG, "PC", 1);
    menu_draw_button(MENU_BTN_X, MENU_BTN4_Y, "04", GB_MULTI_HANZI, "PC", 1);
    menu_draw_button(MENU_BTN_X, MENU_BTN5_Y, "05", GB_CHAT, "AI", 1);
    menu_draw_button(MENU_BTN_X, MENU_BTN6_Y, "06", GB_ABOUT_SYS, "", 1);
}

/* ========== 信息页绘制 ========== */

static const char *info_lines_page0[] = {
    "Board: Wildfire Guide",
    "MCU:   STM32F103VET6",
    "Core:  ARM Cortex-M3",
    "Freq:  72 MHz",
    "Flash: 512 KB  RAM: 64 KB",
};

static const char *info_lines_page1[] = {
    "LCD:  ILI9341 320x240",
    "Touch:XPT2046 Resist.",
    "Font: 16x16 GB2312",
    "      Ext SPI Flash",
    "AI Models:",
    " MNIST FNN (784-64-10)",
    " EMNIST FNN (784-64-62)",
    " Hanzi StrokeFormer",
};

static void menu_draw_info_page(void)
{
    const char **lines;
    uint8_t i, n;
    char buf[32];

    LCD_SetBackColor(MENU_COLOR_BG);
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    /* 标题 (8x16 防换行, 写完恢复字体) */
    LCD_SetFont(&Font8x16);
    LCD_SetColors(MENU_COLOR_TITLE, MENU_COLOR_BG);
    sprintf(buf, "Device Info (%d/2)", g_info_page + 1);
    ILI9341_DispString_EN(90, INFO_TITLE_Y + 4, buf);
    LCD_SetFont(&Font16x24);  /* 恢复 */

    /* 内容 (统一 MENU_COLOR_BG 白底) */
    LCD_SetFont(&Font8x16);
    LCD_SetColors(MENU_COLOR_TEXT, MENU_COLOR_BG);
    if (g_info_page == 0) {
        lines = info_lines_page0; n = 8;
    } else {
        lines = info_lines_page1; n = 8;
    }
    for (i = 0; i < n; i++) {
        ILI9341_DispString_EN(20, INFO_LINE_Y + i * INFO_LINE_H,
                              (char *)lines[i]);
    }

    /* 底部按钮: 和子页面完全相同的 draw_button */
    if (g_info_page > 0) {
        digit_ui_draw_btn(10,  INFO_BTN_Y, INFO_BTN_W, INFO_BTN_H, "< Prev", 0);
    }
    if (g_info_page < 1) {
        digit_ui_draw_btn(125, INFO_BTN_Y, INFO_BTN_W, INFO_BTN_H, "Next >", 0);
    }
    digit_ui_draw_btn(240, INFO_BTN_Y, INFO_BTN_W, INFO_BTN_H, "Back", 0);
}

/* ========== 触摸分发 ========== */

/**
 * @brief  触摸释放回调 (由 bsp_xpt2046_lcd 触摸轮询调用)
 * @note   只处理释放事件 (cur == -1), 移动/按下由子功能处理
 */
void digit_menu_touch_event(int16_t prev_x, int16_t prev_y,
                            int16_t cur_x, int16_t cur_y)
{
    uint16_t x, y;

    /* 只处理释放事件 (cur_x == -1 表示抬笔) */
    if (cur_x != -1 && cur_y != -1) {
        /* 移动或按下事件: 交给子功能 */
        if (g_menu_state >= MENU_STATE_MNIST && g_menu_state <= MENU_STATE_MULTI_HANZI) {
            digit_ui_touch_event(prev_x, prev_y, cur_x, cur_y);
        }
        if (g_menu_state == MENU_STATE_CHAT) {
            digit_chat_touch_event(prev_x, prev_y, cur_x, cur_y);
        }
        return;
    }

    /* 释放事件: 用 prev 坐标判断按钮 */
    x = (uint16_t)(prev_x >= 0 ? prev_x : 0);
    y = (uint16_t)(prev_y >= 0 ? prev_y : 0);

    switch (g_menu_state) {

    case MENU_STATE_MAIN:
        if (in_rect(x, y, MENU_BTN_X, MENU_BTN1_Y, MENU_BTN_W, MENU_BTN_H)) {
            digit_ui_enter_mode(0);
            g_menu_state = MENU_STATE_MNIST;
            printf("[Menu] Enter MNIST\r\n");
            return;
        }
        if (in_rect(x, y, MENU_BTN_X, MENU_BTN2_Y, MENU_BTN_W, MENU_BTN_H)) {
            digit_ui_enter_mode(1);
            g_menu_state = MENU_STATE_EMNIST;
            printf("[Menu] Enter EMNIST\r\n");
            return;
        }
        if (in_rect(x, y, MENU_BTN_X, MENU_BTN3_Y, MENU_BTN_W, MENU_BTN_H)) {
            digit_ui_enter_mode(2);
            g_menu_state = MENU_STATE_HANZI;
            printf("[Menu] Enter HANZI\r\n");
            return;
        }
        if (in_rect(x, y, MENU_BTN_X, MENU_BTN4_Y, MENU_BTN_W, MENU_BTN_H)) {
            digit_ui_enter_mode(3);  /* MULTI_HANZI */
            g_menu_state = MENU_STATE_MULTI_HANZI;
            printf("[Menu] Enter MULTI_HANZI\r\n");
            return;
        }
        if (in_rect(x, y, MENU_BTN_X, MENU_BTN5_Y, MENU_BTN_W, MENU_BTN_H)) {
            digit_chat_init();
            g_menu_state = MENU_STATE_CHAT;
            printf("[Menu] Enter CHAT\r\n");
            return;
        }
        if (in_rect(x, y, MENU_BTN_X, MENU_BTN6_Y, MENU_BTN_W, MENU_BTN_H)) {
            g_menu_state = MENU_STATE_INFO;
            g_info_page = 0;
            menu_draw_info_page();
            printf("[Menu] Enter INFO\r\n");
            return;
        }
        break;

    case MENU_STATE_INFO:
        if (in_rect(x, y, 10, INFO_BTN_Y, INFO_BTN_W, INFO_BTN_H)) {
            if (g_info_page > 0) { g_info_page--; menu_draw_info_page(); }
            return;
        }
        if (in_rect(x, y, 125, INFO_BTN_Y, INFO_BTN_W, INFO_BTN_H)) {
            if (g_info_page < 1) { g_info_page++; menu_draw_info_page(); }
            return;
        }
        if (in_rect(x, y, 240, INFO_BTN_Y, INFO_BTN_W, INFO_BTN_H)) {
            g_menu_state = MENU_STATE_MAIN;
            menu_draw_main();
            printf("[Menu] Back to main\r\n");
            return;
        }
        break;

    case MENU_STATE_MNIST:
    case MENU_STATE_EMNIST:
    case MENU_STATE_HANZI:
        digit_ui_touch_up((uint16_t)x, (uint16_t)y);
        /* Back 按钮: 返回主菜单 */
        if (in_rect(x, y, BTN_BACK_X, BTN_Y, BTN_BACK_W, BTN_H)) {
            digit_menu_go_back();
            return;
        }
        break;

    case MENU_STATE_CHAT:
        digit_chat_touch_event(prev_x, prev_y, cur_x, cur_y);
        break;

    case MENU_STATE_MULTI_HANZI:
        /* 返回按钮 */
        if (in_rect(x, y, BTN_BACK_X, BTN_Y, BTN_BACK_W, BTN_H)) {
            g_menu_state = MENU_STATE_MAIN;
            menu_draw_main();
            printf("[Menu] Back to main\r\n");
            return;
        }
        /* Clear 按钮 */
        if (in_rect(x, y, BTN_CLEAR_X, BTN_Y, BTN_CLEAR_W, BTN_H)) {
            digit_ui_clear();
            digit_ui_redraw_buttons();
            return;
        }
        /* OK 按钮 */
        if (in_rect(x, y, BTN_OK_X, BTN_Y, BTN_OK_W, BTN_H)) {
            digit_ui_recognize();
            digit_ui_redraw_buttons();
            return;
        }
        /* 手写区或其他: 交给 digit_ui */
        digit_ui_touch_event(prev_x, prev_y, cur_x, cur_y);
        break;
    }
}

/* ========== 公共 API ========== */

void digit_menu_init(void)
{
    g_menu_state = MENU_STATE_MAIN;
    g_info_page  = 0;
    menu_draw_main();
    printf("[Menu] Init: main menu\r\n");
}

void digit_menu_go_back(void)
{
    g_menu_state = MENU_STATE_MAIN;
    menu_draw_main();
    printf("[Menu] Back to main\r\n");
}

menu_state_t digit_menu_get_state(void)
{
    return g_menu_state;
}
