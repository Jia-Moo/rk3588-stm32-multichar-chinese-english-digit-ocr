/**
 * @file    digit_ui.h
 * @brief   手写数字识别 — LCD 界面和触摸交互
 * @note    管理屏幕布局、手写区域、按钮、结果显示
 *          LCD 模式 3 (320×240 横屏)
 */

#ifndef __DIGIT_UI_H
#define __DIGIT_UI_H

#include "stm32f10x.h"
#include "digit_model.h"

/* ========== LCD 布局坐标 (模式 3: 320×240) ========== */

/** 手写区域 (230×210, 给按钮留足空间) */
#define DRAW_ZONE_X         2
#define DRAW_ZONE_Y         2
#define DRAW_ZONE_W         230
#define DRAW_ZONE_H         210

/** 右侧预览区 (28×28 放大显示) */
#define PREVIEW_ZONE_X      248
#define PREVIEW_ZONE_Y      2
#define PREVIEW_ZONE_W      72
#define PREVIEW_ZONE_H      72

/** 每个 MNIST 像素占 LCD 像素 (2×2) */
#define PREVIEW_PIXEL_SIZE  2

/** 右侧信息区 */
#define INFO_ZONE_X         248
#define INFO_ZONE_Y         80

/** 底部按钮栏 (y=216, h=20) */
#define BTN_Y               216
#define BTN_H               20

/** 按钮坐标 (旧宏废弃, 保留兼容) */
#define BTN_ZONE_Y          216
#define BTN_CLEAR_X         4
#define BTN_CLEAR_W         52
#define BTN_OK_X            60
#define BTN_OK_W            52
#define BTN_MODE_X          116
#define BTN_MODE_W          82
#define BTN_BACK_X          238
#define BTN_BACK_W          78

/* 旧宏兼容 (禁用代码中仍引用) */
#define BTN_RECOGNIZE_X     60
#define BTN_RECOGNIZE_W     52
#define BTN_MODEL_X         116
#define BTN_MODEL_W         82
#define BTN_TIME_X          238
#define BTN_TIME_W          78

/* ========== 颜色定义 ========== */

#define UI_BG_COLOR         0xFFFF    /* 白色背景 */
#define UI_DRAW_BG          0x0000    /* 手写区黑色背景 */
#define UI_BTN_BG           0xDEFB    /* 按钮背景灰 */
#define UI_BTN_BORDER       0x051F    /* 按钮边框蓝 */
#define UI_BTN_PRESSED      0xAD55    /* 按钮按下绿 */
#define UI_TEXT_COLOR       0x0000    /* 黑色文字 */
#define UI_RESULT_COLOR     0xF800    /* 结果红色大字 */

/* ========== DWT 周期计数器 (旧版 CMSIS 未定义) ========== */
#define DWT_CTRL            (*(volatile uint32_t *)0xE0001000)
#define DWT_CYCCNT          (*(volatile uint32_t *)0xE0001004)
#define DWT_CTRL_CYCCNTENA  (1UL << 0)
#define CoreDebug_DEMCR     (*(volatile uint32_t *)0xE000EDFC)
#define CoreDebug_TRCENA    (1UL << 24)

/* ========== UI 模式枚举 ========== */

typedef enum {
    UI_MODE_DIGIT_LOCAL = 0,   /**< 本地推理: FNN/EMNIST */
    UI_MODE_HANZI_PC,           /**< PC 协同: 采集轨迹 → PC推理 → 回传结果 */
    UI_MODE_COUNT
} digit_ui_mode_t;

/* ========== 触摸事件回调 ========== */

/**
 * @brief  触摸事件统一入口 (由 XPT2046_TouchDown 调用)
 * @param  prev_x, prev_y: 上一次触摸坐标 (-1 表示首次按下)
 * @param  cur_x, cur_y: 当前触摸坐标
 */
void digit_ui_touch_event(int16_t prev_x, int16_t prev_y,
                          int16_t cur_x, int16_t cur_y);

/**
 * @brief  触摸按下回调
 * @param  lcd_x, lcd_y: LCD 屏幕像素坐标
 */
void digit_ui_touch_down(uint16_t lcd_x, uint16_t lcd_y);

/**
 * @brief  触摸移动回调
 * @param  lcd_x, lcd_y: 当前触摸 LCD 坐标
 */
void digit_ui_touch_move(uint16_t lcd_x, uint16_t lcd_y);

/**
 * @brief  触摸释放回调 (由 XPT2046_TouchUp 调用)
 * @param  lcd_x, lcd_y: 释放时的 LCD 坐标
 */
void digit_ui_touch_up(uint16_t lcd_x, uint16_t lcd_y);

/* ========== 界面管理 ========== */

/**
 * @brief  初始化手写数字识别界面
 */
void digit_ui_init(void);

/**
 * @brief  清除手写区 (画布 + LCD)
 */
void digit_ui_clear(void);

/**
 * @brief  执行识别流程 (预处理 + 推理 + 显示)
 */
void digit_ui_recognize(void);

/**
 * @brief  在 LCD 上显示识别结果
 * @param  result: 推理结果
 */
void digit_ui_show_result(const digit_inference_result_t *result);

/**
 * @brief  在 LCD 上显示 28×28 预处理图像
 * @param  input_float: 784 个归一化 float 值
 * @param  threshold: 显示阈值 (>此值的 float 显示为激活像素, 默认 0.3)
 */
void digit_ui_show_preview(const float *input_float, float threshold);

/**
 * @brief  切换模型并刷新按钮文字
 * @param  model_type: 新的模型类型
 */
void digit_ui_set_model(digit_model_type_t model_type);

/**
 * @brief  获取当前模型类型
 */
digit_model_type_t digit_ui_get_model(void);

/**
 * @brief  获取最后一次推理结果 (供串口查询)
 */
const digit_inference_result_t *digit_ui_get_last_result(void);

/**
 * @brief  获取最后一次预处理输入 (供串口查询)
 */
const float *digit_ui_get_last_input(void);

/**
 * @brief  获取最后一次推理耗时 (微秒)
 */
uint32_t digit_ui_get_last_time_us(void);

/* ========== 汉字模式 API ========== */

void digit_ui_show_hanzi_result(const char *model,
                                uint8_t gb_chars[][2],
                                const uint8_t *confs,
                                uint8_t count);
void digit_ui_show_pc_disconnected(void);
void digit_ui_show_test_result(const char *name,
                                uint16_t total, uint16_t correct,
                                uint32_t acc_pct, uint32_t avg_us);
void digit_ui_show_hanzi_multi_result(const char *model,
                                      uint8_t gb_chars[][2],
                                      const uint8_t *confs,
                                      uint8_t count);

digit_ui_mode_t digit_ui_get_ui_mode(void);
void digit_ui_set_hanzi_pc_result(uint32_t codepoint, float confidence);
uint32_t digit_ui_get_hanzi_codepoint(void);
float digit_ui_get_hanzi_confidence(void);

/* 菜单系统调用 */
void digit_ui_enter_mode(uint8_t mode);
void digit_ui_draw_return_button(void);
void digit_ui_check_hanzi_pc_timeout(void);
void digit_ui_redraw_buttons(void);
void digit_ui_draw_btn(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                       const char *text, uint8_t pressed);
void lcd_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1);

#endif /* __DIGIT_UI_H */
