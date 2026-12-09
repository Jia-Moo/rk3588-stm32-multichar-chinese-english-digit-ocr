/**
 * @file    digit_ui.c
 * @brief   手写数字识别 — LCD 界面和触摸交互实现
 * @note    管理完整的 UI 生命周期: 初始化、触摸响应、结果显示、模型切换
 */

#include "digit_ui.h"
#include "digit_canvas.h"
#include "digit_preprocess.h"
#include "digit_inference.h"
#include "digit_hanzi.h"
#include "digit_serial.h"
#include "../lcd/bsp_ili9341_lcd.h"
#include "../lcd/bsp_xpt2046_lcd.h"
#include "../led/bsp_led.h"
#include <stdio.h>
#include <string.h>

/* ========== 内部状态变量 ========== */

/**
 * @brief 当前选用模型类型
 */
static digit_model_type_t current_model = MODEL_FNN;
static digit_ui_mode_t   current_ui_mode = UI_MODE_DIGIT_LOCAL;
static uint8_t           is_multi_hanzi  = 0;

/** PC 回传的汉字识别结果 */
static uint32_t hanzi_codepoint = 0;
static float    hanzi_confidence = 0.0f;

/**
 * @brief 最后一次推理结果
 */
static digit_inference_result_t last_result;

/**
 * @brief 最后一次预处理后的输入 (28×28 float, 784 个元素)
 */
static float last_input[MNIST_INPUT_DIM];

/**
 * @brief 最后一次推理耗时 (微秒)
 */
static uint32_t last_time_us = 0;

/**
 * @brief 上一次触摸坐标 (用于连续轨迹连线)
 */
static int16_t prev_lcd_x = -1, prev_lcd_y = -1;

/**
 * @brief 最后一次触摸是否在绘画区
 */
static uint8_t is_drawing = 0;

/**
 * @brief 识别按钮按下标志 (用于绘制按钮高亮)
 */
static uint8_t btn_clear_pressed = 0;
static uint8_t btn_recognize_pressed = 0;

/* ========== 内部辅助函数 ========== */

/**
 * @brief  LCD 坐标 -> 画布坐标转换
 */
static void lcd_to_canvas(uint16_t lcd_x, uint16_t lcd_y,
                          uint16_t *canvas_x, uint16_t *canvas_y)
{
    *canvas_x = (uint16_t)((int32_t)(lcd_x - DRAW_ZONE_X) * CANVAS_SIZE / DRAW_ZONE_W);
    *canvas_y = (uint16_t)((int32_t)(lcd_y - DRAW_ZONE_Y) * CANVAS_SIZE / DRAW_ZONE_H);
    if (*canvas_x >= CANVAS_SIZE) *canvas_x = CANVAS_SIZE - 1;
    if (*canvas_y >= CANVAS_SIZE) *canvas_y = CANVAS_SIZE - 1;
}

/**
 * @brief  判断坐标是否在手写区域内
 */
static uint8_t is_in_draw_zone(uint16_t lcd_x, uint16_t lcd_y)
{
    uint16_t zone_w = is_multi_hanzi ? 316 : DRAW_ZONE_W;
    uint16_t zone_h = is_multi_hanzi ? 170 : DRAW_ZONE_H;
    return (lcd_x >= DRAW_ZONE_X && lcd_x < DRAW_ZONE_X + zone_w &&
            lcd_y >= DRAW_ZONE_Y && lcd_y < DRAW_ZONE_Y + zone_h);
}

/**
 * @brief  绘制单个按钮
 * @param  x, y, w, h: 按钮坐标和尺寸
 * @param  text: 按钮文字 (英文)
 * @param  pressed: 是否按下态
 */
static void draw_button(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                        const char *text, uint8_t pressed)
{
    uint16_t text_w, text_x, text_y;
    uint16_t fill_bg = pressed ? 0x0193 : UI_BTN_BG; /* 按下深蓝, 正常浅蓝 */
    uint16_t text_fg = pressed ? 0xFFFF : UI_TEXT_COLOR; /* 按下白字, 正常黑字 */

    /* 填充 */
    LCD_SetColors(fill_bg, fill_bg);
    ILI9341_DrawRectangle(x, y, w, h, 1);

    /* 边框 */
    LCD_SetColors(UI_BTN_BORDER, fill_bg);
    ILI9341_DrawRectangle(x, y, w, h, 0);

    /* 文字, 背景色 = 按钮填充色 */
    LCD_SetFont(&Font8x16);
    text_w = strlen(text) * 8;
    text_x = x + (w - text_w) / 2;
    text_y = y + (h - 16) / 2;
    LCD_SetColors(text_fg, fill_bg);
    ILI9341_DispString_EN(text_x, text_y, (char *)text);
}

/**
 * @brief  绘制所有按钮
 */
static void draw_all_buttons(void)
{
    const char *model_name;

    draw_button(BTN_CLEAR_X, BTN_Y, BTN_CLEAR_W, BTN_H,
                "Clear", btn_clear_pressed);

    draw_button(BTN_OK_X, BTN_Y, BTN_OK_W, BTN_H,
                "OK", btn_recognize_pressed);

    model_name = (current_ui_mode == UI_MODE_HANZI_PC) ? "Hanzi"
                 : (current_model == MODEL_FNN) ? "FNN" : "EMN";
    draw_button(BTN_MODE_X, BTN_Y, BTN_MODE_W, BTN_H,
                model_name, 0);
}

/**
 * @brief  绘制手写区域背景
 */
static void draw_draw_zone_bg(void)
{
    uint16_t zone_w = is_multi_hanzi ? 316 : DRAW_ZONE_W;
    uint16_t zone_h = is_multi_hanzi ? 170 : DRAW_ZONE_H;
    LCD_SetColors(UI_DRAW_BG, UI_DRAW_BG);
    ILI9341_DrawRectangle(DRAW_ZONE_X, DRAW_ZONE_Y,
                          zone_w, zone_h, 1);
}

/**
 * @brief  在 LCD 手写区画一个像素 (视觉反馈)
 */
/**
 * @brief  在 LCD 手写区画一条线 (使用驱动自带 Bresenham, 1像素宽)
 */
void lcd_draw_line(int16_t x0, int16_t y0, int16_t x1, int16_t y1)
{
    /* 画 3 条并排线实现粗线效果 (~3px, 与画布 BRUSH_RADIUS=5 视觉匹配) */
    LCD_SetTextColor(0xFFFF);
    ILI9341_DrawLine((uint16_t)x0, (uint16_t)y0, (uint16_t)x1, (uint16_t)y1);
    ILI9341_DrawLine((uint16_t)x0, (uint16_t)(y0 + 1), (uint16_t)x1, (uint16_t)(y1 + 1));
    ILI9341_DrawLine((uint16_t)x0, (uint16_t)(y0 - 1), (uint16_t)x1, (uint16_t)(y1 - 1));
}

/* ========== 触摸事件回调 ========== */

/**
 * @brief  触摸事件统一入口 (由 XPT2046_TouchDown 调用)
 * @note   prev_x=-1 表示首次按下, 否则为连续触摸
 */
void digit_ui_touch_event(int16_t prev_x, int16_t prev_y,
                          int16_t cur_x, int16_t cur_y)
{
    uint16_t cx0, cy0, cx1, cy1;

    /* 每次都检测按钮/手写区 (按钮检测的唯一入口) */
    digit_ui_touch_down((uint16_t)cur_x, (uint16_t)cur_y);

    /* 连续触摸: 在手写区画线 */
    if (prev_x != -1 && prev_y != -1) {
        if (is_in_draw_zone((uint16_t)cur_x, (uint16_t)cur_y) &&
            is_in_draw_zone((uint16_t)prev_x, (uint16_t)prev_y)) {
            is_drawing = 1;

            if (current_ui_mode == UI_MODE_HANZI_PC) {
                /* 汉字模式: 只采集轨迹 + LCD 视觉反馈 */
                digit_traj_append((int16_t)cur_x, (int16_t)cur_y, 1);
                lcd_draw_line(prev_x, prev_y, cur_x, cur_y);
            } else {
                lcd_to_canvas((uint16_t)prev_x, (uint16_t)prev_y, &cx0, &cy0);
                lcd_to_canvas((uint16_t)cur_x, (uint16_t)cur_y, &cx1, &cy1);
                digit_canvas_draw_line((int16_t)cx0, (int16_t)cy0,
                                       (int16_t)cx1, (int16_t)cy1);
                lcd_draw_line(prev_x, prev_y, cur_x, cur_y);
            }

            prev_lcd_x = cur_x;
            prev_lcd_y = cur_y;
        }
    }
}

/**
 * @brief  触摸释放 — 汉字模式记录抬笔标记
 */
void digit_ui_touch_up(uint16_t lcd_x, uint16_t lcd_y)
{
    /* 只在确实画过时才记录抬笔, 防止触摸噪声塞满轨迹缓冲区 */
    if (is_drawing) {
        if (current_ui_mode == UI_MODE_HANZI_PC) {
            digit_traj_append((int16_t)lcd_x, (int16_t)lcd_y, 0);
        }
        is_drawing = 0;
        prev_lcd_x = -1;
        prev_lcd_y = -1;
    }

    LED_BLUE;

    /* 处理按钮释放 */
    if (btn_clear_pressed) {
        btn_clear_pressed = 0;
        draw_button(BTN_CLEAR_X, BTN_ZONE_Y, BTN_CLEAR_W, BTN_H, "Clear", 0);
        if (lcd_x >= BTN_CLEAR_X && lcd_x < BTN_CLEAR_X + BTN_CLEAR_W &&
            lcd_y >= BTN_ZONE_Y && lcd_y < BTN_ZONE_Y + BTN_H) {
            digit_ui_clear();
        }
    }

    if (btn_recognize_pressed) {
        btn_recognize_pressed = 0;
        draw_button(BTN_OK_X, BTN_ZONE_Y, BTN_OK_W, BTN_H, "OK", 0);
        if (lcd_x >= BTN_OK_X && lcd_x < BTN_OK_X + BTN_OK_W &&
            lcd_y >= BTN_ZONE_Y && lcd_y < BTN_ZONE_Y + BTN_H) {
            digit_ui_recognize();
        }
    }

    /* 模式切换按钮已禁用 (由主菜单统一管理) */
}

/**
 * @brief  触摸按下
 */
void digit_ui_touch_down(uint16_t lcd_x, uint16_t lcd_y)
{
    uint16_t cx, cy;

    /* 在手写区: 记录起点并画点 */
    if (is_in_draw_zone(lcd_x, lcd_y)) {
        is_drawing = 1;
        prev_lcd_x = lcd_x;
        prev_lcd_y = lcd_y;

        lcd_to_canvas(lcd_x, lcd_y, &cx, &cy);
        digit_canvas_draw_point(cx, cy, 0xFF);

        /* LCD 上画视觉反馈 */
        LCD_SetTextColor(0xFFFF);
        ILI9341_SetPointPixel(lcd_x, lcd_y);

        LED_GREEN;  /* 触摸指示: 绿色 */
    }
    /* 在按钮区 */
    else if (lcd_y >= BTN_ZONE_Y && lcd_y < BTN_ZONE_Y + BTN_H) {
        if (lcd_x >= BTN_CLEAR_X && lcd_x < BTN_CLEAR_X + BTN_CLEAR_W) {
            btn_clear_pressed = 1;
            draw_button(BTN_CLEAR_X, BTN_ZONE_Y, BTN_CLEAR_W, BTN_H, "Clear", 1);
        } else if (lcd_x >= BTN_OK_X && lcd_x < BTN_OK_X + BTN_OK_W) {
            btn_recognize_pressed = 1;
            draw_button(BTN_OK_X, BTN_ZONE_Y, BTN_OK_W, BTN_H, "OK", 1);
        }
    }
}

/**
 * @brief  触摸移动
 */
void digit_ui_touch_move(uint16_t lcd_x, uint16_t lcd_y)
{
    if (is_drawing && is_in_draw_zone(lcd_x, lcd_y)) {
        uint16_t cx0, cy0, cx1, cy1;

        /* 在画布中画连线 */
        lcd_to_canvas(prev_lcd_x, prev_lcd_y, &cx0, &cy0);
        lcd_to_canvas(lcd_x, lcd_y, &cx1, &cy1);
        digit_canvas_draw_line((int16_t)cx0, (int16_t)cy0, (int16_t)cx1, (int16_t)cy1);

        /* LCD 上画视觉反馈线 */
        lcd_draw_line(prev_lcd_x, prev_lcd_y, lcd_x, lcd_y);

        prev_lcd_x = lcd_x;
        prev_lcd_y = lcd_y;
    }
}

/**
 * @brief  触摸释放
 */
/* ========== 界面管理 ========== */

/**
 * @brief  初始化界面
 */
void digit_ui_init(void)
{
    /* 清屏 */
    LCD_SetBackColor(UI_BG_COLOR);
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    /* 绘制手写区黑底 */
    draw_draw_zone_bg();

    /* 多字模式不画右侧预览/结果区(已被手写区覆盖) */
    if (!is_multi_hanzi) {
        /* 绘制右侧预览区边框 */
        LCD_SetColors(UI_BTN_BORDER, UI_BG_COLOR);
        ILI9341_DrawRectangle(PREVIEW_ZONE_X, PREVIEW_ZONE_Y,
                              PREVIEW_ZONE_W, PREVIEW_ZONE_H, 0);

        /* 绘制结果区标签 */
        LCD_SetFont(&Font8x16);
        LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
        ILI9341_DispString_EN(INFO_ZONE_X, INFO_ZONE_Y, "Result: --");
    }

    /* 绘制底部按钮 */
    draw_all_buttons();

    printf("[UI] Handwriting digit recognition ready\r\n");
    printf("[UI] Model: %s\r\n", digit_model_name(current_model));
}

/**
 * @brief  清除手写区
 */
void digit_ui_clear(void)
{
    /* 汉字模式: 清除轨迹缓冲区 */
    if (current_ui_mode == UI_MODE_HANZI_PC) {
        digit_traj_clear();
    } else {
        digit_canvas_clear();
    }

    /* 清除 LCD 手写区 */
    draw_draw_zone_bg();

    /* 多字模式: 预览/结果区在手写区内, 不单独清 */
    if (!is_multi_hanzi) {
        /* 清除预览区 */
        LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
        ILI9341_DrawRectangle(PREVIEW_ZONE_X + 1, PREVIEW_ZONE_Y + 1,
                              PREVIEW_ZONE_W - 2, PREVIEW_ZONE_H - 2, 1);

        /* 清除结果区 */
        LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
        ILI9341_DrawRectangle(INFO_ZONE_X, INFO_ZONE_Y,
                              70, 140, 1);
    }

    /* 重新绘制文字 (多字模式不画) */
    if (!is_multi_hanzi) {
        LCD_SetFont(&Font8x16);
        LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
        ILI9341_DispString_EN(INFO_ZONE_X, INFO_ZONE_Y, "Result: --");
    }

    printf("[UI] Canvas cleared\r\n");
}

/**
 * @brief  执行识别流程
 */
void digit_ui_recognize(void)
{
    digit_preprocess_info_t info;
    int8_t ret;
    uint32_t t_start, t_end;

    /* 汉字模式: 不跑本地推理, 通知 PC 来取轨迹 */
    if (current_ui_mode == UI_MODE_HANZI_PC) {
        if (digit_traj_get_count() == 0) {
            LCD_SetFont(&Font8x16);
            LCD_SetColors(UI_RESULT_COLOR, UI_BG_COLOR);
            ILI9341_DispString_EN(is_multi_hanzi ? 4 : INFO_ZONE_X,
                                  is_multi_hanzi ? 180 : INFO_ZONE_Y + 16,
                                  "No stroke!");
            return;
        }
        /* 多字模式不显示 Waiting (结果直接覆盖) */
        if (!is_multi_hanzi) {
            LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
            ILI9341_DrawRectangle(INFO_ZONE_X, INFO_ZONE_Y, 70, 40, 1);
            LCD_SetFont(&Font8x16);
            LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
            ILI9341_DispString_EN(INFO_ZONE_X, INFO_ZONE_Y, (char *)"Waiting...");
        }

        hanzi_pc_waiting = 1;
        hanzi_pc_timeout = 0;
        printf("OK HANZI_PENDING\r\n");
        return;
    }

    /* 检查画布是否有笔迹 */
    if (!digit_canvas_has_content()) {
        LCD_SetFont(&Font8x16);
        LCD_SetColors(UI_RESULT_COLOR, UI_BG_COLOR);
        ILI9341_DispString_EN(INFO_ZONE_X, INFO_ZONE_Y + 16, "No input!");
        printf("[UI] Recognition failed: empty canvas\r\n");
        return;
    }

    /* 步骤 1: 预处理 */
    ret = digit_preprocess((const uint8_t(*)[CANVAS_SIZE])canvas_buf,
                           last_input, &info);
    if (ret != 0) {
        printf("[UI] Preprocess failed\r\n");
        return;
    }

    printf("[UI] Preprocess: bbox=(%d,%d,%d,%d) scaled=%dx%d offset=(%d,%d)\r\n",
           info.bbox_x, info.bbox_y, info.bbox_w, info.bbox_h,
           info.scaled_w, info.scaled_h, info.offset_x, info.offset_y);

    /* 步骤 2: 显示预处理预览 */
    digit_ui_show_preview(last_input, 0.3f);

    /* 步骤 3: 推理 (计时) */
    /* 使用 DWT 周期计数器计时 */
    CoreDebug_DEMCR |= CoreDebug_TRCENA;
    DWT_CYCCNT = 0;
    DWT_CTRL |= DWT_CTRL_CYCCNTENA;

    t_start = DWT_CYCCNT;
    digit_inference_run(last_input, current_model, &last_result);
    t_end = DWT_CYCCNT;

    /* 周期转微秒 (SystemCoreClock = 72MHz) */
    last_time_us = (t_end - t_start) / (SystemCoreClock / 1000000);
    last_result.inference_time_us = last_time_us;

    /* 步骤 4: 显示结果 */
    digit_ui_show_result(&last_result);

    /* LED 反馈 */
    LED_PURPLE;  /* 识别完成: 紫色 */

    printf("[UI] Recognized: %d (conf=%.2f%%, model=%s, time=%lu us)\r\n",
           last_result.predicted_label,
           last_result.top_confidences[0] * 100.0f,
           digit_model_name(last_result.model_type),
           last_time_us);
}

/**
 * @brief  显示识别结果
 */
void digit_ui_show_result(const digit_inference_result_t *result)
{
    char buf[32];

    /* 清除之前的结果 (高度不擦底部按钮) */
    LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
    ILI9341_DrawRectangle(INFO_ZONE_X, INFO_ZONE_Y,
                          70, BTN_Y - INFO_ZONE_Y - 2, 1);

    /* 显示识别字符 (大字) */
    LCD_SetFont(&Font24x32);
    LCD_SetColors(UI_RESULT_COLOR, UI_BG_COLOR);
    sprintf(buf, "%c", class_to_label(result->predicted_label));
    ILI9341_DispString_EN(INFO_ZONE_X + 10, INFO_ZONE_Y, buf);

    /* Top-3 信息 */
    LCD_SetFont(&Font8x16);
    LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
    { int i; for (i = 0; i < TOP_K; i++) {
        if (result->model_type == MODEL_EMNIST) {
            sprintf(buf, "Top%d:%c %.0f%%",
                    i + 1,
                    class_to_label(result->top_digits[i]),
                    result->top_confidences[i] * 100.0f);
        } else {
            sprintf(buf, "Top%d:%d %.0f%%",
                    i + 1,
                    result->top_digits[i],
                    result->top_confidences[i] * 100.0f);
        }
        ILI9341_DispString_EN(INFO_ZONE_X, INFO_ZONE_Y + 40 + i * 16, buf);
    }}

    /* 模型和时间 */
    LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
    sprintf(buf, "%s", digit_model_name(result->model_type));
    ILI9341_DispString_EN(INFO_ZONE_X, INFO_ZONE_Y + 95, buf);

    /* 时间省略 (区域让给 Back 按钮) */

    /* 在清除区写个数字提示 */
    LCD_SetColors(UI_RESULT_COLOR, UI_BTN_BG);
    ILI9341_DrawRectangle(BTN_CLEAR_X, BTN_ZONE_Y, BTN_CLEAR_W, BTN_H, 1);
    LCD_SetColors(UI_TEXT_COLOR, UI_RESULT_COLOR);
    ILI9341_DispString_EN(BTN_CLEAR_X + (BTN_CLEAR_W - 5*8)/2,
                          BTN_ZONE_Y + (BTN_H - 16)/2, "Clear");

    /* 识别按钮恢复 */
    LCD_SetColors(UI_TEXT_COLOR, UI_BTN_BG);
    ILI9341_DrawRectangle(BTN_OK_X, BTN_ZONE_Y, BTN_OK_W, BTN_H, 1);
    ILI9341_DispString_EN(BTN_OK_X + (BTN_OK_W - 2*8)/2,
                          BTN_ZONE_Y + (BTN_H - 16)/2, "OK");
}

/**
 * @brief  显示 28×28 预处理预览
 */
void digit_ui_show_preview(const float *input_float, float threshold)
{
    uint8_t x, y;
    uint16_t lx, ly;
    uint16_t px_size = PREVIEW_PIXEL_SIZE;
    uint16_t start_x, start_y;
    float val;

    /* 清除预览区 */
    LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
    ILI9341_DrawRectangle(PREVIEW_ZONE_X + 1, PREVIEW_ZONE_Y + 1,
                          PREVIEW_ZONE_W - 2, PREVIEW_ZONE_H - 2, 1);

    start_x = PREVIEW_ZONE_X + (PREVIEW_ZONE_W - MNIST_SIZE * px_size) / 2;
    start_y = PREVIEW_ZONE_Y + (PREVIEW_ZONE_H - MNIST_SIZE * px_size) / 2;

    for (y = 0; y < MNIST_SIZE; y++) {
        for (x = 0; x < MNIST_SIZE; x++) {
            val = input_float[y * MNIST_SIZE + x];
            lx = start_x + x * px_size;
            ly = start_y + y * px_size;

            if (val > threshold) {
                /* 激活像素: 黑色 */
                LCD_SetColors(UI_DRAW_BG, UI_DRAW_BG);
            } else {
                /* 非激活: 浅灰 */
                LCD_SetColors(0xDEFB, 0xDEFB);
            }
            ILI9341_DrawRectangle(lx, ly, px_size, px_size, 1);
        }
    }
}

/**
 * @brief  切换模型
 */
void digit_ui_set_model(digit_model_type_t model_type)
{
    if (model_type >= MODEL_COUNT)
        return;

    current_model = model_type;
    draw_all_buttons();

    printf("[UI] Model switched to: %s\r\n", digit_model_name(current_model));
}

/**
 * @brief  获取当前模型
 */
digit_model_type_t digit_ui_get_model(void)
{
    return current_model;
}

/**
 * @brief  获取最后一次推理结果
 */
const digit_inference_result_t *digit_ui_get_last_result(void)
{
    return &last_result;
}

/**
 * @brief  获取最后一次预处理输入
 */
const float *digit_ui_get_last_input(void)
{
    return last_input;
}

/**
 * @brief  获取最后一次推理耗时
 */
uint32_t digit_ui_get_last_time_us(void)
{
    return last_time_us;
}

/* ========== 汉字模式 API ========== */

void digit_ui_show_hanzi_result(const char *model,
                                uint8_t gb_chars[][2],
                                const uint8_t *confs,
                                uint8_t count)
{
    uint8_t i;
    char buf[32];
    uint16_t y = INFO_ZONE_Y;

    /* 清除显示区域 */
    LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
    ILI9341_DrawRectangle(INFO_ZONE_X, INFO_ZONE_Y, 70, BTN_Y - INFO_ZONE_Y - 2, 1);

    /* 模型名 (小字) */
    LCD_SetFont(&Font8x16);
    LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
    ILI9341_DispString_EN(INFO_ZONE_X, y, (char *)model);
    y += 18;

    if (count == 0) return;

    /* Top-1 大写汉字 */
    LCD_SetColors(UI_RESULT_COLOR, UI_BG_COLOR);
    ILI9341_DispChar_CH(INFO_ZONE_X, y,
                        ((uint16_t)gb_chars[0][0] << 8) | gb_chars[0][1]);
    y += 20;

    /* Top-5 列表 */
    LCD_SetFont(&Font8x16);
    for (i = 0; i < count && i < 5; i++) {
        LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
        sprintf(buf, "%d. ", i + 1);
        ILI9341_DispString_EN(INFO_ZONE_X, y, buf);

        LCD_SetColors(UI_RESULT_COLOR, UI_BG_COLOR);
        ILI9341_DispChar_CH(INFO_ZONE_X + 18, y,
                            ((uint16_t)gb_chars[i][0] << 8) | gb_chars[i][1]);

        LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
        sprintf(buf, " %u%%", confs[i]);
        ILI9341_DispString_EN(INFO_ZONE_X + 36, y, buf);

        y += 18;
    }

    printf("[UI] Hanzi result from %s: top1_conf=%u%%\r\n", model, confs[0]);
}

void digit_ui_show_pc_disconnected(void)
{
    uint16_t x = is_multi_hanzi ? 4   : INFO_ZONE_X;
    uint16_t y = is_multi_hanzi ? 180 : INFO_ZONE_Y;
    uint16_t w = is_multi_hanzi ? 312 : 70;
    uint16_t h = is_multi_hanzi ? 34  : 40;

    LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
    ILI9341_DrawRectangle(x, y, w, h, 1);

    LCD_SetFont(&Font8x16);
    LCD_SetColors(UI_RESULT_COLOR, UI_BG_COLOR);
    ILI9341_DispString_EN(x, y,      (char *)"PC not");
    ILI9341_DispString_EN(x, y + 18, (char *)"connected");

    printf("[UI] PC disconnected warning\r\n");
}

digit_ui_mode_t digit_ui_get_ui_mode(void)
{
    return current_ui_mode;
}

void digit_ui_show_hanzi_multi_result(const char *model,
                                       uint8_t gb_chars[][2],
                                       const uint8_t *confs,
                                       uint8_t count)
{
    uint8_t i;
    char buf[16];
    uint16_t x = is_multi_hanzi ? 4 : INFO_ZONE_X;
    uint16_t y = is_multi_hanzi ? 175 : INFO_ZONE_Y;

    /* 清除区域 */
    LCD_SetColors(UI_BG_COLOR, UI_BG_COLOR);
    if (is_multi_hanzi) {
        ILI9341_DrawRectangle(0, 173, LCD_X_LENGTH, 42, 1);
    } else {
        ILI9341_DrawRectangle(INFO_ZONE_X, INFO_ZONE_Y, 70, BTN_Y - INFO_ZONE_Y - 2, 1);
    }

    /* 模型名 */
    LCD_SetFont(&Font8x16);
    LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
    ILI9341_DispString_EN(x, y, (char *)model);
    y += 18;

    if (count == 0) return;

    /* 多字结果 (最多6个, 横向排) */
    LCD_SetFont(&Font8x16);
    for (i = 0; i < count && i < 6; i++) {
        LCD_SetColors(UI_RESULT_COLOR, UI_BG_COLOR);
        ILI9341_DispChar_CH(x, y,
                            ((uint16_t)gb_chars[i][0] << 8) | gb_chars[i][1]);
        LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
        sprintf(buf, "%u%% ", confs[i]);
        ILI9341_DispString_EN(x + 18, y, buf);
        x += 56;  /* 每字约 56px */
        if (x > 280) { x = 4; y += 18; }
    }

    printf("[UI] Multi result: %d chars from %s\r\n", count, model);
}

void digit_ui_set_hanzi_pc_result(uint32_t codepoint, float confidence)
{
    hanzi_codepoint = codepoint;
    hanzi_confidence = confidence;
}

uint32_t digit_ui_get_hanzi_codepoint(void)
{
    return hanzi_codepoint;
}

float digit_ui_get_hanzi_confidence(void)
{
    return hanzi_confidence;
}

void digit_ui_show_test_result(const char *name,
                                uint16_t total, uint16_t correct,
                                uint32_t acc_pct, uint32_t avg_us)
{
    char buf[40];
    LCD_SetBackColor(UI_BG_COLOR);
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    /* 标题 */
    LCD_SetFont(&Font16x24);
    LCD_SetColors(UI_BTN_BORDER, UI_BG_COLOR);
    ILI9341_DispString_EN(80, 10, (char *)"Test Result");

    LCD_SetFont(&Font8x16);

    /* 测试集名称 */
    snprintf(buf, sizeof(buf), "Set: %s", name);
    LCD_SetColors(UI_TEXT_COLOR, UI_BG_COLOR);
    ILI9341_DispString_EN(10, 50, buf);

    /* 总数 */
    snprintf(buf, sizeof(buf), "Total: %u", total);
    ILI9341_DispString_EN(10, 72, buf);

    /* 正确数 */
    snprintf(buf, sizeof(buf), "Correct: %u", correct);
    ILI9341_DispString_EN(10, 94, buf);

    /* 准确率 */
    snprintf(buf, sizeof(buf), "Accuracy: %lu.%lu%%",
             (unsigned long)(acc_pct),
             (unsigned long)((correct * 1000UL / total) % 10));
    ILI9341_DispString_EN(10, 116, buf);

    /* 平均推理时间 */
    snprintf(buf, sizeof(buf), "Avg time: %lu us", (unsigned long)avg_us);
    ILI9341_DispString_EN(10, 138, buf);

    printf("[Test] LCD result: %s %u/%u %lu%% %lu us\r\n",
           name, correct, total, (unsigned long)acc_pct, (unsigned long)avg_us);
}

/* ========== 菜单系统接口 ========== */

static void draw_all_buttons(void);
void digit_ui_redraw_buttons(void) {
    btn_clear_pressed = 0;
    btn_recognize_pressed = 0;
    draw_all_buttons();
}

void digit_ui_draw_btn(uint16_t x, uint16_t y, uint16_t w, uint16_t h,
                       const char *text, uint8_t pressed) {
    draw_button(x, y, w, h, text, pressed);
}

void digit_ui_enter_mode(uint8_t mode)
{
    ILI9341_Clear(0, 0, LCD_X_LENGTH, LCD_Y_LENGTH);

    if (mode == 0) {
        /* MNIST */
        is_multi_hanzi = 0;
        current_ui_mode = UI_MODE_DIGIT_LOCAL;
        digit_ui_set_model(MODEL_FNN);
        digit_ui_init();
    } else if (mode == 1) {
        /* EMNIST */
        is_multi_hanzi = 0;
        current_ui_mode = UI_MODE_DIGIT_LOCAL;
        digit_ui_set_model(MODEL_EMNIST);
        digit_ui_init();
    } else if (mode == 2) {
        /* HANZI_PC */
        is_multi_hanzi = 0;
        current_ui_mode = UI_MODE_HANZI_PC;
        digit_ui_init();
    } else {
        /* MULTI_HANZI: 宽画布, 全屏手写 */
        is_multi_hanzi = 1;
        current_ui_mode = UI_MODE_HANZI_PC;
        digit_ui_init();
    }

    /* 绘制返回按钮 */
    digit_ui_draw_return_button();

    /* 重绘底部功能按钮 (清除 + 识别) */
    draw_all_buttons();
}

void digit_ui_draw_return_button(void)
{
    draw_button(BTN_BACK_X, BTN_Y, BTN_BACK_W, BTN_H, "Back", 0);
}

void digit_ui_check_hanzi_pc_timeout(void)
{
    extern volatile uint8_t  hanzi_pc_waiting;
    extern volatile uint16_t hanzi_pc_timeout;
    static uint32_t loop_count = 0;

    if (hanzi_pc_waiting) {
        if (++loop_count >= 800) {
            hanzi_pc_waiting = 0;
            loop_count = 0;
            digit_ui_show_pc_disconnected();
        }
    } else {
        loop_count = 0;
    }
}
