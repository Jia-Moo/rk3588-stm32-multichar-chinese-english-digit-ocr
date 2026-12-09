/**
  ******************************************************************************
  * @file    main.c
  * @author  Handwriting OCR
  * @brief   手写数字识别系统 — 主程序
  * @note    基于野火 F103-指南者 STM32 开发板
  *          使用 ILI9341 LCD + XPT2046 触摸屏
  *          支持单层感知机和两层 FNN 推理
  ******************************************************************************
  */

#include "stm32f10x.h"
#include "./usart/bsp_usart.h"
#include "./lcd/bsp_ili9341_lcd.h"
#include "./lcd/bsp_xpt2046_lcd.h"
#include "./flash/bsp_spi_flash.h"
#include "./led/bsp_led.h"
#include "./digit/digit_ui.h"
#include "./digit/digit_menu.h"
#include "./digit/digit_chat.h"
#include "./digit/digit_serial.h"
#include "./digit/digit_session.h"
#include "./digit/digit_test.h"
#include <string.h>

/**
  * @brief  主函数
  * @retval int
  */
int main(void)
{
    /* 1. LCD 初始化 */
    ILI9341_Init();

    /* 2. 触摸初始化 */
    XPT2046_Init();

    /* 3. 从 Flash 读取校准参数或重新校准 (模式 3) */
    Calibrate_or_Get_TouchParaWithFlash(3, 0);

    /* 4. USART1 初始化 (115200 baud, printf 重定向) */
    USART_Config();

    /* 4b. 使能 USART1 接收中断 (用于串口命令) */
    USART_ITConfig(DEBUG_USARTx, USART_IT_RXNE, ENABLE);
    NVIC_EnableIRQ(DEBUG_USART_IRQ);

    /* 5. LED 初始化 */
    LED_GPIO_Config();

    /* 5b. 初始化 DWT 周期计数器 (用于推理计时) */
    CoreDebug_DEMCR |= CoreDebug_TRCENA;
    DWT_CTRL |= DWT_CTRL_CYCCNTENA;

    /* 6. 开机信息 */
    LED_GREEN
    printf("\r\n");
    printf("========================================\r\n");
    printf("  Handwritten Digit Recognition System\r\n");
    printf("  Handwriting OCR\r\n");
    printf("  STM32F103VE + ILI9341 + XPT2046\r\n");
    printf("  Models: Perceptron (784->10)\r\n");
    printf("          FNN (784->64->10)\r\n");
    printf("  Serial Commands:\r\n");
    printf("    GET_RESULT / GET_IMAGE / GET_SCORE\r\n");
    printf("    CLEAR / RECOGNIZE\r\n");
    printf("========================================\r\n\r\n");

    /* 7. 设置 LCD 扫描模式并初始化 UI */
    ILI9341_GramScan(3);  /* 320x240 横屏 */

    /* 7b. TF卡文件系统初始化 (非致命，失败则聊天无持久化) */
    printf("[Main] Initializing TF card...\r\n");
    chat_fs_init();

    /* 8. 绘制主菜单 */
    digit_menu_init();

    /* 初始化完成 */
    LED_BLUE

    /* 9. 主循环: 轮询触摸 + USART 接收由中断处理 */
    while (1)
    {
        /* 触摸事件轮询 (每约 10ms 检测一次) */
        XPT2046_TouchEvenHandler();

        /* 汉字识别模式: PC 回传超时检测 */
        if (digit_menu_get_state() == MENU_STATE_HANZI ||
            digit_menu_get_state() == MENU_STATE_MULTI_HANZI) {
            digit_ui_check_hanzi_pc_timeout();
        }

        /* 聊天模式: 延迟TF卡写入 + 超时检测 */
        if (digit_menu_get_state() == MENU_STATE_CHAT) {
            digit_chat_poll();
        }

        /* 自动化测试: TF卡批量推理 */
        digit_test_poll();
    }
}

/* ------------------------------------------end of file---------------------------------------- */
