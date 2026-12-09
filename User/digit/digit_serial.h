/**
 * @file    digit_serial.h
 * @brief   手写数字识别 — 串口命令协议
 * @note    支持 PC 上位机通过串口控制识别过程
 *          USART1, 115200 baud, 8N1
 */

#ifndef __DIGIT_SERIAL_H
#define __DIGIT_SERIAL_H

#include "stm32f10x.h"
#include "digit_model.h"
#include "digit_hanzi.h"

/* ========== 命令枚举 ========== */

typedef enum {
    DIGIT_CMD_NONE = 0,
    DIGIT_CMD_GET_RESULT,
    DIGIT_CMD_GET_IMAGE,
    DIGIT_CMD_GET_SCORE,
    DIGIT_CMD_CLEAR,
    DIGIT_CMD_RECOGNIZE,
    DIGIT_CMD_GET_TRAJECTORY,
    DIGIT_CMD_HANZI_RESULT,
    DIGIT_CMD_IME_RESULT,
    DIGIT_CMD_CHAT_REPLY,
    DIGIT_CMD_TEST_MNIST,
    DIGIT_CMD_TEST_USER,
    DIGIT_CMD_UNKNOWN
} digit_cmd_type_t;

/* ========== API 函数 ========== */

/**
 * @brief  串口接收字符处理 (在 USART 中断中调用)
 * @param  c: 接收到的字符
 * @note   内部维护环形缓冲区，检测到 \r\n 时解析命令
 */
void digit_serial_rx_char(uint8_t c);

/**
 * @brief  处理解析后的串口命令
 * @param  cmd: 命令类型
 */
void digit_serial_handle_cmd(digit_cmd_type_t cmd);

/**
 * @brief  发送识别结果 (响应 GET_RESULT / RECOGNIZE)
 * @param  result: 推理结果
 */
void digit_serial_send_result(const digit_inference_result_t *result);

/**
 * @brief  发送 28×28 图像数据 (响应 GET_IMAGE)
 * @param  input_float: 784 个归一化 float
 */
void digit_serial_send_image(const float *input_float);

/**
 * @brief  发送 10 类得分 (响应 GET_SCORE)
 * @param  scores: 10 个类别的概率
 */
void digit_serial_send_scores(const float *scores, uint8_t num_classes);
void digit_serial_send_trajectory(const traj_point_t *points, uint16_t count);

/* PC 回传汉字结果解析 */
void digit_serial_recv_hanzi_result(char *line);
void digit_serial_recv_hanzi_multi_result(char *line);
void digit_serial_recv_ime_result(char *line);
void digit_serial_recv_chat_reply(char *line);

/* PC 超时检测 (SysTick 中递增, 主循环检查) */
extern volatile uint8_t  hanzi_pc_waiting;
extern volatile uint16_t hanzi_pc_timeout;
extern volatile uint8_t  hanzi_pc_timeout_flag;

/* ========== 聊天上下文同步发送函数 (STM32→PC) ========== */

/**
 * @brief  发送 CHAT_SESSION_NEW — 通知PC新建会话
 */
void digit_serial_send_chat_session_new(void);

/**
 * @brief  发送 CHAT_CONTEXT_BEGIN <count> — 上下文传输开始
 * @param  count: 即将发送的消息条目数
 */
void digit_serial_send_chat_context_begin(uint16_t count);

/**
 * @brief  发送 CHAT_CONTEXT_ITEM <idx> <role> <hex> — 一条上下文消息
 * @param  idx:  索引
 * @param  role: 'U'=用户, 'A'=AI
 * @param  hex:  GB2312 hex 字符串 (≤56字符)
 */
void digit_serial_send_chat_context_item(uint16_t idx, char role, const char *hex);

/**
 * @brief  发送 CHAT_CONTEXT_END — 上下文传输完毕
 */
void digit_serial_send_chat_context_end(void);

#endif /* __DIGIT_SERIAL_H */
