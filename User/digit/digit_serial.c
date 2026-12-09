/**
 * @file    digit_serial.c
 * @brief   手写数字识别 — 串口命令协议实现
 * @note    命令以 ASCII 文本形式发送，以 \r\n 结尾
 *          GET_RESULT / GET_IMAGE / GET_SCORE / CLEAR / RECOGNIZE
 */

#include "digit_serial.h"
#include "digit_ui.h"
#include "digit_hanzi.h"
#include "digit_chat.h"
#include "digit_test.h"
#include "../usart/bsp_usart.h"
#include <stdio.h>
#include <string.h>

/* ========== 环形接收缓冲区 ========== */

#define SERIAL_RX_BUF_SIZE  160

static char   serial_rx_buf[SERIAL_RX_BUF_SIZE];
static uint8_t serial_rx_idx = 0;

/* PC 回传超时检测 */
volatile uint8_t  hanzi_pc_waiting    = 0;
volatile uint16_t hanzi_pc_timeout    = 0;
volatile uint8_t  hanzi_pc_timeout_flag = 0;

/* ========== 命令解析 ========== */

/**
 * @brief  解析命令字符串
 */
static digit_cmd_type_t parse_command(const char *cmd)
{
    if (strncmp(cmd, "GET_RESULT", 10) == 0)  return DIGIT_CMD_GET_RESULT;
    if (strncmp(cmd, "GET_IMAGE", 9) == 0)   return DIGIT_CMD_GET_IMAGE;
    if (strncmp(cmd, "GET_SCORE", 9) == 0)   return DIGIT_CMD_GET_SCORE;
    if (strncmp(cmd, "CLEAR", 5) == 0)       return DIGIT_CMD_CLEAR;
    if (strncmp(cmd, "RECOGNIZE", 9) == 0)   return DIGIT_CMD_RECOGNIZE;
    if (strncmp(cmd, "GET_TRAJECTORY", 14) == 0) return DIGIT_CMD_GET_TRAJECTORY;
    if (strncmp(cmd, "HANZI_MULTI_RESULT", 18) == 0) return DIGIT_CMD_HANZI_RESULT;
    if (strncmp(cmd, "HANZI_RESULT", 12) == 0)   return DIGIT_CMD_HANZI_RESULT;
    if (strncmp(cmd, "IME_RESULT", 10) == 0)     return DIGIT_CMD_IME_RESULT;
    if (strncmp(cmd, "CHAT_REPLY_CHUNK", 16) == 0) return DIGIT_CMD_CHAT_REPLY;
    if (strncmp(cmd, "CHAT_REPLY_END", 14) == 0)  return DIGIT_CMD_CHAT_REPLY;
    if (strncmp(cmd, "CHAT_REPLY_BEGIN", 16) == 0) return DIGIT_CMD_CHAT_REPLY;
    if (strncmp(cmd, "CHAT_REPLY_ERROR", 16) == 0) return DIGIT_CMD_CHAT_REPLY;
    if (strncmp(cmd, "TEST_MNIST", 10) == 0)      return DIGIT_CMD_TEST_MNIST;
    if (strncmp(cmd, "TEST_USER", 9) == 0)        return DIGIT_CMD_TEST_USER;
    return DIGIT_CMD_UNKNOWN;
}

/* ========== 外部 API ========== */

/**
 * @brief  接收串口字符 (由 USART1 中断调用)
 * @note   禁止在 ISR 内调用 printf, 会阻塞 UART TX 导致 RX 丢字节
 */
void digit_serial_rx_char(uint8_t c)
{
    /* 忽略单独的 \n */
    if (c == '\n')
        return;

    /* 检测命令结束符 \r */
    if (c == '\r') {
        if (serial_rx_idx > 0) {
            digit_cmd_type_t cmd;
            serial_rx_buf[serial_rx_idx] = '\0';
            cmd = parse_command(serial_rx_buf);
            digit_serial_handle_cmd(cmd);
            serial_rx_idx = 0;
        }
        return;
    }

    /* 存入缓冲区 */
    if (serial_rx_idx < SERIAL_RX_BUF_SIZE - 1) {
        serial_rx_buf[serial_rx_idx++] = (char)c;
    }
}

/**
 * @brief  处理解析后的命令
 */
void digit_serial_handle_cmd(digit_cmd_type_t cmd)
{
    switch (cmd) {
        case DIGIT_CMD_GET_RESULT: {
            const digit_inference_result_t *res = digit_ui_get_last_result();
            if (res != NULL) {
                digit_serial_send_result(res);
            } else {
                printf("ERROR NO_RESULT\r\n");
            }
            break;
        }

        case DIGIT_CMD_GET_IMAGE: {
            const float *input = digit_ui_get_last_input();
            if (input != NULL) {
                digit_serial_send_image(input);
            } else {
                printf("ERROR NO_IMAGE\r\n");
            }
            break;
        }

        case DIGIT_CMD_GET_SCORE: {
            const digit_inference_result_t *res = digit_ui_get_last_result();
            if (res != NULL) {
                digit_serial_send_scores(res->all_scores,
                    model_num_classes(res->model_type));
            } else {
                printf("ERROR NO_RESULT\r\n");
            }
            break;
        }

        case DIGIT_CMD_CLEAR:
            digit_ui_clear();
            printf("OK CLEAR\r\n");
            break;

        case DIGIT_CMD_RECOGNIZE:
            digit_ui_recognize();
            digit_serial_send_result(digit_ui_get_last_result());
            break;

        case DIGIT_CMD_GET_TRAJECTORY: {
            const traj_point_t *traj = digit_traj_get_buffer();
            uint16_t cnt = digit_traj_get_count();
            if (traj != NULL && cnt > 0) {
                digit_serial_send_trajectory(traj, cnt);
            } else {
                printf("ERROR NO_TRAJECTORY\r\n");
            }
            break;
        }

        case DIGIT_CMD_HANZI_RESULT:
            if (strncmp(serial_rx_buf, "HANZI_MULTI_RESULT", 18) == 0)
                digit_serial_recv_hanzi_multi_result(serial_rx_buf);
            else
                digit_serial_recv_hanzi_result(serial_rx_buf);
            break;

        case DIGIT_CMD_IME_RESULT:
            digit_serial_recv_ime_result(serial_rx_buf);
            break;

        case DIGIT_CMD_CHAT_REPLY:
            digit_serial_recv_chat_reply(serial_rx_buf);
            break;

        case DIGIT_CMD_TEST_MNIST:
            g_test_request = TEST_REQ_MNIST;
            break;

        case DIGIT_CMD_TEST_USER:
            g_test_request = TEST_REQ_USER;
            break;

        default:
            printf("ERROR UNKNOWN_CMD [%s]\r\n", serial_rx_buf);
            break;
    }
}

/**
 * @brief  接收并解析 PC 回传的汉字识别结果
 *         格式: HANZI_RESULT <model> <gb_hex1> <conf1> ... <gb_hex5> <conf5>
 */
void digit_serial_recv_hanzi_result(char *line)
{
    uint8_t gb_chars[5][2];
    uint8_t confs[5];
    char model[32];
    char *p = line;
    int i, parsed;

    /* 收到回传, 取消超时 */
    hanzi_pc_waiting = 0;
    hanzi_pc_timeout = 0;

    /* 跳过 "HANZI_RESULT " 前缀 */
    p = strchr(line, ' ');
    if (p == NULL) return;
    p++;

    /* 解析模型名 (空格截止) */
    {
        char *sp = strchr(p, ' ');
        int len;
        if (sp == NULL) return;
        len = sp - p;
        if (len > 30) len = 30;
        memcpy(model, p, len);
        model[len] = '\0';
        p = sp + 1;
    }

    /* 解析 5 组 GB2312_hex + conf% */
    for (i = 0; i < 5; i++) {
        uint32_t hex_val, conf_val;
        char hex_str[5];

        /* 跳过空格 */
        while (*p == ' ') p++;

        /* 读 4 字符 hex GB2312 码 */
        if (p[0] == '\0' || p[1] == '\0' || p[2] == '\0' || p[3] == '\0') break;
        hex_str[0] = p[0]; hex_str[1] = p[1];
        hex_str[2] = p[2]; hex_str[3] = p[3];
        hex_str[4] = '\0';
        p += 4;

        parsed = sscanf(hex_str, "%lx", &hex_val);
        if (parsed != 1) break;
        gb_chars[i][0] = (uint8_t)((hex_val >> 8) & 0xFF);
        gb_chars[i][1] = (uint8_t)(hex_val & 0xFF);

        /* 跳过空格, 读整数百分比 */
        while (*p == ' ') p++;
        parsed = sscanf(p, "%u", &conf_val);
        if (parsed != 1) break;
        confs[i] = (uint8_t)(conf_val > 100 ? 100 : conf_val);

        /* 跳到下一个空格 */
        while (*p != ' ' && *p != '\0') p++;
    }

    if (i > 0) {
        digit_ui_show_hanzi_result(model, gb_chars, confs, (uint8_t)i);
    }
}

void digit_serial_recv_chat_reply(char *line)
{
    char *p;

    if (strncmp(line, "CHAT_REPLY_BEGIN", 16) == 0) {
        digit_chat_reply_begin();
        return;
    }
    if (strncmp(line, "CHAT_REPLY_END", 14) == 0) {
        digit_chat_on_reply_chunk(NULL, 0, 1);
        return;
    }
    if (strncmp(line, "CHAT_REPLY_ERROR", 16) == 0) {
        digit_chat_on_reply_error();
        return;
    }

    /* CHAT_REPLY_CHUNK <id> <seq> <hex> — skip header tokens */
    p = strchr(line, ' ');
    if (p == NULL) return;
    p = strchr(p + 1, ' ');
    if (p == NULL) return;
    p = strchr(p + 1, ' ');
    if (p == NULL) return;
    p++;

    if (*p) {
        uint8_t buf[64];
        uint16_t len = 0, i;
        for (i = 0; p[i] && p[i] != '\r' && p[i] != '\n' && len < 64; i += 2) {
            uint32_t byte_val;
            char hex[3];
            hex[0] = p[i]; hex[1] = p[i+1]; hex[2] = '\0';
            if (sscanf(hex, "%2x", &byte_val) == 1)
                buf[len++] = (uint8_t)byte_val;
        }
        if (len > 0)
            digit_chat_on_reply_chunk(buf, len, 0);
    }
}

void digit_serial_recv_ime_result(char *line)
{
    uint8_t gb_chars[5][2];
    uint8_t confs[5];
    char *p = line;
    int i, count;

    hanzi_pc_waiting = 0;
    hanzi_pc_timeout = 0;

    /* skip "IME_RESULT " */
    p = strchr(line, ' ');
    if (p == NULL) return;
    p++;

    /* count */
    while (*p == ' ') p++;
    count = (int)(p[0] - '0');
    if (count < 1 || count > 5) return;
    p += 2;

    for (i = 0; i < count; i++) {
        uint32_t hex_val, conf_val;
        char hex_str[5];
        while (*p == ' ') p++;
        if (p[0]=='\0'||p[1]=='\0'||p[2]=='\0'||p[3]=='\0') break;
        hex_str[0]=p[0]; hex_str[1]=p[1]; hex_str[2]=p[2]; hex_str[3]=p[3]; hex_str[4]='\0'; p+=4;
        if (sscanf(hex_str, "%lx", &hex_val) != 1) break;
        gb_chars[i][0] = (uint8_t)((hex_val >> 8) & 0xFF);
        gb_chars[i][1] = (uint8_t)(hex_val & 0xFF);
        while (*p == ' ') p++;
        if (sscanf(p, "%u", &conf_val) != 1) break;
        confs[i] = (uint8_t)(conf_val > 100 ? 100 : conf_val);
        while (*p != ' ' && *p != '\0') p++;
    }
    if (i > 0) {
        extern void digit_chat_on_ime_result(uint8_t[][2], const uint8_t*, uint8_t);
        digit_chat_on_ime_result(gb_chars, confs, (uint8_t)i);
    }
}

void digit_serial_recv_hanzi_multi_result(char *line)
{
    uint8_t gb_chars[6][2];
    uint8_t confs[6];
    char model[32];
    char *p = line;
    int count, i, parsed;
    uint32_t n;

    hanzi_pc_waiting = 0;
    hanzi_pc_timeout = 0;

    /* 跳过 "HANZI_MULTI_RESULT " */
    p = strchr(line, ' ');
    if (p == NULL) return;
    p++;

    /* 解析模型名 */
    {
        char *sp = strchr(p, ' ');
        int len;
        if (sp == NULL) return;
        len = sp - p;
        if (len > 30) len = 30;
        memcpy(model, p, len);
        model[len] = '\0';
        p = sp + 1;
    }

    /* 解析字数 n */
    while (*p == ' ') p++;
    parsed = sscanf(p, "%u", &n);
    if (parsed != 1 || n == 0) return;
    count = (int)(n > 6 ? 6 : n);
    while (*p != ' ' && *p != '\0') p++;

    for (i = 0; i < count; i++) {
        uint32_t hex_val, conf_val;
        char hex_str[5];
        while (*p == ' ') p++;
        if (p[0]=='\0'||p[1]=='\0'||p[2]=='\0'||p[3]=='\0') break;
        hex_str[0]=p[0]; hex_str[1]=p[1]; hex_str[2]=p[2]; hex_str[3]=p[3]; hex_str[4]='\0';
        p+=4;
        if (sscanf(hex_str, "%lx", &hex_val) != 1) break;
        gb_chars[i][0] = (uint8_t)((hex_val >> 8) & 0xFF);
        gb_chars[i][1] = (uint8_t)(hex_val & 0xFF);
        while (*p == ' ') p++;
        if (sscanf(p, "%u", &conf_val) != 1) break;
        confs[i] = (uint8_t)(conf_val > 100 ? 100 : conf_val);
        while (*p != ' ' && *p != '\0') p++;
    }

    if (i > 0) {
        digit_ui_show_hanzi_multi_result(model, gb_chars, confs, (uint8_t)i);
    }
}

/**
 * @brief  发送识别结果
 */
void digit_serial_send_result(const digit_inference_result_t *result)
{
    printf("RESULT label=%d,char=%c,conf=%.4f,model=%d,time_us=%lu\r\n",
           result->predicted_label,
           class_to_label(result->predicted_label),
           result->top_confidences[0],
           (int)result->model_type,
           result->inference_time_us);
}

/**
 * @brief  发送 28×28 图像数据
 */
void digit_serial_send_image(const float *input_float)
{
    int i;
    printf("IMAGE ");
    for (i = 0; i < MNIST_INPUT_DIM; i++) {
        printf("%.4f", input_float[i]);
        if (i < MNIST_INPUT_DIM - 1) {
            printf(",");
        }
    }
    printf("\r\n");
}

/**
 * @brief  发送汉字轨迹二进制帧 (ASCII头 + 二进制体)
 */
void digit_serial_send_trajectory(const traj_point_t *points, uint16_t count)
{
    uint16_t i;
    printf("TRAJ %u\r\n", count);
    for (i = 0; i < count; i++) {
        USART_SendData(DEBUG_USARTx, (uint8_t)(points[i].lcd_x & 0xFF));
        while (USART_GetFlagStatus(DEBUG_USARTx, USART_FLAG_TXE) == RESET);
        USART_SendData(DEBUG_USARTx, (uint8_t)((points[i].lcd_x >> 8) & 0xFF));
        while (USART_GetFlagStatus(DEBUG_USARTx, USART_FLAG_TXE) == RESET);
        USART_SendData(DEBUG_USARTx, (uint8_t)(points[i].lcd_y & 0xFF));
        while (USART_GetFlagStatus(DEBUG_USARTx, USART_FLAG_TXE) == RESET);
        USART_SendData(DEBUG_USARTx, (uint8_t)((points[i].lcd_y >> 8) & 0xFF));
        while (USART_GetFlagStatus(DEBUG_USARTx, USART_FLAG_TXE) == RESET);
        USART_SendData(DEBUG_USARTx, points[i].pen_state);
        while (USART_GetFlagStatus(DEBUG_USARTx, USART_FLAG_TXE) == RESET);
    }
}

/**
 * @brief  发送 10 类得分
 */
void digit_serial_send_scores(const float *scores, uint8_t num_classes)
{
    uint8_t i;
    printf("SCORE ");
    for (i = 0; i < num_classes; i++) {
        printf("%d=%.4f", i, scores[i]);
        if (i < num_classes - 1) {
            printf(",");
        }
    }
    printf("\r\n");
}

/* ========== 聊天上下文同步发送函数 (STM32→PC) ========== */

void digit_serial_send_chat_session_new(void)
{
    printf("CHAT_SESSION_NEW\r\n");
}

void digit_serial_send_chat_context_begin(uint16_t count)
{
    printf("CHAT_CONTEXT_BEGIN %u\r\n", count);
}

void digit_serial_send_chat_context_item(uint16_t idx, char role, const char *hex)
{
    printf("CHAT_CONTEXT_ITEM %u %c %s\r\n", idx, role, hex);
}

void digit_serial_send_chat_context_end(void)
{
    printf("CHAT_CONTEXT_END\r\n");
}
