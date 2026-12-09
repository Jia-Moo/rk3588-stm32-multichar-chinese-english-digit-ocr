/**
 ******************************************************************************
 * @file    digit_test.h
 * @brief   自动化测试 — TF 卡批量推理与准确率统计
 * @note    测试集放在 TF 卡 /TEST/MNIST/ 和 /TEST/USER/ 目录
 ******************************************************************************
 */

#ifndef __DIGIT_TEST_H
#define __DIGIT_TEST_H

#include "stm32f10x.h"

/* 测试请求来源 */
#define TEST_REQ_NONE   0
#define TEST_REQ_MNIST  1
#define TEST_REQ_USER   2

/* 全局请求标志 (由 serial 命令置位, 主循环 poll 执行) */
extern volatile uint8_t g_test_request;

void digit_test_poll(void);

#endif /* __DIGIT_TEST_H */
