/**
 ******************************************************************************
 * @file    digit_test.c
 * @brief   自动化测试 — SD 卡批量推理与准确率统计
 * @note    逐张读 raw 文件 -> 推理 -> 对比标签 -> 统计准确率
 *          所有操作在主循环 poll 中执行, 不在 ISR 内
 ******************************************************************************
 */

#include "digit_test.h"
#include "digit_inference.h"
#include "digit_model.h"
#include "digit_ui.h"
#include "../fatfs/ff.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* DWT cycle counter — 直接访问寄存器, 避免依赖 core_cm3.h 可见性 */
#define DWT_CYCCNT_ADDR  ((volatile uint32_t *)0xE0001004)
extern uint32_t SystemCoreClock;

/* ========== 常量 ========== */

#define TEST_RAW_SIZE       784
#define TEST_DRIVE          "0:"
#define TEST_DIR_MNIST      TEST_DRIVE "/TEST/MNIST"
#define TEST_DIR_USER       TEST_DRIVE "/TEST/USER"

/* ========== 全局状态 ========== */

volatile uint8_t g_test_request = TEST_REQ_NONE;

static uint8_t  g_test_busy = 0;

/* 逐张复用的 raw buffer, float[784] 复用 digit_ui_get_last_input() */
static uint8_t  s_raw[TEST_RAW_SIZE];

/* ========== 工具函数 ========== */

/**
 * @brief  检查是否为 .raw / .RAW 文件
 */
static uint8_t is_raw_ext(const char *name)
{
    const char *dot;
    dot = strrchr(name, '.');
    if (dot == NULL) return 0;
    return ((dot[1] == 'R' || dot[1] == 'r') &&
            (dot[2] == 'A' || dot[2] == 'a') &&
            (dot[3] == 'W' || dot[3] == 'w') &&
             dot[4] == '\0');
}

/**
 * @brief  从 "prefix_idx_label.raw" 中解析标签
 *         取最后一个 '_' 后的一个字符, 只支持 0-9
 */
static int parse_label(const char *name)
{
    const char *p;
    char c;
    p = strrchr(name, '_');
    if (p == NULL) return -1;
    p++;
    c = *p;
    if (c >= '0' && c <= '9') return (int)(c - '0');
    return -1;
}

/**
 * @brief  排序用的简易比较 (用于冒泡, 按文件名字典序)
 */
static void sort_filenames(char names[][13], int count)
{
    int i, j;
    char tmp[13];
    for (i = 0; i < count - 1; i++) {
        for (j = i + 1; j < count; j++) {
            if (strcmp(names[i], names[j]) > 0) {
                memset(tmp, 0, sizeof(tmp));
                strcpy(tmp, names[i]);
                strcpy(names[i], names[j]);
                strcpy(names[j], tmp);
            }
        }
    }
}

/* ========== 核心: 运行测试 ========== */

void digit_test_run(uint8_t test_type)
{
    DIR dir;
    FILINFO fno;
    FIL f;
    const char *dir_path;
    char names[100][13];  /* 8.3 文件名 + \0 = 最多 13 字节, 最多 100 张 */
    int file_count;
    int idx;
    uint32_t total_infer_us;
    uint16_t total, correct;
    uint16_t label, pred;
    FRESULT res;
    UINT br;
    digit_inference_result_t result;
    uint32_t t0, t1;

    /* 1. 选目录 */
    dir_path = (test_type == TEST_REQ_MNIST) ? TEST_DIR_MNIST : TEST_DIR_USER;

    printf("[Test] Scanning %s ...\r\n", dir_path);
    res = f_opendir(&dir, dir_path);
    if (res != FR_OK) {
        printf("[Test] opendir failed (%d)\r\n", res);
        return;
    }

    /* 2. 收集 .raw 文件名 */
    file_count = 0;
    while (file_count < 100) {
        res = f_readdir(&dir, &fno);
        if (res != FR_OK || fno.fname[0] == 0) break;
        if (fno.fattrib & AM_DIR) continue;
        if (!is_raw_ext(fno.fname)) continue;
        if (strlen(fno.fname) >= sizeof(names[0])) continue;
        strcpy(names[file_count], fno.fname);
        file_count++;
    }
    f_closedir(&dir);

    if (file_count == 0) {
        printf("[Test] No .raw files found\r\n");
        return;
    }

    /* 按文件名排序, 确保每次结果一致 */
    sort_filenames(names, file_count);
    printf("[Test] Found %d .raw files\r\n", file_count);

    /* 3. 逐张推理 */
    total = 0;
    correct = 0;
    total_infer_us = 0;

    for (idx = 0; idx < file_count; idx++) {
        char full_path[48];

        /* 解析标签 */
        label = (uint16_t)parse_label(names[idx]);
        if (label > 9 && test_type == TEST_REQ_MNIST) {
            printf("[Test] Skip %s: label %d out of range\r\n", names[idx], label);
            continue;
        }

        /* 建完整路径 */
        snprintf(full_path, sizeof(full_path), "%s/%s", dir_path, names[idx]);

        /* 读 raw 文件 (28x28 = 784 bytes) */
        res = f_open(&f, full_path, FA_READ | FA_OPEN_EXISTING);
        if (res != FR_OK) {
            printf("[Test] open failed: %s (%d)\r\n", full_path, res);
            continue;
        }
        br = 0;
        f_read(&f, s_raw, TEST_RAW_SIZE, &br);
        f_close(&f);

        if (br < TEST_RAW_SIZE) {
            printf("[Test] short read: %s (%u/%d bytes)\r\n",
                   full_path, br, TEST_RAW_SIZE);
            continue;
        }

        /* uint8 -> float (复用现有推理缓冲, 不新开 784 float) */
        {
            float *input;
            uint16_t k;
            input = (float *)digit_ui_get_last_input();
            for (k = 0; k < TEST_RAW_SIZE; k++) {
                input[k] = (float)s_raw[k] / 255.0f;
            }

            /* 纯推理计时 (DWT cycle counter) */
            {
                uint32_t cycles;
                t0 = *DWT_CYCCNT_ADDR;
                digit_inference_run(input, MODEL_FNN, &result);
                t1 = *DWT_CYCCNT_ADDR;
                cycles = (t1 > t0) ? (t1 - t0) : 0;
                if (SystemCoreClock > 0) {
                    total_infer_us += (cycles * 1000000UL) / SystemCoreClock;
                }
            }
        }

        pred = result.predicted_label;
        total++;
        if (pred == label) correct++;

        printf("TEST_DETAIL %u %u %u %s\r\n",
               (unsigned)idx, (unsigned)label, (unsigned)pred,
               (pred == label) ? "ok" : "FAIL");
        printf("TEST_PROGRESS %u %u\r\n", (unsigned)(idx + 1), (unsigned)file_count);
    }

    /* 4. 输出结果 */
    if (total > 0) {
        uint32_t avg_us;
        uint32_t acc_pct;
        const char *model_name;

        avg_us = total_infer_us / total;
        acc_pct = (uint32_t)((uint64_t)correct * 100ULL / total);
        model_name = (test_type == TEST_REQ_MNIST) ? "MNIST" : "USER";

        printf("TEST_RESULT %s %u %u %lu %lu\r\n",
               model_name, (unsigned)total, (unsigned)correct,
               (unsigned long)acc_pct, (unsigned long)avg_us);

        /* LCD 显示 */
        digit_ui_show_test_result(model_name, total, correct, acc_pct, avg_us);
    }
}

/* ========== 主循环 poll ========== */

void digit_test_poll(void)
{
    uint8_t req;

    if (g_test_busy) return;
    if (g_test_request == TEST_REQ_NONE) return;

    req = g_test_request;
    g_test_request = TEST_REQ_NONE;
    g_test_busy = 1;

    switch (req) {
    case TEST_REQ_MNIST:
    case TEST_REQ_USER:
        digit_test_run(req);
        break;
    default:
        break;
    }

    g_test_busy = 0;
}
