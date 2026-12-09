/**
 ******************************************************************************
 * @file    digit_session.h
 * @brief   手写聊天 — TF卡会话管理
 * @note    每个对话一个 Cxxxxxx.LOG 文件，存储在 /CHAT/ 目录下
 *          INDEX.DAT 保存下一个可用序号
 ******************************************************************************
 */

#ifndef __DIGIT_SESSION_H
#define __DIGIT_SESSION_H

#include "stm32f10x.h"
#include "../fatfs/ff.h"

/* ========== 盘符和路径 ========== */
/* SD卡在 diskio.c 中注册为 ATA=0，使用 "0:" 盘符 */

#define CHAT_DRIVE      "0:"
#define CHAT_DIR        CHAT_DRIVE "/CHAT"
#define CHAT_INDEX_PATH CHAT_DIR "/INDEX.DAT"

/* ========== 文件格式常量 ========== */

/** 每分片最多 hex 字符数 = 28 字节 GB2312 */
#define CHAT_FILE_HEX_PER_LINE  56

/** 文件行最大字节数 (含头部 "U xxxx xxxx " + hex + \r\n) */
#define CHAT_FILE_LINE_MAX      80

/** 魔数 + 版本 */
#define CHAT_FILE_MAGIC         "CHAT01"

/* ========== 会话条目 ========== */

/** 会话列表最大条目数 */
#define SESSION_LIST_MAX        32

/** 文件名最大长度 (含路径) */
#define SESSION_PATH_MAX        48

/**
 * @brief 会话列表条目
 */
typedef struct {
    uint32_t seq;               /**< 序号 (从文件名解析) */
    uint16_t turn_count;        /**< 对话轮数 (统计 UEND 行) */
    uint32_t created_time;      /**< 创建时间戳 (0=无RTC) */
    char     filename[SESSION_PATH_MAX];  /**< 完整路径 */
} session_entry_t;

/* ========== 消息回调 ========== */

/**
 * @brief 消息回调函数类型
 * @param role    'U'=用户, 'A'=AI
 * @param gb      GB2312 字节
 * @param len     字节长度
 */
typedef void (*chat_msg_cb_t)(char role, const uint8_t *gb, uint16_t len);

/* ========== 文件系统 API ========== */

/**
 * @brief  初始化 TF 卡文件系统
 * @note   挂载 SD 卡、创建 /CHAT 目录、加载 INDEX.DAT
 * @retval 0=成功, -1=失败 (SD卡未插入或初始化失败)
 */
int  chat_fs_init(void);

/**
 * @brief  检查 TF 卡是否就绪
 * @retval 1=就绪, 0=未就绪
 */
int  chat_fs_is_ready(void);

/* ========== 会话操作 API ========== */

/**
 * @brief  创建新会话文件
 * @param  out_path: 输出文件完整路径
 * @param  out_seq:  输出分配的序号
 * @retval 0=成功, -1=失败
 * @note   分配序号 → 生成 C%06lu.LOG → FA_CREATE_NEW → 写文件头 → 写 INDEX.DAT
 */
int  chat_session_create(char *out_path, uint32_t *out_seq);

/**
 * @brief  扫描历史会话列表
 * @param  list:       输出条目数组
 * @param  max_items:  最大条目数 (建议 ≤32)
 * @retval 实际条目数, -1=失败
 * @note   遍历 /CHAT/C*.LOG → 解析ID → 统计轮数 → 按 seq 降序排列
 */
int  chat_session_scan(session_entry_t *list, int max_items);

/**
 * @brief  扫描会话文件中的最大 turn_id
 * @param  path:      会话文件路径
 * @param  max_turn:  输出最大 turn_id
 * @retval 0=成功, -1=失败
 */
int  chat_session_scan_max_turn_id(const char *path, uint16_t *max_turn);

/**
 * @brief  删除会话文件
 * @param  path: 会话文件路径
 * @retval 0=成功, -1=失败
 */
int  chat_session_delete(const char *path);

/* ========== 写消息 API ========== */

/**
 * @brief  写入一条消息 (自动分片)
 * @param  path:     会话文件路径
 * @param  role:     'U'=用户, 'A'=AI
 * @param  turn_id:  本轮对话ID (同轮 U/A 共用)
 * @param  gb:       GB2312 字节数据
 * @param  len:      字节长度
 * @retval 0=成功, -1=失败
 * @note   内部: f_open(FA_OPEN_ALWAYS|FA_WRITE) → f_lseek(f_size) → f_write(分片+结束标记) → f_close
 */
int  chat_session_write_msg(const char *path, char role, uint16_t turn_id,
                            const uint8_t *gb, uint16_t len);

/**
 * @brief  一次性写入一轮完整对话 (U + A), 共用一次 open/close
 * @note   消除两次 write_msg 之间的 DMA 竞态导致文件损坏
 */
int  chat_session_write_round(const char *path, uint16_t turn_id,
                              const uint8_t *user_gb, uint16_t user_len,
                              const uint8_t *ai_gb,  uint16_t ai_len);

/* ========== 上下文恢复 API ========== */

/**
 * @brief  加载最近消息 (通过回调)
 * @param  path:      会话文件路径
 * @param  max_msgs:  最多加载的消息数
 * @param  callback:  每条消息的回调
 * @retval 0=成功, -1=失败
 * @note   读取文件 → 解析分片拼回消息 → 逐条回调
 */
int  chat_session_load_recent(const char *path, uint8_t max_msgs,
                              chat_msg_cb_t callback);

/**
 * @brief  发送上下文到 PC
 * @param  path:        会话文件路径
 * @param  max_rounds:  最多发送的轮数
 * @retval 0=成功, -1=失败
 * @note   两遍扫描 → 找最后 max_rounds 轮 → 拼合分片 → 发送 CHAT_CONTEXT_*
 *         CHAT_CONTEXT_BEGIN <N> 的 N 是实际 item 数
 *         每条 hex ≤ 56 字符，适配 160 字节串口缓冲
 */
int  chat_session_send_context(const char *path, uint8_t max_rounds);

#endif /* __DIGIT_SESSION_H */
