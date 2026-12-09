/**
 ******************************************************************************
 * @file    digit_session.c
 * @brief   手写聊天 — TF卡会话管理实现
 * @note    依赖 FatFs (ff.h)，SD卡驱动 (bsp_sdio_sdcard.h)
 * @note    C90 兼容：所有变量声明在代码块开头
 ******************************************************************************
 */

#include "digit_session.h"
#include "digit_serial.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* ========== 内部状态 ========== */

static FATFS g_chat_fs;
static uint8_t g_fs_ready = 0;
static uint32_t g_next_seq = 1;

/* ========== hex 编码工具 ========== */

static const char hex_chars[] = "0123456789ABCDEF";

static void bytes_to_hex(const uint8_t *data, uint16_t len, char *out)
{
    uint16_t i;
    for (i = 0; i < len; i++) {
        out[i * 2]     = hex_chars[data[i] >> 4];
        out[i * 2 + 1] = hex_chars[data[i] & 0x0F];
    }
}

#define SESSION_MSG_MAX_BYTES  2048u

static uint16_t hex_to_bytes(const char *hex, uint16_t hex_len,
                             uint8_t *out, uint16_t out_max)
{
    uint16_t i, byte_count = 0;
    for (i = 0; i + 1 < hex_len && byte_count < out_max; i += 2) {
        char hi = hex[i], lo = hex[i + 1];
        uint8_t val = 0;
        if (hi >= '0' && hi <= '9') val = (hi - '0') << 4;
        else if (hi >= 'A' && hi <= 'F') val = (hi - 'A' + 10) << 4;
        else if (hi >= 'a' && hi <= 'f') val = (hi - 'a' + 10) << 4;
        else break;
        if (lo >= '0' && lo <= '9') val |= (lo - '0');
        else if (lo >= 'A' && lo <= 'F') val |= (lo - 'A' + 10);
        else if (lo >= 'a' && lo <= 'f') val |= (lo - 'a' + 10);
        else break;
        out[byte_count++] = val;
    }
    return byte_count;
}

/**
 * @brief  返回不切半个汉字的 GB2312 安全前缀长度
 */
static uint16_t gb2312_safe_prefix_len(const uint8_t *buf, uint16_t len)
{
    uint16_t pos, last;
    pos = 0;
    last = 0;
    while (pos < len) {
        if (buf[pos] < 0x80) {
            pos += 1;
            last = pos;
        } else {
            if (pos + 1 >= len) break;  /* 剩半个汉字, 丢弃 */
            pos += 2;
            last = pos;
        }
    }
    return last;
}

/* ========== INDEX.DAT 管理 ========== */

static uint32_t scan_max_session_id(void)
{
    DIR dir;
    FILINFO fno;
    uint32_t max_id = 0;
    uint32_t id;

    if (f_opendir(&dir, CHAT_DIR) != FR_OK) {
        return 0;
    }

    while (f_readdir(&dir, &fno) == FR_OK && fno.fname[0] != 0) {
        if (fno.fattrib & AM_DIR) continue;
        if (sscanf(fno.fname, "C%06lu.LOG", &id) == 1) {
            if (id > max_id) max_id = id;
        }
    }
    f_closedir(&dir);
    return max_id;
}

static int load_index(void)
{
    FIL f;
    char buf[12];
    uint32_t max_id;

    if (f_open(&f, CHAT_INDEX_PATH, FA_READ | FA_OPEN_EXISTING) == FR_OK) {
        if (f_gets(buf, sizeof(buf), &f) != NULL) {
            f_close(&f);
            g_next_seq = (uint32_t)atoi(buf);
            if (g_next_seq == 0) g_next_seq = 1;
            /* 校验: 确保 > 所有已存在的文件序号 */
            max_id = scan_max_session_id();
            if (max_id >= g_next_seq) {
                g_next_seq = max_id + 1;
            }
            printf("[Session] INDEX.DAT loaded, next_seq=%lu\r\n", g_next_seq);
            return 0;
        }
        f_close(&f);
    }

    /* INDEX.DAT 不存在 → 扫描重建 (不写文件, 防 TF 写卡死) */
    max_id = scan_max_session_id();
    g_next_seq = max_id + 1;
    printf("[Session] INDEX.DAT not found, scanned max_id=%lu, next_seq=%lu\r\n",
           max_id, g_next_seq);
    return 0;
}

static void save_index(void)
{
    FIL f;
    if (f_open(&f, CHAT_INDEX_PATH, FA_WRITE | FA_CREATE_ALWAYS) == FR_OK) {
        f_printf(&f, "%06lu\r\n", g_next_seq);
        f_close(&f);
    }
}

/* ========== 文件名生成 ========== */

static void make_session_path(uint32_t seq, char *out, size_t sz)
{
    snprintf(out, sz, CHAT_DIR "/C%06lu.LOG", (unsigned long)seq);
}

/* ========== 文件系统初始化 ========== */

int chat_fs_init(void)
{
    FRESULT res;

    res = f_mount(&g_chat_fs, CHAT_DRIVE, 1);
    if (res == FR_NO_FILESYSTEM) {
        printf("[FatFs] No filesystem, formatting...\r\n");
        res = f_mkfs(CHAT_DRIVE, 0, 0);
        if (res != FR_OK) {
            printf("[FatFs] Format failed (%d)\r\n", res);
            return -1;
        }
        f_mount(NULL, CHAT_DRIVE, 1);
        res = f_mount(&g_chat_fs, CHAT_DRIVE, 1);
    }
    if (res != FR_OK) {
        printf("[FatFs] Mount failed (%d), SD card may not be inserted\r\n", res);
        g_fs_ready = 0;
        return -1;
    }

    res = f_mkdir(CHAT_DIR);
    if (res != FR_OK && res != FR_EXIST) {
        printf("[FatFs] mkdir /CHAT failed (%d)\r\n", res);
    }

    load_index();

    g_fs_ready = 1;
    printf("[FatFs] Ready, next session seq=%lu\r\n", g_next_seq);
    printf("[FatFs] Drive: %s, Dir: %s\r\n", CHAT_DRIVE, CHAT_DIR);
    return 0;
}

int chat_fs_is_ready(void)
{
    return g_fs_ready;
}

/* ========== 会话创建 ========== */

int chat_session_create(char *out_path, uint32_t *out_seq)
{
    FIL f;
    FRESULT res;
    uint32_t seq;
    char path[SESSION_PATH_MAX];

    seq = g_next_seq;
    make_session_path(seq, path, sizeof(path));

    printf("[Session] create: opening %s\r\n", path);
    res = f_open(&f, path, FA_WRITE | FA_CREATE_NEW);
    if (res == FR_EXIST) {
        g_next_seq++;
        printf("[Session] %s exists, trying next=%lu\r\n", path, (unsigned long)g_next_seq);
        seq = g_next_seq;
        make_session_path(seq, path, sizeof(path));
        res = f_open(&f, path, FA_WRITE | FA_CREATE_NEW);
    }
    if (res != FR_OK) {
        printf("[Session] Create failed: %s (%d)\r\n", path, res);
        return -1;
    }
    /* 写一个占位符确保 FAT 分配第一个簇, 空文件 f_write 可能写到非法地址 */
    f_puts("\r\n", &f);
    f_sync(&f);
    printf("[Session] create: file initialized (1st cluster allocated)\r\n");
    f_close(&f);

    g_next_seq = seq + 1;

    if (out_path) {
        strncpy(out_path, path, SESSION_PATH_MAX - 1);
        out_path[SESSION_PATH_MAX - 1] = '\0';
    }
    if (out_seq) *out_seq = seq;

    printf("[Session] Created: %s seq=%lu\r\n", path, (unsigned long)seq);
    return 0;
}

/* ========== 会话扫描 ========== */

int chat_session_scan(session_entry_t *list, int max_items)
{
    DIR dir;
    FILINFO fno;
    int count = 0;
    int i, j;
    uint32_t id;
    session_entry_t *entry;
    FIL f;
    char line[CHAT_FILE_LINE_MAX];

    if (!g_fs_ready) return -1;
    if (f_opendir(&dir, CHAT_DIR) != FR_OK) return -1;

    while (count < max_items) {
        if (f_readdir(&dir, &fno) != FR_OK || fno.fname[0] == 0) break;
        if (fno.fattrib & AM_DIR) continue;

        if (sscanf(fno.fname, "C%06lu.LOG", &id) != 1) continue;

        entry = &list[count];
        entry->seq = id;
        entry->created_time = 0;
        entry->turn_count = 0;
        snprintf(entry->filename, sizeof(entry->filename),
                 CHAT_DIR "/%s", fno.fname);

        if (f_open(&f, entry->filename, FA_READ | FA_OPEN_EXISTING) == FR_OK) {
            {
                uint16_t scan_tid, scan_max;
                scan_max = 0;
                while (f_gets(line, sizeof(line), &f) != NULL) {
                    if ((strncmp(line, "UEND ", 5) == 0 || strncmp(line, "AEND ", 5) == 0)
                        && sscanf(line + 5, "%hu", &scan_tid) == 1) {
                        if (scan_tid > scan_max) scan_max = scan_tid;
                    }
                    if (strncmp(line, "TIME=", 5) == 0) {
                        entry->created_time = (uint32_t)atoi(line + 5);
                    }
                }
                entry->turn_count = scan_max;
            }
            f_close(&f);
        }
        count++;
    }
    f_closedir(&dir);

    for (i = 0; i < count - 1; i++) {
        for (j = i + 1; j < count; j++) {
            if (list[j].seq > list[i].seq) {
                session_entry_t tmp = list[i];
                list[i] = list[j];
                list[j] = tmp;
            }
        }
    }

    printf("[Session] Scanned %d sessions\r\n", count);
    return count;
}

/* ========== 扫描最大 turn_id ========== */

int chat_session_scan_max_turn_id(const char *path, uint16_t *max_turn)
{
    FIL f;
    char line[CHAT_FILE_LINE_MAX];
    uint16_t max_id = 0;
    uint16_t id;

    if (f_open(&f, path, FA_READ | FA_OPEN_EXISTING) != FR_OK) {
        *max_turn = 0;
        return -1;
    }

    while (f_gets(line, sizeof(line), &f) != NULL) {
        if ((strncmp(line, "UEND ", 5) == 0 || strncmp(line, "AEND ", 5) == 0)
            && sscanf(line + 5, "%hu", &id) == 1) {
            if (id > max_id) max_id = id;
        }
    }
    f_close(&f);

    *max_turn = max_id;
    printf("[Session] %s: max_turn_id=%u\r\n", path, max_id);
    return 0;
}

/* ========== 会话删除 ========== */

int chat_session_delete(const char *path)
{
    FRESULT res = f_unlink(path);
    if (res == FR_OK) {
        printf("[Session] Deleted: %s\r\n", path);
        return 0;
    }
    printf("[Session] Delete failed: %s (%d)\r\n", path, res);
    return -1;
}

/* ========== 写一轮完整对话 (U+A 合并写入) ========== */

static int session_write_one_msg_open(FIL *fp, char role,
                                      uint16_t turn_id,
                                      const uint8_t *gb, uint16_t len)
{
    FRESULT res;
    UINT bw;
    uint16_t offset, chunk_len, max_chunk, seq;
    int n;
    char hex_buf[CHAT_FILE_HEX_PER_LINE + 1];
    char line[CHAT_FILE_LINE_MAX];

    if (len == 0) return 0;

    max_chunk = (uint16_t)((sizeof(line) - 16) / 2);
    if (max_chunk > (uint16_t)(CHAT_FILE_HEX_PER_LINE / 2))
        max_chunk = (uint16_t)(CHAT_FILE_HEX_PER_LINE / 2);
    if (max_chunk == 0) return -1;

    seq = 0;
    for (offset = 0; offset < len; offset += chunk_len) {
        chunk_len = len - offset;
        if (chunk_len > max_chunk) chunk_len = max_chunk;
        bytes_to_hex(gb + offset, chunk_len, hex_buf);
        hex_buf[chunk_len * 2] = '\0';
        n = snprintf(line, sizeof(line), "%c %04u %04u %s\r\n",
                     role, (unsigned)turn_id, (unsigned)seq, hex_buf);
        if (n <= 0 || n >= (int)sizeof(line)) return -1;
        res = f_write(fp, line, (UINT)n, &bw);
        if (res != FR_OK || bw != (UINT)n) return -1;
        seq++;
    }
    n = snprintf(line, sizeof(line), "%cEND %04u\r\n",
                 role, (unsigned)turn_id);
    if (n <= 0 || n >= (int)sizeof(line)) return -1;
    res = f_write(fp, line, (UINT)n, &bw);
    if (res != FR_OK || bw != (UINT)n) return -1;
    return 0;
}

int chat_session_write_round(const char *path, uint16_t turn_id,
                             const uint8_t *user_gb, uint16_t user_len,
                             const uint8_t *ai_gb,  uint16_t ai_len)
{
    FIL f;
    FRESULT res;

    res = f_open(&f, path, FA_OPEN_ALWAYS | FA_WRITE);
    if (res != FR_OK) return -1;
    res = f_lseek(&f, f_size(&f));
    if (res != FR_OK) { f_close(&f); return -1; }

    if (user_len > 0 && session_write_one_msg_open(&f, 'U', turn_id, user_gb, user_len) != 0)
        { f_close(&f); return -1; }
    if (ai_len > 0 && session_write_one_msg_open(&f, 'A', turn_id, ai_gb, ai_len) != 0)
        { f_close(&f); return -1; }

    res = f_sync(&f);
    res = f_close(&f);

    printf("[Session] Round saved turn=%u U=%u A=%u\r\n", turn_id, user_len, ai_len);
    return 0;
}

/* ========== 写消息 (分片存储) ========== */

int chat_session_write_msg(const char *path, char role,
                           uint16_t turn_id,
                           const uint8_t *gb, uint16_t len)
{
    FIL f;
    FRESULT res;
    UINT bw;
    uint16_t offset, chunk_len, max_chunk, seq;
    int n;
    char hex_buf[CHAT_FILE_HEX_PER_LINE + 1];
    char line[CHAT_FILE_LINE_MAX];

    if (len == 0) return 0;

    res = f_open(&f, path, FA_OPEN_ALWAYS | FA_WRITE);
    if (res != FR_OK) {
        printf("[Session] Write open failed: %s (%d)\r\n", path, res);
        return -1;
    }
    res = f_lseek(&f, f_size(&f));
    if (res != FR_OK) {
        printf("[Session] lseek failed (%d)\r\n", (int)res);
        f_close(&f);
        return -1;
    }

    /* 安全分片: 确保 snprintf 不超出 line 缓冲
       格式 "A 0001 0000 <hex>\r\n" = 12 + hex_len + 2, 加 \0 共 15 开销 */
    max_chunk = (uint16_t)((sizeof(line) - 16) / 2);
    if (max_chunk > (uint16_t)(CHAT_FILE_HEX_PER_LINE / 2))
        max_chunk = (uint16_t)(CHAT_FILE_HEX_PER_LINE / 2);
    if (max_chunk == 0) { f_close(&f); return -1; }

    printf("[Session] Write: opened, f_size=%lu max_chunk=%u\r\n",
           (unsigned long)f_size(&f), (unsigned)max_chunk);

    seq = 0;
    for (offset = 0; offset < len; offset += chunk_len) {
        chunk_len = len - offset;
        if (chunk_len > max_chunk) chunk_len = max_chunk;
        bytes_to_hex(gb + offset, chunk_len, hex_buf);
        hex_buf[chunk_len * 2] = '\0';
        n = snprintf(line, sizeof(line), "%c %04u %04u %s\r\n",
                     role, (unsigned)turn_id, (unsigned)seq, hex_buf);
        if (n <= 0 || n >= (int)sizeof(line)) {
            printf("[Session] line overflow n=%d\r\n", n);
            f_close(&f); return -1;
        }
        res = f_write(&f, line, (UINT)n, &bw);
        if (res != FR_OK || bw != (UINT)n) { f_close(&f); return -1; }
        seq++;
    }

    n = snprintf(line, sizeof(line), "%cEND %04u\r\n", role, (unsigned)turn_id);
    res = f_write(&f, line, (UINT)n, &bw);
    if (res != FR_OK || bw != (UINT)n) { f_close(&f); return -1; }

    res = f_sync(&f);
    if (res != FR_OK) {
        printf("[Session] sync FAILED (%d)\r\n", (int)res);
    }
    res = f_close(&f);
    if (res != FR_OK) {
        printf("[Session] Write close FAILED (%d)\r\n", (int)res);
        return -1;
    }

    /* 等 SD 卡内部写完成, 防止下次 f_open 读到旧缓冲 (~10ms) */
    {
        volatile uint32_t wait;
        for (wait = 0; wait < 200000; wait++) {}
    }

    printf("[Session] Write %c turn=%u len=%u seqs=%u\r\n",
           role, turn_id, len, seq);
    return 0;
}

/* ========== 加载最近消息 (回调模式) ========== */

typedef struct {
    char     role;
    uint16_t turn_id;
    uint8_t  gb_buf[SESSION_MSG_MAX_BYTES];
    uint16_t gb_len;
    uint8_t  overflow;
} msg_builder_t;

int chat_session_load_recent(const char *path, uint8_t max_msgs,
                             chat_msg_cb_t callback)
{
    FIL f;
    char line[CHAT_FILE_LINE_MAX];
    msg_builder_t current;
    uint8_t loaded = 0;
    int total = 0;
    int skip, skipped;
    int linelen;
    uint16_t tid, seq;
    char *hex_start;
    uint8_t tmp[128];
    uint16_t n;

    if (f_open(&f, path, FA_READ | FA_OPEN_EXISTING) != FR_OK) return -1;

    /* 第一遍: 统计消息数 (不跳头, 文件头行不会匹配 UEND/AEND) */
    f_lseek(&f, 0);
    while (f_gets(line, sizeof(line), &f) != NULL) {
        printf("[Session] load L1: %s\r\n", line);
        if (strncmp(line, "UEND ", 5) == 0 || strncmp(line, "AEND ", 5) == 0) {
            total++;
            printf("[Session] load L1 match! total=%d\r\n", total);
        }
    }

    /* 确定起始位置 */
    skip = (total > max_msgs) ? (total - max_msgs) : 0;
    skipped = 0;

    printf("[Session] load: total=%d skip=%d\r\n", total, skip);

    /* 第二遍: 从文件头重新读 (不跳头) */
    f_lseek(&f, 0);

    memset(&current, 0, sizeof(current));

    while (f_gets(line, sizeof(line), &f) != NULL) {
        linelen = strlen(line);
        while (linelen > 0 && (line[linelen-1] == '\r' || line[linelen-1] == '\n')) {
            line[--linelen] = '\0';
        }

        /* 数据行: U/A turn_id seq hex */
        if ((line[0] == 'U' || line[0] == 'A') && line[1] == ' ') {
            if (sscanf(line + 2, "%hu %hu", &tid, &seq) != 2) continue;

            hex_start = strchr(line + 2, ' ');
            if (hex_start) {
                hex_start = strchr(hex_start + 1, ' ');
                if (hex_start) hex_start++;
            }
            if (!hex_start) continue;

            n = hex_to_bytes(hex_start, strlen(hex_start), tmp, sizeof(tmp));

            current.role = line[0];
            current.turn_id = tid;

            if (current.gb_len + n <= sizeof(current.gb_buf)) {
                memcpy(current.gb_buf + current.gb_len, tmp, n);
                current.gb_len += n;
            } else {
                uint16_t room;
                room = (uint16_t)(sizeof(current.gb_buf) - current.gb_len);
                if (room > 0) {
                    memcpy(current.gb_buf + current.gb_len, tmp, room);
                    current.gb_len += room;
                }
                current.overflow = 1;
            }
        }

        /* 结束标记 */
        if ((strncmp(line, "UEND ", 5) == 0 || strncmp(line, "AEND ", 5) == 0)
            && current.gb_len > 0) {
            if (skipped >= skip) {
                uint16_t safe_len;
                safe_len = gb2312_safe_prefix_len(current.gb_buf, current.gb_len);
                if (current.overflow) {
                    printf("[Session] WARNING: msg truncated role=%c "
                           "turn=%u len=%u max=%u\r\n",
                           current.role, current.turn_id,
                           current.gb_len,
                           (unsigned)sizeof(current.gb_buf));
                }
                if (safe_len > 0) {
                    callback(current.role, current.gb_buf, safe_len);
                    loaded++;
                }
            } else {
                skipped++;
            }
            memset(&current, 0, sizeof(current));
        }
    }

    f_close(&f);
    printf("[Session] Loaded %u recent msgs from %s\r\n", loaded, path);
    return 0;
}

/* ========== 上下文发送到 PC ========== */

#define SESSION_TURN_ID_MAX        64
#define SESSION_CONTEXT_ITEM_MAX    10
#define SESSION_CONTEXT_MSG_MAX    128

int chat_session_send_context(const char *path, uint8_t max_rounds)
{
    FIL f;
    char line[CHAT_FILE_LINE_MAX];
    uint16_t turn_ids[SESSION_TURN_ID_MAX];
    uint16_t turn_id_count, i, tid, start_pos, send_count;
    uint16_t st_count, send_turns[SESSION_CONTEXT_ITEM_MAX];
    uint16_t msg_count, cur_len, item_count;
    uint16_t n, send_len;
    uint16_t msg_lens[SESSION_CONTEXT_ITEM_MAX];
    uint8_t  found, cur_role, in_list;
    uint8_t  msg_buf[SESSION_CONTEXT_ITEM_MAX][SESSION_CONTEXT_MSG_MAX];
    char     msg_roles[SESSION_CONTEXT_ITEM_MAX];
    uint8_t  cur_buf[SESSION_CONTEXT_MSG_MAX];
    uint8_t  tmp[64];
    int      linelen;
    char     role_ch;
    char    *hex_start;
    char     hex_out[CHAT_FILE_HEX_PER_LINE + 1];

    if (f_open(&f, path, FA_READ | FA_OPEN_EXISTING) != FR_OK) return -1;

    memset(cur_buf, 0, sizeof(cur_buf));
    memset(msg_buf, 0, sizeof(msg_buf));
    memset(msg_lens, 0, sizeof(msg_lens));
    memset(msg_roles, 0, sizeof(msg_roles));
    turn_id_count = 0;

    /* 第一遍: 收集所有 turn_id (不跳头) */
    f_lseek(&f, 0);
    while (f_gets(line, sizeof(line), &f) != NULL && turn_id_count < SESSION_TURN_ID_MAX) {
        if (strncmp(line, "UEND ", 5) == 0) {
            if (sscanf(line + 5, "%hu", &tid) == 1) {
                found = 0;
                for (i = 0; i < turn_id_count; i++) {
                    if (turn_ids[i] == tid) { found = 1; break; }
                }
                if (!found) turn_ids[turn_id_count++] = tid;
            }
        }
    }

    /* 计算需要发送的 turn_id 范围 */
    start_pos = 0;
    if (turn_id_count > max_rounds) {
        start_pos = turn_id_count - max_rounds;
    }
    send_count = turn_id_count - start_pos;
    if (send_count == 0) { f_close(&f); return 0; }

    /* 收集要发送的 turn_id 集合 */
    st_count = 0;
    for (i = start_pos; i < turn_id_count && st_count < SESSION_CONTEXT_ITEM_MAX; i++) {
        send_turns[st_count++] = turn_ids[i];
    }

    /* 第二遍: 重新读取文件 (不跳头) */
    f_lseek(&f, 0);

    msg_count = 0;
    cur_role = 0;
    cur_len = 0;
    item_count = 0;

    while (f_gets(line, sizeof(line), &f) != NULL
           && msg_count < SESSION_CONTEXT_ITEM_MAX) {
        linelen = strlen(line);
        while (linelen > 0 && (line[linelen-1] == '\r' || line[linelen-1] == '\n')) {
            line[--linelen] = '\0';
        }

        /* 数据行 */
        if ((line[0] == 'U' || line[0] == 'A') && line[1] == ' ') {
            role_ch = line[0];
            if (sscanf(line + 2, "%hu", &tid) != 1) continue;

            in_list = 0;
            for (i = 0; i < st_count; i++) {
                if (send_turns[i] == tid) { in_list = 1; break; }
            }
            if (!in_list) continue;

            hex_start = strchr(line + 2, ' ');
            if (hex_start) {
                hex_start = strchr(hex_start + 1, ' ');
                if (hex_start) hex_start++;
            }
            if (!hex_start) continue;

            if (cur_role == 0) {
                cur_role = role_ch;
                cur_len = 0;
            }
            if (cur_role != role_ch && cur_len > 0) {
                send_len = (cur_len > 28)
                    ? gb2312_safe_prefix_len(cur_buf, 28)
                    : gb2312_safe_prefix_len(cur_buf, cur_len);
                memcpy(msg_buf[msg_count], cur_buf, send_len);
                msg_lens[msg_count] = send_len;
                msg_roles[msg_count] = (char)cur_role;
                msg_count++;
                cur_role = role_ch;
                cur_len = 0;
            }

            n = hex_to_bytes(hex_start, strlen(hex_start), tmp, sizeof(tmp));
            if (cur_len + n <= sizeof(cur_buf)) {
                memcpy(cur_buf + cur_len, tmp, n);
                cur_len += n;
            }
        }

        /* 结束标记 */
        if ((strncmp(line, "UEND ", 5) == 0 || strncmp(line, "AEND ", 5) == 0)
            && cur_len > 0) {
            if (sscanf(line + 5, "%hu", &tid) == 1) {
                in_list = 0;
                for (i = 0; i < st_count; i++) {
                    if (send_turns[i] == tid) { in_list = 1; break; }
                }
                if (in_list) {
                    send_len = (cur_len > 28)
                        ? gb2312_safe_prefix_len(cur_buf, 28)
                        : gb2312_safe_prefix_len(cur_buf, cur_len);
                    memcpy(msg_buf[msg_count], cur_buf, send_len);
                    msg_lens[msg_count] = send_len;
                    msg_roles[msg_count] = (char)cur_role;
                    msg_count++;
                    item_count++;
                }
            }
            cur_len = 0;
            cur_role = 0;
        }
    }
    f_close(&f);

    if (msg_count == 0) return 0;

    digit_serial_send_chat_context_begin(msg_count);

    for (i = 0; i < msg_count; i++) {
        bytes_to_hex(msg_buf[i], msg_lens[i], hex_out);
        hex_out[msg_lens[i] * 2] = '\0';
        digit_serial_send_chat_context_item(i, msg_roles[i], hex_out);
    }

    digit_serial_send_chat_context_end();

    printf("[Session] Context sent: %u items from %s\r\n", msg_count, path);
    return 0;
}
