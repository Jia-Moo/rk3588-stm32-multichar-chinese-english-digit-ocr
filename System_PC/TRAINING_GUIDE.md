# CASIA 汉字识别训练指南

## 环境激活

```powershell
cd System_PC
.\casia_venv\Scripts\Activate.ps1
```

---

## 数据集预处理

### 1. 下载 CASIA 数据

从 http://www.nlpr.ia.ac.cn/databases/handwriting/Download.html 注册下载。

**离线图像 (HWDB)**：`HWDB1.0-1.2` .gnt 文件，放在 `CASIA_DATA/`
**在线轨迹 (OLHWDB)**：`OLHWDB1.0-1.2` .pot 文件，放在 `OLHWDB_DATA/`

### 2. 解压 + 预处理

```powershell
# OLHWDB (推荐 — STM32 触屏渲染管线一致)
Expand-Archive OLHWDB_DATA/*.zip OLHWDB_DATA/extracted
python prepare_olhwdb.py --pot_dir OLHWDB_DATA/extracted --out_dir olhwdb_processed

# HWDB (纸张扫描图 — 备用)
Expand-Archive CASIA_DATA/*.zip CASIA_DATA/extracted
python prepare_casia.py --hwdb_dir CASIA_DATA/extracted --out_dir casia_processed
```

---

## 训练指令

### 从头训练 (首次)

```powershell
python train_casia.py --data_dir olhwdb_processed --model_dir model_data_olhwdb --no_resume
```

### 中断后继续

```powershell
python train_casia.py --data_dir olhwdb_processed --model_dir model_data_olhwdb
```

### 从已有模型微调 (小学习率)

```powershell
python train_casia.py --data_dir olhwdb_processed --model_dir model_data_olhwdb `
    --finetune_from model_data_olhwdb/hanzi_resnet18.pth --lr 0.001 --epochs 10 --no_resume
```

### 快速测试 (3 epoch)

```powershell
python train_casia.py --data_dir olhwdb_processed --model_dir model_data_test --epochs 3 --no_resume
```

---

## 全部参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--data_dir` | `casia_processed` | 预处理数据目录 |
| `--model_dir` | `model_data` | 模型和 checkpoint 保存目录 |
| `--epochs` | 50 | 训练轮数 |
| `--batch` | 256 | 每批样本数。显存余量大加大 (384/512/768) |
| `--lr` | 0.02 | 初始学习率。微调用 0.001~0.005 |
| `--workers` | 2 | DataLoader 进程数。Windows 建议 2，OOM 改 1 |
| `--max_cache` | 1 | 同时缓存分片数。内存大可改 2~4 |
| `--eval_every` | 2 | 每 N 个 epoch 执行测试集评估。设为 1 每轮都看精度 |
| `--no_resume` | 无 | 跳过断点续训，从头开始。首次训练必加 |
| `--resume` | 无 | 手动指定恢复的 checkpoint 路径 |
| `--finetune_from` | 无 | 只加载模型权重 + 新 optimizer。用于微调 |
| `--aug` | 无 | 启用 CPU 数据增强 (RandomAffine, 会变慢) |
| `--precise` | 无 | stride=1 高精度模型 (慢但理论上更准) |
| `--no_amp` | 无 | 禁用混合精度 |
| `--comment` | 无 | 实验备注，加到日志目录名 |
| `--log_dir` | `logs` | TensorBoard 日志目录 |

---

## 查看训练效果

### TensorBoard (实时曲线)

```powershell
tensorboard --logdir logs
```

浏览器打开 `http://localhost:6006`

### CSV 日志

`logs/<实验名>/metrics.csv` — Excel 直接打开，含每轮 loss/top1/top5/lr/耗时。

### 终端诊断

训练时关注 `[Speed]` 日志：

```
[Speed] data=74ms  gpu=600ms  batch=80  imgs/s=380
```

- `data`：等数据时间。应 << `gpu`，否则 I/O 是瓶颈
- `gpu`：GPU 计算时间。主要耗时
- `imgs/s`：吞吐量。batch 越大越高

---

## 常用工作流

| 场景 | 命令 |
|------|------|
| 从头训练 | `python train_casia.py --data_dir DIR --model_dir MDL --no_resume` |
| 中断继续 | `python train_casia.py --data_dir DIR --model_dir MDL` |
| 微调 | `python train_casia.py --data_dir DIR --finetune_from BEST.pth --lr 0.001 --no_resume` |
| 加大 batch 加速 | 加 `--batch 512`（不 OOM 继续加） |
| 极限精度 | `--precise --aug --eval_every 1` |
| 快速验证 | `--epochs 3 --eval_every 1 --no_resume` |

---

## 模型文件

| 文件 | 说明 |
|------|------|
| `hanzi_last.pth` | 每 epoch 更新，断点续训优先恢复 |
| `hanzi_resnet18.pth` | 最佳 top-1 模型 |
| `hanzi_epoch10.pth` | 每 10 epoch 存档快照 |

---

## 部署

训练完成后，Qt 上位机加载模型：

```powershell
# 把训练的模型复制到 Qt 能加载的位置
copy model_data_olhwdb\hanzi_resnet18.pth model_data\hanzi_resnet18.pth
```

然后启动 Qt 上位机，STM32 切到 Hanzi 模式，写汉字即可识别。

## 网页 TrajOnly 密度增强

在 `System_PC` 运行以下命令。脚本先做冒烟和试训，试训通过后才启动全量；中断后用相同参数和输出目录继续。

```powershell
.\casia_venv\Scripts\python.exe -B -u train_traj_density.py
```

`model_data_traj_density_v1/status.json` 记录阶段，两个训练子目录保留指标和检查点。冻结评估通过后才会生成可验收权重。网页验收会回放单字和 YOLO 多字输入并记录 CPU 延迟。若自动验收进程因重启中断，可在 `handwriting_lab` 中手动运行同一检查。

```powershell
.\.venv\Scripts\python.exe -B tools\verify_traj_density_web.py ../System_PC/model_data_traj_density_v1 --publish
```

通过网页验收后，新文件以 `models/traj_only_density_v1.pth` 发布，后续 TrajOnly 请求会加载它。需要回退时，在启动网页服务的环境中设置 `TRAJ_ONLY_DENSITY_CHECKPOINT=legacy`。原始权重文件仍可直接使用。

## 紧邻和连笔字框检测

在 `System_PC` 使用带 CUDA 的 `casia_venv`。训练和网页使用同一版 Ultralytics。

```powershell
.\casia_venv\Scripts\python.exe -m pip install ultralytics==8.4.89
.\casia_venv\Scripts\python.exe -B -u synthesize_yolo_dense.py
.\casia_venv\Scripts\python.exe -B -u train_yolo_dense.py
.\casia_venv\Scripts\python.exe -B -u evaluate_yolo_dense.py
```

合成脚本从 `olhwdb_seq_768` 读取真实单字轨迹，在 640×256 画布上生成常规间距、紧邻、交叠和跨字连笔四类横排图。跨字连接线使用平滑插值，标注分别包住各字本身。验证和测试使用互不重叠的来源分片。训练中断后可以给训练脚本传入 `--resume`，从最近的轮次检查点恢复。

第二阶段从第一阶段选中的权重微调，将连笔拆成近、中、远三档。它另外保留常规、紧邻和交叠三类图。

```powershell
.\casia_venv\Scripts\python.exe -B -u synthesize_yolo_dense.py --spacing-bands --output yolo_hanzi_dense_spacing_dataset --train-count 12000 --val-count 1800 --test-count 2400
.\casia_venv\Scripts\python.exe -B -u train_yolo_dense.py --dataset yolo_hanzi_dense_spacing_dataset --output model_data_yolo_dense_spacing --source model_data_yolo_dense/yolo_hanzi_dense.pt --epochs 12 --lr 0.00035
.\casia_venv\Scripts\python.exe -B -u evaluate_yolo_dense.py --dataset yolo_hanzi_dense_spacing_dataset --run model_data_yolo_dense_spacing --reference-report model_data_yolo_dense/test_report.json
```

评估先在验证集选检查点、置信度和推理方式。测试中的整行框选正确要求框数、左右顺序都正确，且每个框与对应标注的 IoU 至少为 0.65。测试还回放点迹，分别报告 Swin 和 TrajOnly 的整行正确率及字符错误率。权重、配置和报告在 `model_data_yolo_dense`。合成连笔结果用于压力测试，真实草书需另用有标注的原始书写验收。
