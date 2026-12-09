# RK3588 + STM32 多语言手写识别

基于 RK3588 与 STM32 的手写 OCR 系统，支持数字、大小写英文字母、单字汉字和横向多字汉字识别。电脑和平板可共用网页画板，STM32 触摸终端可通过串口交由电脑识别汉字。

Handwriting OCR for digits, English letters, single Chinese characters and multi-character Chinese input. Includes a Windows web demo, an RK3588 deployment and STM32F103 firmware.

| 功能 | 网页演示及 RK3588 | STM32F103 触摸终端 |
| --- | --- | --- |
| 数字 `0–9` | KNN、感知机和 FNN，可对比结果 | 本机运行感知机和 FNN |
| 英文字母 `A–Z`、`a–z` | EMNIST CharNet，数字与字母共 62 类 | 本机运行 CharNet |
| 单字汉字 | ResNet18、ViT、Swin、StrokeFormer 和 TrajOnly | 串口发送笔迹，由电脑端识别 |
| 多字汉字 | YOLO 检测字框，再逐字识别。每次最多 6 个横向字符 | 串口发送笔迹，由电脑端识别 |

## 下载模型

从 [GitHub Releases](https://github.com/Jia-Moo/rk3588-stm32-multichar-chinese-english-digit-ocr/releases/latest) 下载 `inference-models.zip`，解压至 `handwriting_lab/`。压缩包中的 `data/` 和 `models/` 应与 `handwriting_lab/backend.py` 同级。RK3588 加速另需 `rk3588-acceleration.zip`，解压到同一个目录。

## 在 Windows 上运行

使用 64 位 Python 3.12。在仓库根目录打开 PowerShell：

```powershell
cd handwriting_lab
py -3.12 bootstrap.py
.\.venv\Scripts\python.exe tools\verify_sources.py
.\.venv\Scripts\python.exe launch.py
```

浏览器打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)，选择识别任务，在画板书写后点击「识别文字」。平板与电脑连接同一个局域网后，可在网页使用「平板连接」扫码。安装、端口和停止方式见 [Windows 安装说明](handwriting_lab/INSTALL.md)。

## 在 RK3588 上运行

RK3588 使用相同的网页和后端。部署参考 Debian 12 ARM64、Python 3.11 与 RKNNLite 2.2。板端支持 ResNet18、YOLO 及部分 Swin、ViT 路径的 NPU 加速，推理可回退到 CPU。[安装、systemd 配置及模型导出](handwriting_lab/deploy/RK3588.md)。

## 编译 STM32 固件

固件目标为野火指南者 STM32F103VET6，使用 ILI9341 液晶屏、XPT2046 触摸控制器和 Keil MDK 5。用配套例程补齐板级库后，打开 `Project/RVMDK（uv5）/BH-F103.uvprojx`。数字和英文字母可在 MCU 离线识别，单字和多字汉字依赖串口上位机。[固件编译与串口联调](stm32/README.md)。

## 源码目录

| 目录 | 内容 |
| --- | --- |
| [`handwriting_lab/`](handwriting_lab/) | 网页画板、识别引擎、房间同步、测试和 RK3588 部署 |
| [`System_PC/`](System_PC/) | Qt / Web 串口上位机、数据准备和模型训练 |
| [`User/`](User/) | STM32 固件、触摸交互、识别和串口协议 |
| [`Project/`](Project/) | Keil 工程 |
| [`stm32/`](stm32/) | 板级依赖准备脚本与固件说明 |

本项目原创代码使用 [AGPL-3.0](LICENSE)。依赖、数据集和模型来源见 [第三方说明](THIRD_PARTY.md)。
