# STM32 固件

- 硬件为野火指南者 STM32F103VET6（72 MHz、512 KB Flash、64 KB RAM），外接 ILI9341 液晶屏和 XPT2046 电阻触摸屏。
- 工具链为 Keil MDK 5、STM32F1 DFP、ARM Compiler 5.06。工程目标为 `LDC`。
- 中文显示使用配套资料中的 GB2312 16×16 字模。当前配置从 SPI Flash 读取字模，烧录时使用厂商提供的字库及刷写工程。

## 准备与编译

从 [野火官网下载](https://embedfire.com/download/) 获取指南者标准外设库配套例程。使用资料盘内 `1-书籍配套例程-F103VE指南者_20240202` 目录作为下列脚本的参数。脚本会按版本校验并准备标准库、屏幕驱动、FatFs 等依赖与项目差异。

```powershell
python stm32/prepare_vendor.py "配套资料目录/1-书籍配套例程-F103VE指南者_20240202"
```

打开 [BH-F103.uvprojx](../Project/RVMDK（uv5）/BH-F103.uvprojx)，选择 `LDC`，执行 Build，并使用与板子匹配的调试器下载。上电后按提示完成触摸校准。

## 串口联调

串口使用 USART1，设置为 115200 baud、8N1。数字感知机/FNN 和 62 类数字字母模型在 STM32 本机推理。汉字模式通过 UART 将轨迹发给电脑，由串口上位机识别后将结果发回屏幕。用 Qt 或 Web 上位机连接实际对应的串口。[上位机安装方式](../System_PC/web_host/README.md)。

若使用聊天历史功能，可插入 FAT 格式的 TF 卡。聊天回复是可选联网功能，使用时在电脑端单独配置 API 密钥。
