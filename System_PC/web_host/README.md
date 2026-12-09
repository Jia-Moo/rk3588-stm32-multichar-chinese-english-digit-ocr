# PC 串口上位机

Qt 和 Web 是 STM32 的两种串口上位机界面，支持查看笔迹、收取识别结果、通过串口识别单字和多字汉字，以及可选的手写聊天。

## 安装

在仓库根目录的 PowerShell 创建独立环境并安装依赖：

```powershell
py -3.12 -m venv System_PC\.venv
.\System_PC\.venv\Scripts\python.exe -m pip install -r System_PC\web_host\requirements.txt -r System_PC\qt_host\requirements.txt
```

解压推理模型后，让串口上位机使用相同权重：

```powershell
New-Item -ItemType Directory -Force System_PC\model_data,System_PC\olhwdb_processed | Out-Null
Copy-Item -Path handwriting_lab\models\*.pth,handwriting_lab\models\yolo_hanzi.pt -Destination System_PC\model_data
Copy-Item handwriting_lab\models\label_map.json System_PC\olhwdb_processed\
```

## 启动

Qt 使用 `System_PC/.venv/Scripts/python.exe System_PC/qt_host/main.py`。Web 使用以下命令：

```powershell
.\System_PC\.venv\Scripts\python.exe -m uvicorn --app-dir System_PC/web_host app:app --host 127.0.0.1 --port 8000
```

浏览器打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。如果网页演示也运行在 8000 端口，可给 Web 串口上位机换端口。连接 STM32 后，在界面选择对应设备和 115200 波特率。

DeepSeek 对话使用 `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL`、`DEEPSEEK_MODEL` 环境变量，或从 `secret_config.example.py` 复制一份本地 `secret_config.py` 后配置。识别模式可独立运行。
