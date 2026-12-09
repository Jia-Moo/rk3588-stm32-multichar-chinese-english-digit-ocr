# Windows 安装与启动

1. 安装 64 位 Python 3.12 和 Python 启动器。
2. 从 [GitHub Releases](https://github.com/Jia-Moo/rk3588-stm32-multichar-chinese-english-digit-ocr/releases/latest) 下载 `inference-models.zip`，解压至 `handwriting_lab/`。
3. 在 `handwriting_lab/` 执行以下命令。

```powershell
py -3.12 bootstrap.py
.\.venv\Scripts\python.exe tools\verify_sources.py
.\.venv\Scripts\python.exe launch.py
```

打开 [http://127.0.0.1:8000](http://127.0.0.1:8000)。首次安装依赖需要联网，模型推理在本地 CPU 完成。根目录中的「启动手写识别演示.cmd」和「停止手写识别演示.cmd」也可启动或停止服务。

平板与电脑连接同一可互访的局域网后，点击网页上的「平板连接」并扫码。如果被防火墙拦截，可用管理员身份运行「开通平板局域网访问.cmd」。规则仅放行本地子网到 TCP 8000。自定义端口可以用 `launch.py --port 8001`，如需平板连接则对 `firewall.ps1` 使用相同端口。
