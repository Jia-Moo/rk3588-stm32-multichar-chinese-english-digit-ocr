# 手写识别演示台

电脑鼠标和平板触控笔共用一套网页画板。识别服务支持单个数字、数字和英文字母、单字汉字及横向多字汉字。StrokeFormer 使用字形图像和实际笔顺，TrajOnly 仅使用笔顺。

1. 下载模型并按 [Windows 安装指南](INSTALL.md) 或 [RK3588 部署指南](deploy/RK3588.md) 启动服务。
2. 在画板选择任务与模型，完成书写后点击「识别文字」。`Enter` 提交，`Ctrl+Z` 撤销，`Esc` 清空。
3. 「模型对比」使用同一笔迹进行推理，多字对比也共用同一组检测字框。「平板连接」可扫码加入书写房间，并在电脑端进入「大屏展示」。

候选分数用于同次输出内排序。数字 KNN 显示 3 个近邻的票数。模型调用包括 `GET /api/models`、`POST /api/recognize` 和 `WS /ws/{room_id}`，可从 [backend.py](backend.py) 查看输入结构。

在 `handwriting_lab/` 用相同环境执行：

```text
python -m unittest discover -s tests -v
python tools/verify_sources.py
python tools/validate_models.py
```
