# 第三方资料与许可证

- YOLO 检测器使用 Ultralytics，权重与导出模型沿用其适用条款。Release 提供去除本机训练路径的推理权重，训练及导出源码分别位于 `System_PC/` 和 `handwriting_lab/tools/`。[Ultralytics 许可](https://www.ultralytics.com/license)
- 汉字模型训练用到 CASIA-OLHWDB。Release 提供项目训练得到的推理模型，数据集需按 CASIA 的使用协议另行获取。[CASIA 下载](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) · [CASIA 使用协议](https://www.nlpr.ia.ac.cn/databases/handwriting/Application_form.html)
- KNN 资产使用 UCI Optical Recognition of Handwritten Digits 的 1,797 张 8×8 样本，通过 scikit-learn `load_digits` 获取，按原项目索引添加训练、验证和测试分组。原始资料由 E. Alpaydin 和 C. Kaynak 提供，适用 CC BY 4.0。[UCI 数据页](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
- 手写数字和字符网络使用 MNIST 与 EMNIST 训练。[原始 MNIST](http://yann.lecun.com/exdb/mnist/) · [NIST EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset)
- 野火板级例程、ST 标准外设库、ARM CMSIS、ChaN FatFs 和字库通过厂商资料获取并保留原有条款。固件需要的项目专用修改位于 `stm32/vendor-changes.patch`。[野火官网下载](https://embedfire.com/download/)
- RKNN Toolkit2 与 RKNNLite 从 Rockchip 获取，使用对应平台版本和许可。[RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2)
