# 课程实验快速开始

在仓库根目录运行以下命令。首步安装 Python 依赖。第二步从固定数据版本准备 CSV。已有两个校验通过的文件时，可离线重复所有后续步骤。

```sh
python -m pip install -r requirements.txt
python -m ids.fetch_data
python -m ids.train
python -m simulation.experiments
python -m unittest discover -s tests -v
```

`ids.train` 默认使用全部官方训练文件并在完整测试文件上评估。要快速验证 Focal Loss 和 AdaBoost 的调用链，可以运行下例。该配置只训练 1% 的训练记录、两个神经网络 epoch，训练规模应随结果说明。

```sh
python ids/train_improved.py --train-fraction 0.01 --focal-epochs 2 --output-dir results/smoke
```

使用 `python ids/compare_models.py --sample-fraction 1` 可全量对比配置。该选项只对训练记录采样。模型与预处理器的 pickle 仅应由自己的训练程序生成和加载。所有正式数字和对应输出见[实验报告](Experiment_Analysis_Report.md)。
