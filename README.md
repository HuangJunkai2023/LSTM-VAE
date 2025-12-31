# EMG 异常检测 - LSTM-VAE

基于 LSTM-VAE (Variational Autoencoder) 的步态肌电信号异常检测系统。

## 项目概述

本项目使用深度学习自编码器模型对步态周期中的肌电（EMG）信号进行异常检测。通过训练模型学习正常步态的肌电模式，然后通过重构误差来识别异常步态。

## 主要特性

- **数据降采样**: 将200个时间点的信号降采样到30个点，提高处理效率
- **深度学习模型**: 使用 GRU-based VAE 架构进行时序信号编码
- **GPU 加速**: 支持 CUDA GPU 加速训练
- **异常检测**: 基于重构误差（MSE/MAE）的异常检测

## 文件说明

### 数据处理
- `load_emg_data_30.py` - EMG 数据加载和预处理（30个时间点）
- `load_emg_data.py` - 原始数据加载（200个时间点）

### 模型训练
- `train_emg_lstm_vae_gpu_30.py` - 30时间点模型训练脚本
- `train_emg_lstm_vae_gpu.py` - 原始200时间点模型训练脚本

### 推理和测试
- `inference_emg_30.py` - 30时间点模型推理脚本
- `inference_emg.py` - 200时间点模型推理脚本
- `test_healthy_emg_30.py` - 健康肌电数据异常检测测试
- `test_healthy_emg.py` - 原始健康数据测试

### 其他
- `visualize_all_cycles.py` - 数据可视化工具
- `requirements.txt` - Python 依赖包列表

## 环境配置

### 依赖安装

```bash
conda create -n lstm_vae python=3.8
conda activate lstm_vae
pip install -r requirements.txt
```

### 主要依赖
- TensorFlow 2.10.0 (with CUDA support)
- NumPy
- SciPy
- scikit-learn
- Matplotlib

## 使用方法

### 1. 数据准备

将EMG数据文件放置在 `dataset/` 目录下：
```
dataset/
  ├── emg_data_AB06.mat
  ├── emg_data_AB07.mat
  ├── emg_data_AB08.mat
  ├── emg_data_AB09.mat
  └── emg_data_AB10.mat
```

### 2. 数据预处理

```bash
python load_emg_data_30.py
```

这将生成 `emg_data.npz` 文件，包含：
- 降采样到30个时间点的数据
- 归一化处理
- 训练/验证/测试集划分

### 3. 模型训练

```bash
python train_emg_lstm_vae_gpu_30.py
```

训练过程将：
- 使用 GPU 加速（如果可用）
- 自动保存最佳模型
- 生成训练历史图表
- 保存评估结果

模型保存在 `models/emg_lstm_vae_YYYYMMDD_HHMMSS/` 目录下。

### 4. 模型推理

```bash
python inference_emg_30.py
```

推理将：
- 加载训练好的模型
- 对测试集进行预测
- 计算重构误差统计
- 生成可视化结果

### 5. 异常检测测试

```bash
python test_healthy_emg_30.py
```

对健康肌电数据进行异常检测，输出：
- 每个样本的异常评分
- 统计分析结果
- 对比可视化图表

## 模型架构

### LSTM-VAE 结构

```
编码器:
  GRU(128) -> BatchNorm -> Dropout
  GRU(64)  -> BatchNorm -> Dropout
  Dense(32) [潜在空间]

解码器:
  RepeatVector(30)
  GRU(64)  -> BatchNorm -> Dropout
  GRU(128) -> BatchNorm -> Dropout
  TimeDistributed(Dense(10))
```

### 输入/输出
- **输入**: `(batch_size, 30, 10)` - 30个时间步 × 10个肌肉通道
- **输出**: `(batch_size, 30, 10)` - 重构的信号

## 数据说明

### 肌肉通道（10个）
EMG 信号包含以下10个肌肉通道：
1. Right gluteus medius
2. Right biceps femoris
3. Right vastus medialis
4. Right gastrocnemius medialis
5. Right tibialis anterior
6. Left gluteus medius
7. Left biceps femoris
8. Left vastus medialis
9. Left gastrocnemius medialis
10. Left tibialis anterior

### 数据格式
- **时间序列长度**: 30个时间点（降采样后）
- **归一化方式**: 每个步态周期独立进行 MinMax 归一化 [0, 1]
- **数据划分**: 70% 训练，15% 验证，15% 测试

## 异常检测原理

1. **训练阶段**: 模型学习正常步态的肌电模式
2. **推理阶段**: 
   - 输入信号通过编码器压缩到潜在空间
   - 解码器重构原始信号
   - 计算重构误差（MSE/MAE）
3. **异常判定**: 
   - 重构误差低 → 正常步态
   - 重构误差高 → 异常步态
   - 阈值：使用训练集95%或99%分位数

## 性能指标

### 训练集统计（30时间点模型）
- **MSE**: 均值 0.004246 ± 0.001798
- **MAE**: 均值 0.040062 ± 0.007447
- **95% 分位阈值**: 0.0076
- **99% 分位阈值**: 0.0108

## 注意事项

1. **GPU 内存**: 训练需要约9-10GB GPU内存
2. **数据大小**: dataset/ 文件夹约72MB，不建议上传到GitHub
3. **模型文件**: 训练好的模型约2.3MB，已在 .gitignore 中排除
4. **Python 版本**: 建议使用 Python 3.8

## 项目结构

```
LSTM-VAE/
├── dataset/              # 原始数据（不上传到GitHub）
├── models/               # 训练好的模型（不上传到GitHub）
├── logs/                 # TensorBoard日志
├── __pycache__/          # Python缓存
├── *.py                  # Python脚本
├── *.npz                 # 预处理数据（不上传到GitHub）
├── requirements.txt      # 依赖列表
├── .gitignore           # Git忽略文件
└── README.md            # 项目说明
```

## 许可证

此项目仅供研究和学习使用。

## 联系方式

如有问题，请联系项目维护者。
