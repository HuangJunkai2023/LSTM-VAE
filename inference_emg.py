"""
EMG 异常检测模型推理脚本
输入：一个步态周期的归一化肌电信号 (200, 10) - 200个时间步 × 10个肌肉通道
输出：重构误差（MSE）- 用于异常检测
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 使用GPU:0

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# 配置matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Noto Sans CJK SC', 'Noto Sans CJK KR']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100


class EMGAnomalyDetector:
    """EMG异常检测推理器"""
    
    def __init__(self, model_path):
        """
        初始化推理器
        
        Parameters
        ----------
        model_path : str
            训练好的模型文件路径 (.h5)
        """
        print(f"加载模型: {model_path}")
        self.model = load_model(model_path)
        self.model.summary()
        
        # 模型的输入规格
        self.sequence_length = 200
        self.n_features = 10
        
        print(f"\n模型输入规格: ({self.sequence_length}, {self.n_features})")
        print("="*70)
    
    def resample_signal(self, signal, target_length=200):
        """
        将信号重采样到目标长度
        
        Parameters
        ----------
        signal : ndarray
            输入信号，形状 (n_samples, n_features)
        target_length : int
            目标时间步长
            
        Returns
        -------
        resampled : ndarray
            重采样后的信号，形状 (target_length, n_features)
        """
        if signal.shape[0] == target_length:
            return signal
        
        print(f"重采样: {signal.shape[0]} -> {target_length}")
        
        n_samples, n_features = signal.shape
        resampled = np.zeros((target_length, n_features), dtype=np.float32)
        
        # 对每个特征独立插值
        for feat_idx in range(n_features):
            # 原始时间索引
            x_old = np.linspace(0, 1, n_samples)
            # 目标时间索引
            x_new = np.linspace(0, 1, target_length)
            # 线性插值
            f = interp1d(x_old, signal[:, feat_idx], kind='linear', fill_value='extrapolate')
            resampled[:, feat_idx] = f(x_new)
        
        return resampled
    
    def normalize_signal(self, signal):
        """
        归一化信号到 [0, 1]
        
        Parameters
        ----------
        signal : ndarray
            原始信号
            
        Returns
        -------
        normalized : ndarray
            归一化后的信号
        """
        sig_min = signal.min()
        sig_max = signal.max()
        
        if sig_max == sig_min:
            print("警告: 信号全为常数，不进行归一化")
            return signal
        
        normalized = (signal - sig_min) / (sig_max - sig_min)
        print(f"归一化范围: [{normalized.min():.4f}, {normalized.max():.4f}]")
        
        return normalized.astype(np.float32)
    
    def predict_reconstruction_error(self, signal, normalize=True, resample=True):
        """
        预测重构误差
        
        Parameters
        ----------
        signal : ndarray
            输入信号，形状 (n_samples, n_features) 或 (n_features,)
        normalize : bool
            是否进行归一化（输入应该已经归一化）
        resample : bool
            是否重采样到200个时间步
            
        Returns
        -------
        mse : float
            均方误差（MSE）
        mae : float
            平均绝对误差（MAE）
        reconstruction : ndarray
            重构的信号
        """
        # 确保输入是2D
        if signal.ndim == 1:
            signal = signal.reshape(-1, 1)
        
        print(f"\n输入信号形状: {signal.shape}")
        
        # 归一化
        if normalize:
            signal = self.normalize_signal(signal)
        
        # 重采样到200个时间步
        if resample:
            signal = self.resample_signal(signal, target_length=self.sequence_length)
        
        print(f"处理后信号形状: {signal.shape}")
        
        # 检查形状
        if signal.shape[0] != self.sequence_length:
            raise ValueError(f"时间步长度必须是 {self.sequence_length}，收到 {signal.shape[0]}")
        if signal.shape[1] != self.n_features:
            raise ValueError(f"特征维度必须是 {self.n_features}，收到 {signal.shape[1]}")
        
        # 添加批次维度
        signal_batch = signal[np.newaxis, :, :]  # (1, 200, 10)
        
        # 推理
        print("\n进行推理...")
        reconstruction = self.model.predict(signal_batch, verbose=0)[0]  # (200, 10)
        
        # 计算误差
        mse = np.mean((signal - reconstruction) ** 2)
        mae = np.mean(np.abs(signal - reconstruction))
        
        print(f"\n推理结果:")
        print(f"  MSE (Mean Squared Error): {mse:.6f}")
        print(f"  MAE (Mean Absolute Error): {mae:.6f}")
        
        return mse, mae, reconstruction
    
    def plot_reconstruction(self, signal, reconstruction, muscle_idx=0, save_path=None):
        """
        绘制原始信号和重构信号对比
        
        Parameters
        ----------
        signal : ndarray
            原始信号 (200, 10)
        reconstruction : ndarray
            重构信号 (200, 10)
        muscle_idx : int
            要绘制的肌肉索引 (0-9)
        save_path : str
            保存图像的路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        
        # 绘制单个肌肉的重构对比
        axes[0].plot(signal[:, muscle_idx], label='原始信号', linewidth=2, alpha=0.7)
        axes[0].plot(reconstruction[:, muscle_idx], label='重构信号', linewidth=2, alpha=0.7, linestyle='--')
        axes[0].set_title(f'肌肉 {muscle_idx+1} - 原始 vs 重构', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('时间步', fontsize=11)
        axes[0].set_ylabel('归一化强度', fontsize=11)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # 绘制重构误差
        error = np.abs(signal - reconstruction)
        error_per_muscle = error.mean(axis=0)
        axes[1].bar(range(1, 11), error_per_muscle, color='steelblue', alpha=0.7)
        axes[1].set_title('各肌肉的平均重构误差', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('肌肉编号', fontsize=11)
        axes[1].set_ylabel('平均误差 (MAE)', fontsize=11)
        axes[1].set_xticks(range(1, 12))
        axes[1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n图像已保存: {save_path}")
        
        plt.show()


def main():
    """主推理流程"""
    
    print("="*70)
    print("EMG 异常检测模型推理")
    print("="*70)
    
    # 初始化推理器
    model_path = "models/emg_lstm_vae_20251225_162214/best_model.h5"
    detector = EMGAnomalyDetector(model_path)
    
    # 加载测试数据
    print("\n加载测试数据...")
    data = np.load("emg_data.npz")
    X_test = data['X_3d'][-668:]  # 测试集的最后668个样本
    
    print(f"测试集形状: {X_test.shape}")
    
    # 测试推理 - 测试几个样本
    print("\n" + "="*70)
    print("测试样本 1: 正常样本")
    print("="*70)
    
    # 取第一个测试样本
    sample1 = X_test[0]  # (200, 11) - 已经归一化的正常样本
    mse1, mae1, recon1 = detector.predict_reconstruction_error(
        sample1, 
        normalize=False,  # 数据已经归一化
        resample=False    # 数据已经是200个时间步
    )
    
    # 绘制重构结果
    detector.plot_reconstruction(sample1, recon1, muscle_idx=0, 
                                save_path="inference_sample1_reconstruction.png")
    
    # 测试推理 - 另一个样本
    print("\n" + "="*70)
    print("测试样本 2: 另一个正常样本")
    print("="*70)
    
    sample2 = X_test[100]  # 另一个样本
    mse2, mae2, recon2 = detector.predict_reconstruction_error(
        sample2,
        normalize=False,
        resample=False
    )
    
    detector.plot_reconstruction(sample2, recon2, muscle_idx=5,
                                save_path="inference_sample2_reconstruction.png")
    
    # 对整个测试集计算误差统计
    print("\n" + "="*70)
    print("计算整个测试集的重构误差统计")
    print("="*70)
    
    mse_list = []
    mae_list = []
    
    print("\n处理668个测试样本...")
    for i in range(len(X_test)):
        if i % 100 == 0:
            print(f"  已处理: {i}/668")
        
        mse, mae, _ = detector.predict_reconstruction_error(
            X_test[i],
            normalize=False,
            resample=False
        )
        mse_list.append(mse)
        mae_list.append(mae)
    
    mse_array = np.array(mse_list)
    mae_array = np.array(mae_list)
    
    print("\n" + "="*70)
    print("重构误差统计")
    print("="*70)
    print(f"\nMSE 统计:")
    print(f"  均值: {mse_array.mean():.6f}")
    print(f"  标准差: {mse_array.std():.6f}")
    print(f"  最小值: {mse_array.min():.6f}")
    print(f"  最大值: {mse_array.max():.6f}")
    print(f"  百分位数 [50%, 90%, 95%, 99%]: {np.percentile(mse_array, [50, 90, 95, 99])}")
    
    print(f"\nMAE 统计:")
    print(f"  均值: {mae_array.mean():.6f}")
    print(f"  标准差: {mae_array.std():.6f}")
    print(f"  最小值: {mae_array.min():.6f}")
    print(f"  最大值: {mae_array.max():.6f}")
    print(f"  百分位数 [50%, 90%, 95%, 99%]: {np.percentile(mae_array, [50, 90, 95, 99])}")
    
    # 绘制误差分布
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].hist(mse_array, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0].axvline(mse_array.mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {mse_array.mean():.6f}')
    axes[0].axvline(np.percentile(mse_array, 95), color='orange', linestyle='--', linewidth=2, label=f'95%: {np.percentile(mse_array, 95):.6f}')
    axes[0].set_title('MSE 分布 (正常样本)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('MSE', fontsize=11)
    axes[0].set_ylabel('频率', fontsize=11)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(mae_array, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    axes[1].axvline(mae_array.mean(), color='red', linestyle='--', linewidth=2, label=f'均值: {mae_array.mean():.6f}')
    axes[1].axvline(np.percentile(mae_array, 95), color='orange', linestyle='--', linewidth=2, label=f'95%: {np.percentile(mae_array, 95):.6f}')
    axes[1].set_title('MAE 分布 (正常样本)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('MAE', fontsize=11)
    axes[1].set_ylabel('频率', fontsize=11)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("error_distribution.png", dpi=300, bbox_inches='tight')
    print(f"\n误差分布图已保存: error_distribution.png")
    plt.show()
    
    # 保存统计结果
    np.savez(
        "inference_results.npz",
        mse=mse_array,
        mae=mae_array
    )
    
    print("\n推理结果已保存: inference_results.npz")
    print("\n" + "="*70)
    print("推理完成!")
    print("="*70)


if __name__ == '__main__':
    main()
