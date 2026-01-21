"""
EMG 异常检测 - LSTM-VAE 模型训练脚本
基于原鼠标异常移动检测模型改进

数据格式:
- X_3d: (n_samples, 30, 10) - 步态周期 × 时间步 × 肌肉通道（10个肌肉，去掉 Right external oblique）
- 使用 GPU 加速训练
"""

import os
# 配置GPU内存增长
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
# 禁用XLA优化（避免ptxas依赖）
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices=false'
os.environ['TF_DISABLE_JIT'] = '1'

import numpy as np
import tensorflow as tf

# 禁用XLA JIT编译
tf.config.optimizer.set_jit(False)
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import (
    LSTM, GRU, RepeatVector, TimeDistributed, Dense, 
    Dropout, Input, BatchNormalization
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from datetime import datetime


# 配置GPU内存增长
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ 已启用 {len(gpus)} 个 GPU 的内存增长模式")
    except RuntimeError as e:
        print(f"GPU 配置错误: {e}")

# 检查设备配置
print("="*70)
print("GPU 配置检查")
print("="*70)
print(f"TensorFlow 版本: {tf.__version__}")
print(f"GPU 可用: {tf.config.list_physical_devices('GPU')}")
print(f"CUDA 支持: {tf.test.is_built_with_cuda()}")
if gpus:
    print(f"将使用 GPU 训练")
else:
    print(f"未检测到GPU，将使用 CPU 训练")
print("="*70)


class EMG_LSTM_VAE_Trainer:
    """EMG LSTM-VAE 训练器（使用GRU避免CuDNN兼容问题）"""
    
    def __init__(self, timesteps=30, n_features=10, latent_dim=32, use_gru=True):
        """
        初始化训练器
        
        Parameters
        ----------
        timesteps : int
            时间步长度，默认 30
        n_features : int
            特征维度（肌肉通道数），默认 11
        latent_dim : int
            潜在空间维度，默认 32
        use_gru : bool
            使用GRU而不是LSTM（更好的GPU兼容性），默认 True
        """
        self.timesteps = timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.use_gru = use_gru
        self.model = None
        self.history = None
        
    def build_model(self, lstm_units=[128, 64], dropout_rate=0.2):
        """
        构建 LSTM-VAE 模型 (使用GRU以获得更好的GPU兼容性)
        
        Parameters
        ----------
        lstm_units : list
            RNN 层的单元数，默认 [128, 64]
        dropout_rate : float
            Dropout 比率，默认 0.2
        """
        rnn_type = "GRU" if self.use_gru else "LSTM"
        print(f"\n构建 {rnn_type}-VAE 模型...")
        print(f"输入形状: (batch_size, {self.timesteps}, {self.n_features})")
        print(f"{rnn_type} 单元: {lstm_units}")
        print(f"潜在空间维度: {self.latent_dim}")
        print(f"Dropout 率: {dropout_rate}")
        
        # 选择RNN层类型
        RNN_Layer = GRU if self.use_gru else LSTM
        
        model = Sequential([
            # 编码器
            RNN_Layer(
                lstm_units[0], 
                activation='tanh', 
                input_shape=(self.timesteps, self.n_features), 
                return_sequences=True,
                name='encoder_rnn1'
            ),
            BatchNormalization(name='encoder_bn1'),
            Dropout(dropout_rate, name='encoder_dropout1'),
            
            RNN_Layer(
                lstm_units[1], 
                activation='tanh', 
                return_sequences=False,
                name='encoder_rnn2'
            ),
            BatchNormalization(name='encoder_bn2'),
            Dropout(dropout_rate, name='encoder_dropout2'),
            
            # 潜在空间（瓶颈层）
            Dense(self.latent_dim, activation='relu', name='latent_space'),
            
            # 解码器
            RepeatVector(self.timesteps, name='repeat_vector'),
            
            RNN_Layer(
                lstm_units[1], 
                activation='tanh', 
                return_sequences=True,
                name='decoder_rnn1'
            ),
            BatchNormalization(name='decoder_bn1'),
            Dropout(dropout_rate, name='decoder_dropout1'),
            
            RNN_Layer(
                lstm_units[0], 
                activation='tanh', 
                return_sequences=True,
                name='decoder_rnn2'
            ),
            BatchNormalization(name='decoder_bn2'),
            Dropout(dropout_rate, name='decoder_dropout2'),
            
            # 输出层
            TimeDistributed(
                Dense(self.n_features, activation='linear'),
                name='output'
            )
        ])
        
        # 编译模型（使用legacy optimizer避免XLA问题）
        model.compile(
            optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        
        print("\n模型架构:")
        model.summary()
        
        return model
    
    def load_data(self, npz_file='emg_data.npz'):
        """
        加载 EMG 数据
        
        Parameters
        ----------
        npz_file : str
            数据文件路径
            
        Returns
        -------
        X_train, X_val, X_test : ndarray
            训练集、验证集、测试集
        """
        print(f"\n加载数据: {npz_file}")
        
        data = np.load(npz_file)
        
        X_3d = data['X_3d']  # (4453, 30, 10)
        y = data['y_3d']     # (4453,)
        
        print(f"原始数据形状: {X_3d.shape}")
        print(f"标签形状: {y.shape}")
        print(f"数据范围: [{X_3d.min():.4f}, {X_3d.max():.4f}]")
        
        # 分割数据：70% 训练，15% 验证，15% 测试
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_3d, y, test_size=0.15, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.15/0.85, random_state=42, stratify=y_temp
        )
        
        print(f"\n数据划分:")
        print(f"  训练集: {X_train.shape} ({len(X_train)/len(X_3d)*100:.1f}%)")
        print(f"  验证集: {X_val.shape} ({len(X_val)/len(X_3d)*100:.1f}%)")
        print(f"  测试集: {X_test.shape} ({len(X_test)/len(X_3d)*100:.1f}%)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train(
        self, 
        X_train, 
        X_val, 
        epochs=200, 
        batch_size=32,
        model_name='emg_lstm_vae'
    ):
        """
        训练模型
        
        Parameters
        ----------
        X_train : ndarray
            训练集
        X_val : ndarray
            验证集
        epochs : int
            训练轮数
        batch_size : int
            批次大小
        model_name : str
            模型保存名称
        """
        if self.model is None:
            raise ValueError("请先构建模型 (调用 build_model)")
        
        print(f"\n开始训练...")
        print(f"训练轮数: {epochs}")
        print(f"批次大小: {batch_size}")
        
        # 创建保存目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f"models/{model_name}_{timestamp}"
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs("logs", exist_ok=True)
        
        # 回调函数
        callbacks = [
            # 早停
            EarlyStopping(
                monitor='val_loss',
                patience=20,
                mode='min',
                restore_best_weights=True,
                verbose=1
            ),
            # 保存最佳模型
            ModelCheckpoint(
                filepath=f"{save_dir}/best_model.h5",
                monitor='val_loss',
                mode='min',
                save_best_only=True,
                verbose=1
            ),
            # 学习率衰减
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            ),
            # TensorBoard
            TensorBoard(
                log_dir=f"logs/{model_name}_{timestamp}",
                histogram_freq=1,
                write_graph=True
            )
        ]
        
        # 训练（自编码器：输入=输出）
        print("\n开始训练... (可以使用 Ctrl+C 中断)")
        self.history = self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        # 保存最终模型
        final_model_path = f"{save_dir}/final_model.h5"
        self.model.save(final_model_path)
        print(f"\n模型已保存:")
        print(f"  最佳模型: {save_dir}/best_model.h5")
        print(f"  最终模型: {final_model_path}")
        
        return self.history, save_dir
    
    def evaluate(self, X_test):
        """
        评估模型
        
        Parameters
        ----------
        X_test : ndarray
            测试集
            
        Returns
        -------
        metrics : dict
            评估指标
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        print("\n评估模型...")
        
        # 预测
        X_pred = self.model.predict(X_test, verbose=0)
        
        # 计算重构误差
        mse = np.mean((X_test - X_pred) ** 2, axis=(1, 2))  # 每个样本的 MSE
        mae = np.mean(np.abs(X_test - X_pred), axis=(1, 2))  # 每个样本的 MAE
        
        metrics = {
            'mse_mean': np.mean(mse),
            'mse_std': np.std(mse),
            'mse_percentiles': np.percentile(mse, [50, 90, 95, 99]),
            'mae_mean': np.mean(mae),
            'mae_std': np.std(mae),
            'mae_percentiles': np.percentile(mae, [50, 90, 95, 99])
        }
        
        print(f"\n测试集评估结果:")
        print(f"  MSE - 均值: {metrics['mse_mean']:.6f}, 标准差: {metrics['mse_std']:.6f}")
        print(f"  MSE - 百分位数 [50%, 90%, 95%, 99%]: {metrics['mse_percentiles']}")
        print(f"  MAE - 均值: {metrics['mae_mean']:.6f}, 标准差: {metrics['mae_std']:.6f}")
        print(f"  MAE - 百分位数 [50%, 90%, 95%, 99%]: {metrics['mae_percentiles']}")
        
        return metrics, X_pred, mse, mae
    
    def plot_training_history(self, save_path=None):
        """绘制训练历史"""
        if self.history is None:
            print("没有训练历史")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='训练 Loss', linewidth=2)
        axes[0].plot(self.history.history['val_loss'], label='验证 Loss', linewidth=2)
        axes[0].set_title('训练和验证 Loss', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss (MSE)', fontsize=12)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        # MAE
        if 'mae' in self.history.history:
            axes[1].plot(self.history.history['mae'], label='训练 MAE', linewidth=2)
            axes[1].plot(self.history.history['val_mae'], label='验证 MAE', linewidth=2)
            axes[1].set_title('训练和验证 MAE', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Epoch', fontsize=12)
            axes[1].set_ylabel('MAE', fontsize=12)
            axes[1].legend(fontsize=11)
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练历史图已保存: {save_path}")
        
        plt.show()
        
    def plot_reconstruction_examples(self, X_test, X_pred, n_examples=3, save_path=None):
        """绘制重构示例"""
        
        fig, axes = plt.subplots(n_examples, self.n_features, figsize=(20, 3*n_examples))
        
        for i in range(n_examples):
            for muscle_idx in range(self.n_features):
                ax = axes[i, muscle_idx] if n_examples > 1 else axes[muscle_idx]
                
                # 原始信号
                ax.plot(X_test[i, :, muscle_idx], label='原始', linewidth=2, alpha=0.7)
                # 重构信号
                ax.plot(X_pred[i, :, muscle_idx], label='重构', linewidth=2, alpha=0.7, linestyle='--')
                
                if i == 0:
                    ax.set_title(f'肌肉 {muscle_idx+1}', fontsize=12, fontweight='bold')
                if muscle_idx == 0:
                    ax.set_ylabel(f'样本 {i+1}', fontsize=11)
                if i == n_examples - 1:
                    ax.set_xlabel('时间步', fontsize=10)
                
                ax.legend(fontsize=9, loc='upper right')
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"重构示例图已保存: {save_path}")
        
        plt.show()


def main():
    """主训练流程"""
    
    print("="*70)
    print("EMG 异常检测 - LSTM-VAE 模型训练")
    print("="*70)
    
    # 创建训练器
    trainer = EMG_LSTM_VAE_Trainer(
        timesteps=30,
        n_features=10,
        latent_dim=32
    )
    
    # 加载数据
    X_train, X_val, X_test, y_train, y_val, y_test = trainer.load_data('emg_data_shift50.npz')
    
    # 构建模型
    trainer.build_model(
        lstm_units=[128, 64],
        dropout_rate=0.2
    )
    
    # 训练模型
    history, save_dir = trainer.train(
        X_train=X_train,
        X_val=X_val,
        epochs=200,
        batch_size=32,
        model_name='emg_lstm_vae'
    )
    
    # 绘制训练历史
    trainer.plot_training_history(save_path=f"{save_dir}/training_history.png")
    
    # 评估模型
    metrics, X_pred, mse, mae = trainer.evaluate(X_test)
    
    # 保存评估结果
    np.savez(
        f"{save_dir}/evaluation_results.npz",
        X_test=X_test,
        X_pred=X_pred,
        mse=mse,
        mae=mae,
        y_test=y_test
    )
    
    # 绘制重构示例
    trainer.plot_reconstruction_examples(
        X_test, X_pred, n_examples=3,
        save_path=f"{save_dir}/reconstruction_examples.png"
    )
    
    print("\n" + "="*70)
    print("训练完成！")
    print(f"模型保存在: {save_dir}")
    print("="*70)
    
    return trainer, metrics


if __name__ == '__main__':
    trainer, metrics = main()
