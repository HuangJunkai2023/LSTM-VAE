"""
EMG 数据加载和预处理脚本
用于训练 LSTM-VAE 模型
"""

import os
import numpy as np
import scipy.io as sio
from scipy.signal import resample
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split


class EMGDataLoader:
    """EMG 数据加载器"""
    
    def __init__(self, dataset_dir='dataset', feature_range=(0, 1)):
        """
        初始化数据加载器
        
        Parameters
        ----------
        dataset_dir : str
            数据集目录
        feature_range : tuple
            归一化范围，默认 (0, 1)
        """
        self.dataset_dir = dataset_dir
        self.feature_range = feature_range
        self.subjects = ['AB06', 'AB07', 'AB08', 'AB09', 'AB10']
        self.scaler = MinMaxScaler(feature_range=feature_range)
        
    def load_subject_data(self, subject_id):
        """
        加载单个被试的 EMG 数据
        
        Parameters
        ----------
        subject_id : str
            被试编号，如 'AB06'
            
        Returns
        -------
        data : ndarray, shape (n_cycles, timesteps, n_muscles)
            原始 EMG 数据（去除第一列步态进行百分比，并降采样到30个点）
        """
        mat_file = os.path.join(self.dataset_dir, f'emg_data_{subject_id}.mat')
        if not os.path.exists(mat_file):
            raise FileNotFoundError(f"File not found: {mat_file}")
        
        data = sio.loadmat(mat_file)['emg_data_all']
        
        # 删除第一列（步态进行百分比 0-1）
        # 删除最后一列（Right external oblique 肌肉）
        # 保留中间的 10 个肌肉通道
        # 原始: (n_cycles, 201, 12)
        # 第一步 - 删除列0和行0: (n_cycles, 200, 11)
        # 第二步 - 删除列10: (n_cycles, 200, 10)
        data = data[:, 1:, 1:-1]  # 删除第一行、第一列和最后一列
        
        # 降采样从200个点到30个点
        # 使用 scipy.signal.resample 进行信号重采样
        n_cycles, n_timesteps, n_muscles = data.shape
        target_timesteps = 30
        
        # 对每个步态周期的每个肌肉通道进行降采样
        downsampled_data = np.zeros((n_cycles, target_timesteps, n_muscles), dtype=np.float32)
        for i in range(n_cycles):
            for j in range(n_muscles):
                downsampled_data[i, :, j] = resample(data[i, :, j], target_timesteps)
        
        # 循环右移 50%：将数据在时间维度上右移，移出部分补到左边
        shift_amount = int(target_timesteps * 0.50)  # 50% of timesteps
        downsampled_data = np.roll(downsampled_data, shift_amount, axis=1)
        
        return downsampled_data.astype(np.float32)
    
    def load_all_data(self):
        """
        加载所有被试的 EMG 数据
        
        Returns
        -------
        all_data : dict
            key: 被试编号，value: EMG 数据
        data_info : dict
            数据统计信息
        """
        all_data = {}
        data_info = {}
        
        for subject_id in self.subjects:
            print(f"Loading {subject_id}...", end=" ")
            try:
                data = self.load_subject_data(subject_id)
                all_data[subject_id] = data
                data_info[subject_id] = {
                    'n_cycles': data.shape[0],
                    'timesteps': data.shape[1],
                    'n_muscles': data.shape[2],
                    'shape': data.shape
                }
                print(f"✓ {data.shape}")
            except Exception as e:
                print(f"✗ Error: {e}")
        
        return all_data, data_info
    
    def preprocess_data(self, data_2d):
        """
        使用 MinMaxScaler 对数据进行归一化
        
        Parameters
        ----------
        data_2d : ndarray
            2D 数据数组 (samples, features)
            
        Returns
        -------
        normalized : ndarray
            归一化后的数据
        """
        # 处理 NaN 值
        if np.any(np.isnan(data_2d)):
            print(f"  Warning: {np.sum(np.isnan(data_2d))} NaN values found, replacing with 0")
            data_2d = np.nan_to_num(data_2d)
        
        # 归一化
        normalized = self.scaler.fit_transform(data_2d)
        return normalized.astype(np.float32)
    
    def prepare_training_data(self, all_data, flatten=True):
        """
        准备用于训练的数据
        
        Parameters
        ----------
        all_data : dict
            所有被试的原始数据
        flatten : bool
            是否展平为 2D (samples, timesteps*muscles)，默认 True
            
        Returns
        -------
        X_train : ndarray
            训练集特征
        X_val : ndarray
            验证集特征
        X_test : ndarray
            测试集特征
        subject_labels : ndarray
            每个样本对应的被试标签
        """
        print("\nPreparing training data...")
        
        all_samples = []
        all_labels = []
        
        # 合并所有被试的数据
        subject_idx = 0
        for subject_id in self.subjects:
            if subject_id not in all_data:
                continue
                
            data = all_data[subject_id]  # shape: (n_cycles, timesteps, n_muscles)
            n_cycles, timesteps, n_muscles = data.shape
            
            print(f"\n{subject_id}: {data.shape}")
            
            # 如果需要展平，将 (timesteps, n_muscles) 展平为 (timesteps*n_muscles,)
            if flatten:
                data_reshaped = data.reshape(n_cycles, -1)  # (n_cycles, timesteps*n_muscles)
            else:
                data_reshaped = data  # keep 3D
            
            # 对每个样本进行归一化
            normalized_samples = []
            for cycle_idx in range(n_cycles):
                if flatten:
                    sample = data_reshaped[cycle_idx:cycle_idx+1]  # (1, timesteps*n_muscles)
                else:
                    sample = data_reshaped[cycle_idx:cycle_idx+1]  # (1, timesteps, n_muscles)
                
                normalized = self.preprocess_data(sample)
                normalized_samples.append(normalized)
            
            normalized_data = np.vstack(normalized_samples)
            print(f"  Normalized shape: {normalized_data.shape}")
            print(f"  Range: [{normalized_data.min():.4f}, {normalized_data.max():.4f}]")
            
            all_samples.append(normalized_data)
            all_labels.extend([subject_idx] * n_cycles)
            subject_idx += 1
        
        # 合并所有数据
        X = np.vstack(all_samples)
        y = np.array(all_labels)
        
        print(f"\nTotal samples: {X.shape[0]}")
        print(f"Feature dimension: {X.shape[1]}")
        
        # 分割数据集：70% 训练，15% 验证，15% 测试
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.15/0.85, random_state=42, stratify=y_temp
        )
        
        print(f"\nData split:")
        print(f"  Train: {X_train.shape[0]} samples ({X_train.shape[0]/X.shape[0]*100:.1f}%)")
        print(f"  Val:   {X_val.shape[0]} samples ({X_val.shape[0]/X.shape[0]*100:.1f}%)")
        print(f"  Test:  {X_test.shape[0]} samples ({X_test.shape[0]/X.shape[0]*100:.1f}%)")
        
        return X_train, X_val, X_test, y, X
    
    def prepare_3d_data(self, all_data):
        """
        准备 3D 数据 (n_samples, timesteps, n_features)
        用于 LSTM 模型
        
        对每个步态周期的每个肌肉独立进行 MinMax 归一化
        
        Parameters
        ----------
        all_data : dict
            所有被试的原始数据
            
        Returns
        -------
        X : ndarray, shape (n_samples, timesteps, n_muscles)
            所有被试的已归一化 3D 数据（每个周期的每个肌肉独立归一化）
        subject_labels : ndarray
            每个样本对应的被试标签
        data_info : dict
            数据统计信息
        """
        print("\nPreparing 3D data for LSTM (muscle-wise normalization per cycle)...")
        
        all_samples = []
        all_labels = []
        data_info = {}
        
        subject_idx = 0
        for subject_id in self.subjects:
            if subject_id not in all_data:
                continue
            
            data = all_data[subject_id]  # shape: (n_cycles, timesteps, n_muscles)
            n_cycles, timesteps, n_muscles = data.shape
            
            print(f"\n{subject_id}: {data.shape}")
            
            # 对每个周期的每个肌肉独立进行归一化
            normalized_data = np.zeros_like(data, dtype=np.float32)
            
            for cycle_idx in range(n_cycles):
                cycle_data = data[cycle_idx, :, :]  # (timesteps, n_muscles)
                
                # 对每个肌肉通道独立进行归一化
                for muscle_idx in range(n_muscles):
                    muscle_data = cycle_data[:, muscle_idx]  # (timesteps,)
                    muscle_min = muscle_data.min()
                    muscle_max = muscle_data.max()
                    
                    # MinMax 归一化
                    if muscle_max > muscle_min:
                        normalized_data[cycle_idx, :, muscle_idx] = (muscle_data - muscle_min) / (muscle_max - muscle_min)
                    else:
                        # 如果 min == max，设置为 0.5（中值）
                        normalized_data[cycle_idx, :, muscle_idx] = 0.5
            
            print(f"  Normalized range: [{normalized_data.min():.4f}, {normalized_data.max():.4f}]")
            
            all_samples.append(normalized_data)
            all_labels.extend([subject_idx] * n_cycles)
            
            data_info[subject_id] = {
                'n_cycles': n_cycles,
                'timesteps': timesteps,
                'n_muscles': n_muscles,
                'samples_idx': len(all_labels) - n_cycles
            }
            
            subject_idx += 1
        
        X = np.vstack(all_samples)
        y = np.array(all_labels)
        
        print(f"\nTotal 3D data:")
        print(f"  Shape: {X.shape}")
        print(f"  Range: [{X.min():.4f}, {X.max():.4f}]")
        
        return X, y, data_info


def main():
    """测试数据加载器"""
    
    # 初始化加载器
    loader = EMGDataLoader(feature_range=(0, 1))
    
    # 加载所有数据
    all_data, data_info = loader.load_all_data()
    
    print("\n" + "="*70)
    print("Data Loading Summary")
    print("="*70)
    for subject_id, info in data_info.items():
        print(f"{subject_id}: {info}")
    
    # 准备 2D 数据
    print("\n" + "="*70)
    print("Preparing 2D flattened data")
    print("="*70)
    X_train, X_val, X_test, y, X_all = loader.prepare_training_data(all_data, flatten=True)
    
    # 准备 3D 数据 (用于 LSTM)
    print("\n" + "="*70)
    print("Preparing 3D data for LSTM")
    print("="*70)
    X_3d, y_3d, data_info_3d = loader.prepare_3d_data(all_data)
    
    print("\n" + "="*70)
    print("Data loaded and preprocessed successfully!")
    print("="*70)
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y': y,
        'X_all': X_all,
        'X_3d': X_3d,
        'y_3d': y_3d,
        'data_info': data_info
    }


if __name__ == '__main__':
    result = main()
    
    # 保存为 .npz 文件 (可选)
    print("\nSaving data to 'emg_data.npz'...")
    np.savez(
        'emg_data.npz',
        X_train=result['X_train'],
        X_val=result['X_val'],
        X_test=result['X_test'],
        y=result['y'],
        X_3d=result['X_3d'],
        y_3d=result['y_3d']
    )
    print("Saved!")
