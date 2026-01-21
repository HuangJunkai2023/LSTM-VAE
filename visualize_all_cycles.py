"""
为每个被试生成包含所有步态周期肌电曲线的综合图表
"""

import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

# 设置中文支持
rcParams['font.sans-serif'] = ['DejaVu Sans']
rcParams['axes.unicode_minus'] = False

DATASET_DIR = 'dataset'
SUBJECTS = ['AB06', 'AB07', 'AB08', 'AB09', 'AB10']

# 10个肌肉通道（按论文中的顺序，去掉 Right external oblique）
MUSCLE_NAMES = [
    'Gastrocnemius medialis',
    'Tibialis anterior',
    'Soleus',
    'Vastus medialis',
    'Vastus lateralis',
    'Rectus femoris',
    'Biceps femoris',
    'Semitendinosus',
    'Gracilis',
    'Gluteus medius'
]


def plot_all_cycles_comprehensive(data, subject_id, figsize=(18, 10)):
    """
    为一个被试绘制所有步态周期的肌电曲线
    每个肌肉一个子图，显示该肌肉的所有周期曲线
    
    Parameters:
    -----------
    data : array, shape (n_cycles, timesteps, n_muscles)
    subject_id : str, 被试编号
    """
    n_cycles, timesteps, n_muscles = data.shape
    time_axis = np.arange(timesteps)
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f'Subject {subject_id}: All Gait Cycles (N={n_cycles})', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    axes = axes.flatten()
    
    # 颜色映射：根据周期索引从浅到深
    colors = plt.cm.viridis(np.linspace(0, 1, n_cycles))
    
    for muscle_idx in range(n_muscles):
        ax = axes[muscle_idx]
        
        # 获取该肌肉的所有周期数据
        muscle_data = data[:, :, muscle_idx]  # shape: (n_cycles, timesteps)
        
        # 绘制所有周期 (不同颜色)
        for cycle_idx in range(n_cycles):
            ax.plot(time_axis, muscle_data[cycle_idx], 
                   color=colors[cycle_idx], alpha=0.6, linewidth=0.8)
        
        # 绘制平均值 (黑色粗线)
        mean_signal = np.mean(muscle_data, axis=0)
        ax.plot(time_axis, mean_signal, color='black', linewidth=2.5, 
               label='Mean', zorder=100)
        
        # 美化 - 使用完整的肌肉名称
        muscle_title = MUSCLE_NAMES[muscle_idx]
        
        ax.set_title(f'{muscle_title}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Gait Cycle Progress (%)', fontsize=9)
        ax.set_ylabel('Normalized Amplitude [0-1]', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, timesteps-1)
        
        # Add percentage labels on x-axis
        xtick_positions = np.linspace(0, timesteps-1, 5)
        xtick_percentages = np.linspace(0, 100, 5)
        ax.set_xticks(xtick_positions)
        ax.set_xticklabels([f'{int(p)}%' for p in xtick_percentages], fontsize=8)
        
        if muscle_idx == 0:
            ax.legend(loc='upper right', fontsize=8)
    
    plt.tight_layout()
    return fig




def main():
    print("\n" + "="*70)
    print("Generating comprehensive EMG visualizations for each subject")
    print("="*70 + "\n")
    
    for subject_id in SUBJECTS:
        print(f"Processing {subject_id}...", end=" ", flush=True)
        
        try:
            # 加载数据
            mat_file = os.path.join(DATASET_DIR, f'emg_data_{subject_id}.mat')
            data = sio.loadmat(mat_file)['emg_data_all']
            
            # 预处理: 删除第0列(gait progress)、第0行(t=0)和最后一列(oblique肌肉)
            # 原始形状: (960, 201, 12), 处理后: (960, 200, 10)
            data = data[:, 1:, 1:-1]
            
            # 循环右移 50%：将数据在时间维度上右移，移出部分补到左边
            shift_amount = int(data.shape[1] * 0.50)  # 50% of timesteps
            data = np.roll(data, shift_amount, axis=1)
            
            # 绘制图: 所有周期曲线 (10个子图，每个肌肉一个)
            fig = plot_all_cycles_comprehensive(data, subject_id)
            fig.savefig(f'emg_allcycles_{subject_id}_curves.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            print(f"✓ Done ({data.shape[0]} cycles)")
            
        except Exception as e:
            print(f"✗ Error: {e}")
    
    print("\n" + "="*70)
    print("Visualization complete!")
    print("Generated files:")
    print("  - emg_allcycles_*_curves.png (12 subplots per subject)")
    print("="*70 + "\n")


def plot_summary_grid(data, subject_id, figsize=(16, 10)):
    """
    生成一个汇总图：3D 热力图风格
    - X轴: 时间步
    - Y轴: 肌肉通道  
    - 颜色: 信号幅度 (对所有周期求平均)
    """
    n_cycles, timesteps, n_muscles = data.shape
    
    # 计算平均信号 (对所有周期平均)
    mean_data = np.mean(data, axis=0)  # shape: (timesteps, n_muscles)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制热力图
    im = ax.imshow(mean_data.T, aspect='auto', cmap='RdYlBu_r', 
                   extent=[0, timesteps-1, 0, n_muscles-1], 
                   origin='lower', interpolation='bilinear')
    
    ax.set_xlabel('Gait Cycle Progress (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Muscle Channel', fontsize=12, fontweight='bold')
    ax.set_title(f'Subject {subject_id}: Mean EMG Signal Heatmap (N={n_cycles} cycles)', 
                fontsize=14, fontweight='bold')
    
    # Y轴标签
    ax.set_yticks(np.arange(n_muscles))
    ax.set_yticklabels(MUSCLE_NAMES, fontsize=10)
    
    # X轴标签 - 显示百分比
    xtick_positions = np.linspace(0, timesteps-1, 6)
    xtick_percentages = np.linspace(0, 100, 6)
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels([f'{int(p)}%' for p in xtick_percentages], fontsize=10)
    
    # 颜色条
    cbar = plt.colorbar(im, ax=ax, label='Signal Amplitude (mV)', shrink=0.8)
    cbar.set_label('Mean Amplitude (mV)', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    return fig


if __name__ == '__main__':
    main()
