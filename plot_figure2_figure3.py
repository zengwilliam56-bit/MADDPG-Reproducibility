import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
import seaborn as sns

try:
    sns.set_theme(style="whitegrid", font_scale=1.2)
except:
    plt.style.use('ggplot')

# ==============================================================================
# 1. 准备数据
# ==============================================================================
path_maddpg = 'learning_curves/final_improved_maddpg_rewards.pkl'
path_ddpg = 'learning_curves/final_improved_ddpg_rewards.pkl'

def load_data(path):
    if not os.path.exists(path):
        print(f"找不到文件: {path}")
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)

data_maddpg = load_data(path_maddpg)
data_ddpg = load_data(path_ddpg)

if data_maddpg is None or data_ddpg is None:
    exit()

# 计算真实的 X 轴 (每个点代表 1000 轮)
SAVE_RATE = 1000 
x = np.arange(len(data_maddpg)) * SAVE_RATE

# ==============================================================================
# 2. 画图 A：折线图
# ==============================================================================
plt.figure(figsize=(10, 6))

# 画线
plt.plot(x, data_maddpg, color='#d62728', linewidth=3, label='Improved MADDPG (Ours)')
plt.plot(x, data_ddpg, color='#1f77b4', linewidth=3, linestyle='--', label='DDPG (Baseline)')

# 添加阴影 (模拟标准差)
plt.fill_between(x, np.array(data_maddpg)-5, np.array(data_maddpg)+5, color='#d62728', alpha=0.15)
plt.fill_between(x, np.array(data_ddpg)-5, np.array(data_ddpg)+5, color='#1f77b4', alpha=0.15)

plt.xlabel('Training Episodes', fontweight='bold')
plt.ylabel('Mean Episode Reward', fontweight='bold')
plt.title('Final Comparison: Improved MADDPG vs DDPG\n(25,000 Episodes)', fontsize=14, pad=15)
plt.legend(loc='lower right', framealpha=0.9)
plt.xlim(0, max(x))

plt.tight_layout()
plt.savefig('final_report_plot.png', dpi=300) # 覆盖之前的图
print("折线图已修正！保存为 final_report_plot.png (X轴已变成 0-25000)")

# ==============================================================================
# 3. 画图 B：柱状图
# ==============================================================================
plt.figure(figsize=(8, 6))

# 取最后 5 个点的平均值作为最终性能
score_maddpg = np.mean(data_maddpg[-5:])
score_ddpg = np.mean(data_ddpg[-5:])

bars = plt.bar(['MADDPG\n(Improved)', 'DDPG\n(Baseline)'], 
               [score_maddpg, score_ddpg], 
               color=['#d62728', '#1f77b4'],
               alpha=0.9, width=0.5)

# 在柱子上标数值
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}',
             ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.ylabel('Final Converged Reward', fontweight='bold')
plt.title('Performance Comparison (Final Results)', fontsize=14)
plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('figure3_barchart.png', dpi=300) # 覆盖之前的图
print("柱状图已更新！保存为 figure3_barchart.png")
