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
# 读取现有的 25k 数据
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

# ==============================================================================
# 截取前 5000 轮 (前 5 个数据点，因为每 1000 轮存一次)
# ==============================================================================
limit_index = 5  # 对应 5000 / 1000 = 5 个点
if len(data_maddpg) > limit_index:
    short_maddpg = data_maddpg[:limit_index+1]
    short_ddpg = data_ddpg[:limit_index+1]
else:
    short_maddpg = data_maddpg
    short_ddpg = data_ddpg

SAVE_RATE = 1000
x = np.arange(len(short_maddpg)) * SAVE_RATE

# ==============================================================================
# 画图
# ==============================================================================
plt.figure(figsize=(8, 6))

plt.plot(x, short_maddpg, color='#d62728', linewidth=2.5, marker='o', label='MADDPG')
plt.plot(x, short_ddpg, color='#1f77b4', linewidth=2.5, linestyle='--', marker='x', label='DDPG')

plt.xlabel('Episodes')
plt.ylabel('Mean Reward')
plt.title('Initial Reproduction (First 5k Episodes)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figure4_final.png', dpi=300)
print("已生成 figure4_final.png")