import matplotlib.pyplot as plt
import numpy as np

# 数据准备
batch_sizes = ['100', '125', '650', '813']  # 仅作为标签，不是数值坐标
tflops = [211, 222, 302, 325]              # 柱子的高度

# 定义分组位置（固定间距）
x = np.arange(len(batch_sizes))  # x = [0, 1, 2, 3]
width = 0.35  # 柱子宽度

# 创建图表
fig, ax = plt.subplots(figsize=(10, 6))

# 绘制柱状图（所有柱子等间距排列）
bars = ax.bar(x, tflops, width, color=['skyblue', 'orange', 'skyblue', 'orange'], edgecolor='black')

# 设置横坐标标签（直接显示batch size）
ax.set_xticks(x)
ax.set_xticklabels(batch_sizes)
ax.set_xlabel('Batch Size')
ax.set_ylabel('TFLOPS')
ax.set_title('TFLOPS Performance Comparison')

# 添加分组分隔线
ax.axvline(x=1.5, color='red', linestyle='--', alpha=0.5)
ax.text(0.5, max(tflops)*0.95, 'Small Batch', ha='center', color='red')
ax.text(2.5, max(tflops)*0.95, 'Large Batch', ha='center', color='red')

# 添加数值标签
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height, 
            f'{height}', ha='center', va='bottom')
plt.savefig('batch_size_vs_tflops_comparison.png', dpi=300, bbox_inches='tight')