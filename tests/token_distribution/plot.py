import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# 读取数据
file1 = "/mnt/jhe_volume/DeepGEMM/tests/token_distribution/expert_token_stats_4.csv"
file2 = "/mnt/jhe_volume/DeepGEMM/tests/token_distribution/expert_token_stats_13.csv"

def load_and_sort(file_path):
    """加载数据并按token_count降序排序，重置索引为排名（0=最高）"""
    data = pd.read_csv(file_path)
    all_expert_ids = pd.DataFrame({'expert_id': range(128)})
    merged = all_expert_ids.merge(data, on='expert_id', how='left').fillna(0)
    sorted_data = merged.sort_values('token_count', ascending=False).reset_index(drop=True)
    sorted_data['rank'] = sorted_data.index
    return sorted_data

data1 = load_and_sort(file1)
data2 = load_and_sort(file2)

# 创建画布并设置坐标轴相交于原点
plt.figure(figsize=(18, 7))
ax = plt.gca()  # 获取当前坐标轴

# 设置坐标轴在原点相交
ax.spines['left'].set_position('zero')
ax.spines['bottom'].set_position('zero')
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

# --- 绘制 File1 (蓝色) ---
mask1_solid = data1['rank'] <= 64
mask1_dashed = data1['rank'] > 64
line1_solid, = plt.plot(data1.loc[mask1_solid, 'rank'], data1.loc[mask1_solid, 'token_count'], 
                       marker='o', markersize=1, linestyle='-', linewidth=1.2, color='royalblue')
line1_dashed, = plt.plot(data1.loc[mask1_dashed, 'rank'], data1.loc[mask1_dashed, 'token_count'], 
                        marker='o', markersize=1, linestyle='--', linewidth=1.2, color='royalblue')

# --- 绘制 File2 (红色) ---
mask2_solid = data2['rank'] <= 64
mask2_dashed = data2['rank'] > 64
line2_solid, = plt.plot(data2.loc[mask2_solid, 'rank'], data2.loc[mask2_solid, 'token_count'], 
                       marker='s', markersize=1, linestyle='-', linewidth=1.2, color='coral')
line2_dashed, = plt.plot(data2.loc[mask2_dashed, 'rank'], data2.loc[mask2_dashed, 'token_count'], 
                        marker='s', markersize=1, linestyle='--', linewidth=1.2, color='coral')

plt.axhline(y=256, color='royalblue', linestyle='-', linewidth=1.5, alpha=0.7)
plt.text(5, 256+15, f'TFLOPS: 610', color='royalblue', fontsize=11,
         bbox=dict(facecolor='white', edgecolor='royalblue', alpha=0.8))

# 红色水平线 (y=832)
plt.axhline(y=832, color='coral', linestyle='-', linewidth=1.5, alpha=0.7)
plt.text(5, 832+15, f'TFLOPS: 793', color='coral', fontsize=11,
         bbox=dict(facecolor='white', edgecolor='coral', alpha=0.8))

# --- 添加虚线起始点到Y轴的连接线 ---
y_ref = 200
plt.axhline(y=y_ref, color='gray', linestyle=':', linewidth=1, alpha=0.7)
# plt.text(5, y_ref+10, f'Reference: {y_ref} tokens', color='gray', fontsize=10, 
#          bbox=dict(facecolor='white', alpha=0.7))
# --- 计算标注位置参数 ---
y_min = min(data1['token_count'].min(), data2['token_count'].min())
y_span = max(data1['token_count'].max(), data2['token_count'].max()) - y_min

# --- 添加TFLOPS标注 ---
# 蓝色标注
plt.text(64, y_min, f'Full: 620 TFLOPS', color='royalblue', fontsize=11,
         ha='center', va='bottom', bbox=dict(facecolor='white', edgecolor='royalblue', boxstyle='round,pad=0.5'))
plt.text(32, data1.loc[mask1_solid, 'token_count'].quantile(0.25), f'Hot: 694 TFLOPS', color='royalblue', fontsize=11,
         ha='center', va='center', bbox=dict(facecolor='white', edgecolor='royalblue', boxstyle='round,pad=0.5'))
plt.text(96, data1.loc[mask1_dashed, 'token_count'].quantile(0.25)-100, f'Cold: 341 TFLOPS', color='royalblue', fontsize=11,
         ha='center', va='center', bbox=dict(facecolor='white', edgecolor='royalblue', boxstyle='round,pad=0.5'))

# 红色标注
plt.text(64, y_min + y_span*0.40, f'Full: 790 TFLOPS', color='coral', fontsize=11,
         ha='center', va='center', bbox=dict(facecolor='white', edgecolor='coral', boxstyle='round,pad=0.5'))
plt.text(20, data2.loc[mask2_solid, 'token_count'].quantile(0.30)+200, f'Hot: 810 TFLOPS', color='coral', fontsize=11,
         ha='left', va='top', bbox=dict(facecolor='white', edgecolor='coral', boxstyle='round,pad=0.5'))
plt.text(135, data2.loc[mask2_dashed, 'token_count'].quantile(0.1)+300, f'Cold: 716 TFLOPS', color='coral', fontsize=11,
         ha='right', va='top', bbox=dict(facecolor='white', edgecolor='coral', boxstyle='round,pad=0.5'))

# 图表美化
plt.title('Token Count with Segmented TFLOPS Annotation', fontsize=16, pad=20)
plt.xlabel('Expert Rank (0 = Highest Token Count)', fontsize=12, labelpad=15)  # 调整标签位置
plt.ylabel('Token Count', fontsize=12, labelpad=15)
plt.grid(alpha=0.2, linestyle=':')

# 调整坐标轴范围确保原点可见
plt.xlim(left=-5)  # X轴向左延伸5个单位
plt.ylim(bottom=-50)  # Y轴向下延伸50个单位

# 图例
legend_elements = [
    Line2D([0], [0], color='royalblue', lw=2, label='chunked 4k'),
    Line2D([0], [0], color='coral', lw=2, label='chunked 13k')
]
plt.legend(handles=legend_elements, fontsize=11, loc='upper right')

# 保存图片
output_path = "token_count_with_tflops_origin.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"图表已保存至：{output_path}")

plt.show()