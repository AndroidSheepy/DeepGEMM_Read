import pandas as pd

# 1. 定义CSV文件列表
csv_files = [
    "decode_expert_128_no_reorder.csv",
    "decode_expert_256_no_reorder.csv",
    "decode_expert_512_no_reorder.csv",
    "decode_expert_1024_no_reorder.csv"
]

# 2. 初始化一个空的DataFrame，行索引为0-127
df_combined = pd.DataFrame(index=range(128))

# 3. 逐个读取CSV文件并合并
for file in csv_files:
    # 提取列名（如 "128_no_reorder"）
    col_name = file.split("_")[2] + "_" + file.split("_")[4].replace(".csv", "")
    


    
    # 读取CSV文件
    df = pd.read_csv(file)
    
    # 设置expert_id为索引，并提取token_count列
    df.set_index("expert_id", inplace=True)
    
    # 将数据合并到主DataFrame
    df_combined[col_name] = df["token_count"]

# 4. 保存为Excel文件
df_combined.to_excel("combined_expert_token_counts.xlsx")

print("Excel文件已生成：combined_expert_token_counts.xlsx")