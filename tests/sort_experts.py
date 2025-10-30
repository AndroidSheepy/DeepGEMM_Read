import pandas as pd

# 读取csv文件
file_path = "decode_expert_token_stats_reqindex8192_8192.csv"
df = pd.read_csv(file_path)

# 打印列名，帮助你确认列名
print("列名：", df.columns)

# 列名分别为 'expert_id' 和 'token_count'
# 如果不对，请用 print(df.head()) 查看表格，然后替换下面的列名
sorted_df = df.sort_values(by="token_count", ascending=False)

# 打印排序结果
#print(sorted_df[['expert_id', 'tokens']])

# 如果想保存为新文件
sorted_df.to_csv("sorted_expert_tokens.csv", index=False)
