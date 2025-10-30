import pandas as pd

# 读取 csv 文件
file_path = "./sorted_expert_tokens.csv"  # 路径根据实际情况调整
df = pd.read_csv(file_path)

# 假设每一行代表一个专家，Token 数量在某一列，比如 "tokens" 或 "token_count" 等
# 你需要根据实际表头替换下面的 "tokens"
# 比如你的表是这样的: | expert_id | layer | tokens |
if "tokens" in df.columns:
    total_tokens = df["tokens"].sum()
elif "token_count" in df.columns:
    total_tokens = df["token_count"].sum()
else:
    # 如果不确定是哪一列，可以打印列名
    print("列名如下：", df.columns)
    # 比如手动指定列
    # total_tokens = df["你的列名"].sum()
    exit()

print(f"所有专家累计的 Token 总量为: {total_tokens}")
