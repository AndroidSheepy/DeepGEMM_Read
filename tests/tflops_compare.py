import re

def extract_throughput(log_file):
    pattern = r"layer(\d+).*throughput:\s*([\d.]+)\s*TFLOPS"
    with open(log_file, 'r') as f:
        log_content = f.read()
    matches = re.findall(pattern, log_content)
    return {f"layer{int(layer)}": float(tflops) for layer, tflops in matches}

def calculate_improvement(throughput_650, throughput_813):
    improvement = {}
    for layer in throughput_650:
        if layer in throughput_813:
            tflops_650 = throughput_650[layer]
            tflops_813 = throughput_813[layer]
            improvement[layer] = (tflops_813 - tflops_650) / tflops_650 * 100
    return improvement

# 提取数据
throughput_650 = extract_throughput("100_all_layer.log")
throughput_813 = extract_throughput("125_all_layer.log")

# 计算提升比例
improvement = calculate_improvement(throughput_650, throughput_813)

# 输出结果
sorted_layers = sorted(improvement.keys(), key=lambda x: int(x[5:]))
for layer in sorted_layers:
    print(f"{layer}: {improvement[layer]:.2f}%")

avg_improvement = sum(improvement.values()) / len(improvement)
print(f"\nAverage improvement: {avg_improvement:.2f}%")