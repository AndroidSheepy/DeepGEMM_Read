m = 55808 #* need to modify
n = 1536
k = 2048
num_exp = 128 #* need to modify

#* need to modify
h100_comp =800
h100_mem = 1000


comp = 2 * m* n * k / 1e12
mem = num_exp * k * n /(2**30)

#* need to modify 
running_time = 730 /(1e6)

intensity = comp / mem
turning_point = h100_comp / h100_mem

ideal_TFLOPS = min(intensity * h100_mem, h100_comp)
actual_TFLOPS = comp / running_time

print(f"H100 turing point: {turning_point:.2f}, current intensity: {intensity:.2f}, ideal TFLOPS: {ideal_TFLOPS:.2f}, actual TFLOPS: {actual_TFLOPS:.2f}")


