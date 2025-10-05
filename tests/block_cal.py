num_expert = [2,4,8,16,32,64,128]
block_m = [256,256,256,256,256,256,256]
block_n = [112,112,112,128,128,128,128]
token_num =1024
n_dim = 1536



for i in range(len(num_expert)):
    block_num = num_expert[i] * ((token_num + block_m[i] - 1) // block_m[i]) * ((n_dim + block_n[i] - 1) // block_n[i])
    print("block_num: ",block_num)
