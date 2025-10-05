# PyTorch has its own NVRTC, which may have a lower version than the system
# So try to disable PyTorch's NVRTC, or import NVRTC before PyTorch
import cuda.bindings.nvrtc as nvrtc
print(f'NVRTC version: {nvrtc.nvrtcVersion()[1:]}')

import random
import torch
from typing import List, Tuple

import deep_gemm
from deep_gemm import bench_kineto, calc_diff, ceil_div, get_col_major_tma_aligned_tensor
from deep_gemm.jit_kernels.utils import get_m_alignment_for_contiguous_layout


def per_token_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    pad_size = (128 - (n % 128)) % 128
    x = torch.nn.functional.pad(x, (0, pad_size), value=0) if pad_size > 0 else x
    x_view = x.view(m, -1, 128)
    x_amax = x_view.abs().float().amax(dim=2).view(m, -1).clamp(1e-4)
    fp8_data = (x_view * (448.0 / x_amax.unsqueeze(2))).to(torch.float8_e4m3fn)
    return fp8_data.view(m, n + pad_size)[:, :n], (x_amax / 448.0).view(m, -1)


def per_block_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 2
    m, n = x.shape
    x_padded = torch.zeros((ceil_div(m, 128) * 128, ceil_div(n, 128) * 128), dtype=x.dtype, device=x.device)
    x_padded[:m, :n] = x
    x_view = x_padded.view(-1, 128, x_padded.size(1) // 128, 128)
    x_amax = x_view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    x_scaled = (x_view * (448.0 / x_amax)).to(torch.float8_e4m3fn)
    return x_scaled.view_as(x_padded)[:m, :n].contiguous(), (x_amax / 448.0).view(x_view.size(0), x_view.size(2))


def construct(m: int, k: int, n: int) -> \
        Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    y = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    out = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    ref_out = x @ y.t()

    x_fp8, y_fp8 = per_token_cast_to_fp8(x), per_block_cast_to_fp8(y)
    # Transpose earlier so that the testing will not trigger transposing kernels
    x_fp8 = (x_fp8[0], get_col_major_tma_aligned_tensor(x_fp8[1]))
    return x_fp8, y_fp8, out, ref_out


#* [jqruan] Why it adds randomness in the token number?
def construct_contiguous_grouped(num_groups: int, expected_m_per_group: int, k: int, n: int, expert_distribution: List[int]) -> \
        Tuple[int, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    m = 0
    group_m_list = []
    m_aligned = get_m_alignment_for_contiguous_layout()

    if num_groups==1:
        group_m = m_aligned * ((expected_m_per_group + m_aligned -1)//m_aligned)
        m=group_m
        group_m_list.append(group_m)
    else:
        for i in range(num_groups):
            # group_m = m_aligned * random.randint(int(expected_m_per_group * 0.7) // m_aligned, int(expected_m_per_group * 1.3) // m_aligned)
            # m += group_m
            group_m = m_aligned * ((expert_distribution[i] + m_aligned -1 )//m_aligned)
            m+=group_m
            group_m_list.append(group_m)

    '''
    m_aligned = get_m_alignment_for_contiguous_layout()
    for i in range(num_groups):
        group_m = m_aligned * random.randint(int(expected_m_per_group * 0.7) // m_aligned, int(expected_m_per_group * 1.3) // m_aligned)
        m += group_m
        group_m_list.append(group_m)
    '''

    x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    y = torch.randn((num_groups, n, k), device='cuda', dtype=torch.bfloat16)    
    m_indices = torch.empty(m, device='cuda', dtype=torch.int32)
    out = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)
    ref_out = torch.randn((m, n), device='cuda', dtype=torch.bfloat16)

    start = 0
    for i, group_m in enumerate(group_m_list):
        end = start + group_m
        m_indices[start:end] = i
        ref_out[start:end] = x[start:end] @ y[i].t()
        start = end

    assert m % 4 == 0, f'TMA alignment error: {m}'
    x_fp8 = per_token_cast_to_fp8(x)
    y_fp8 = (torch.empty_like(y, dtype=torch.float8_e4m3fn), torch.empty((num_groups, ceil_div(n, 128), k // 128), device='cuda', dtype=torch.float))
    for i in range(num_groups):
        y_fp8[0][i], y_fp8[1][i] = per_block_cast_to_fp8(y[i])

    return m, x_fp8, y_fp8, m_indices, out, ref_out


def construct_masked_grouped(num_groups: int, m: int, k: int, n: int) -> \
        Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    x = torch.randn((num_groups, m, k), device='cuda', dtype=torch.bfloat16)
    y = torch.randn((num_groups, n, k), device='cuda', dtype=torch.bfloat16)
    out = torch.empty((num_groups, m, n), device='cuda', dtype=torch.bfloat16)
    ref_out = torch.einsum('gmk,gnk->gmn', x, y)

    assert m % 4 == 0, f'TMA alignment error: {m}'
    x_fp8 = (torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.empty((num_groups, m, k // 128), device='cuda', dtype=torch.float))
    y_fp8 = (torch.empty_like(y, dtype=torch.float8_e4m3fn), torch.empty((num_groups, ceil_div(n, 128), k // 128), device='cuda', dtype=torch.float))
    for i in range(num_groups):
        x_fp8[0][i], x_fp8[1][i] = per_token_cast_to_fp8(x[i])
        y_fp8[0][i], y_fp8[1][i] = per_block_cast_to_fp8(y[i])

    # Transpose earlier so that the testing will not trigger transposing kernels
    x_fp8 = (x_fp8[0], get_col_major_tma_aligned_tensor(x_fp8[1]))
    return x_fp8, y_fp8, out, ref_out


def construct_wgrad(m: int, k: int, n: int) -> \
        Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    y = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)
    residual = torch.randn((m, n), device='cuda', dtype=torch.float) * 10
    out = residual.clone()
    ref_out = residual + (x.float() @ y.float().t())

    x_fp8 = per_token_cast_to_fp8(x)
    y_fp8 = per_token_cast_to_fp8(y)

    # NOTES: please do inplace add on the `out` later
    return x_fp8, y_fp8, residual, out, ref_out


def construct_k_grouped_wgrad(m: int, n: int, k_sizes: List[int]) -> \
        Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, List[int]]:
    num_groups, total_k = len(k_sizes), sum(k_sizes)

    x_flat = torch.empty((m * total_k,), device='cuda', dtype=torch.bfloat16)
    y_flat = torch.empty((n * total_k,), device='cuda', dtype=torch.bfloat16)
    out = torch.zeros((num_groups, m, n), device='cuda', dtype=torch.float)
    ref_out = torch.zeros((num_groups, m, n), device='cuda', dtype=torch.float)

    # Fill tensors with data and compute reference output
    x_offset, y_offset = 0, 0
    for idx, k in enumerate(k_sizes):
        x_chunk = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
        y_chunk = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)

        x_flat[x_offset:x_offset + m * k].copy_(x_chunk.flatten())
        y_flat[y_offset:y_offset + n * k].copy_(y_chunk.flatten())
        ref_out[idx] = x_chunk.float() @ y_chunk.float().t()
        
        x_offset += m * k
        y_offset += n * k

    x_fp8_flat = torch.empty_like(x_flat, dtype=torch.float8_e4m3fn)
    y_fp8_flat = torch.empty_like(y_flat, dtype=torch.float8_e4m3fn)

    total_scale_factors = sum(ceil_div(k, 128) for k in k_sizes)
    x_scales = torch.empty((total_scale_factors, m), device='cuda', dtype=torch.float)
    y_scales = torch.empty((total_scale_factors, n), device='cuda', dtype=torch.float)
    
    # Cast to FP8 and prepare scale factors
    x_offset, y_offset, scale_offset = 0, 0, 0
    for k in k_sizes:
        x_fp8_chunk, x_scale_chunk = per_token_cast_to_fp8(x_flat[x_offset:x_offset + m * k].view(m, k))
        y_fp8_chunk, y_scale_chunk = per_token_cast_to_fp8(y_flat[y_offset:y_offset + n * k].view(n, k))

        x_fp8_flat[x_offset:x_offset + m * k].copy_(x_fp8_chunk.flatten())
        y_fp8_flat[y_offset:y_offset + n * k].copy_(y_fp8_chunk.flatten())
        
        num_scales = ceil_div(k, 128)
        x_scales[scale_offset:scale_offset + num_scales].copy_(x_scale_chunk.T)
        y_scales[scale_offset:scale_offset + num_scales].copy_(y_scale_chunk.T)
        
        x_offset += m * k
        y_offset += n * k
        scale_offset += num_scales
    
    return (x_fp8_flat, x_scales), (y_fp8_flat, y_scales), out, ref_out, k_sizes


def test_gemm() -> None:
    print('Testing GEMM:')
    for m in (64, 128, 4096):
        for k, n in [(576, 7168), (7168, 2112), (1536, 24576), (512, 32768), (16384, 7168), (7168, 4096), (2048, 7168)]:
            x_fp8, y_fp8, out, ref_out = construct(m, k, n)
            deep_gemm.gemm_fp8_fp8_bf16_nt(x_fp8, y_fp8, out)
            diff = calc_diff(out, ref_out)
            assert diff < 0.001, f'{m=}, {k=}, {n=}, {diff:.5f}'

            # Construct new tensors only once to avoid L2 cache acceleration (creating them puts them in L2)
            x_fp8, y_fp8, out, ref_out = construct(m, k, n)

            # noinspection PyShadowingNames
            def test_func():
                deep_gemm.gemm_fp8_fp8_bf16_nt(x_fp8, y_fp8, out)

            t = bench_kineto(test_func, 'fp8_gemm', suppress_kineto_output=True)
            print(f' > Performance (m={m:5}, n={n:5}, k={k:5}): {t * 1e6:4.0f} us | '
                  f'throughput: {2 * m * n * k / t / 1e12:4.0f} TFLOPS, '
                  f'{(m * k + k * n + m * n * 2) / 1e9 / t:4.0f} GB/s')
    print()


def test_m_grouped_gemm_contiguous() -> None:
    print('Testing grouped contiguous GEMM:')

    for k, n in ((2048, 1536), ):
        # TODO: make a stronger test

        masked_m_sample_0 = [1, 293, 944, 1407, 444, 182, 983, 888, 823, 1258, 521, 315, 165, 394, 642, 416, 909, 120, 966, 601, 545, 141, 23, 1432, 189, 237, 1112, 285, 515, 1134, 474, 355, 266, 237, 1070, 84, 148, 443, 675, 634, 283, 577, 654, 287, 280, 1858, 798, 159, 1247, 268, 600, 98, 320, 689, 84, 11, 234, 262, 1636, 214, 721, 268, 691, 533, 134, 219, 333, 960, 1013, 151, 541, 985, 226, 117, 585, 999, 1910, 786, 898, 41, 319, 96, 171, 1162, 108, 695, 1110, 141, 1533, 506, 934, 1035, 266, 111, 1149, 1146, 390, 167, 396, 934, 47, 234, 33, 261, 485, 569, 210, 1193, 129, 444, 69, 142, 33, 934, 1035, 649, 1729, 257, 214, 759, 74, 58, 1299, 1604, 676, 219, 438, 896] 
        masked_m_sample_1 = [1, 15, 104, 374, 185, 96, 320, 100, 76, 296, 227, 46, 28, 44, 51, 157, 152, 27, 208, 106, 81, 20, 16, 410, 22, 20, 117, 13, 93, 151, 85, 13, 48, 39, 171, 8, 7, 84, 66, 82, 14, 79, 170, 14, 34, 318, 89, 21, 256, 37, 130, 25, 32, 78, 13, 1, 25, 31, 469, 14, 84, 32, 99, 23, 12, 27, 31, 128, 115, 19, 180, 136, 67, 7, 114, 118, 371, 142, 153, 10, 75, 6, 113, 153, 8, 50, 294, 26, 349, 38, 124, 142, 16, 15, 253, 278, 51, 10, 29, 122, 5, 15, 1, 19, 46, 82, 24, 218, 26, 50, 11, 31, 3, 125, 115, 79, 343, 20, 26, 352, 21, 31, 172, 326, 106, 133, 80, 311]
        masked_m_sample_2 = [266, 237, 1070, 84, 148, 443, 675, 634, 283, 577, 654, 287, 280, 1858, 798, 159, 1247, 268, 600, 98, 320, 689, 84, 11, 234, 262, 1636, 214, 721, 268, 691, 533]
        masked_m_sample_3 = [48, 39, 171, 8, 7, 84, 66, 82, 14, 79, 170, 14, 34, 318, 89, 21, 256, 37, 130, 25, 32, 78, 13, 1, 25, 31, 469, 14, 84, 32, 99, 23]
        masked_m_sample_4 = [1, 15, 104, 374, 185, 96, 320, 100, 76, 296, 227, 46, 28, 44, 51, 157, 152, 27, 208, 106, 81, 20, 16, 410, 22, 20, 117, 13, 93, 151, 85, 13]
        masked_m_sample_5 = [1, 293, 944, 1407, 444, 182, 983, 888, 823, 1258, 521, 315, 165, 394, 642, 416, 909, 120, 966, 601, 545, 141, 23, 1432, 189, 237, 1112, 285, 515, 1134, 474, 355]
        #masked_m_sample_0 = [48,34,37,194,27,34,91,18,6,217,3,8,17,11,20,6]


        expert_distribution = masked_m_sample_3
        num_groups = len(expert_distribution)
        expected_m_per_group = sum(expert_distribution)// len(expert_distribution) +1

        m, x_fp8, y_fp8, m_indices, out, ref_out = construct_contiguous_grouped(num_groups, expected_m_per_group, k, n,expert_distribution)
        deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_contiguous(x_fp8, y_fp8, out, m_indices)
        diff = calc_diff(out, ref_out)
        assert diff < 0.001, f'{m=}, {k=}, {n=}, {diff:.5f}'

        # Construct new tensors only once to avoid L2 cache acceleration (creating them puts them in L2)
        m, x_fp8, y_fp8, m_indices, out, ref_out = construct_contiguous_grouped(num_groups, expected_m_per_group, k, n,expert_distribution)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_contiguous(x_fp8, y_fp8, out, m_indices)

        t = bench_kineto(test_func, 'fp8_gemm', suppress_kineto_output=True)
        print(f' > Performance ({num_groups=}, valid_m={sum(expert_distribution):4}, n={n:4}, k={k:4}): {t * 1e6:4.0f} us | '
              f'throughput: {2 * sum(expert_distribution) * n * k / t / 1e12:4.0f} TFLOPS, '
              f'{(m * k + num_groups * k * n + m * n * 2) / 1e9 / t:4.0f} GB/s')
    print()


def test_m_grouped_gemm_masked() -> None:
    print('Testing grouped masked GEMM:')
    accumulation = False
    for m in (6144,):  #todo need to modify
        for k, n in ((2048,1536),):
            
            print("[jqruan] m_padding is: ",m)

            original_list = [8, 205, 939, 1477, 695, 257, 1064, 844, 841, 1405, 785, 310, 157, 413, 605, 479, 876, 126, 1006, 594, 519, 133, 36, 1556, 170, 226, 901, 180, 511, 1123, 500, 242, 239, 201, 1080, 81, 85, 392, 553, 609, 235, 592, 661, 197, 220, 1997, 756, 169, 1369, 214, 624, 86, 284, 572, 71, 18, 184, 275, 1862, 180, 686, 274, 716, 406, 110, 173, 322, 987, 892, 139, 666, 913, 210, 95, 649, 967, 1922, 787, 877, 60, 342, 54, 278, 1150, 92, 540, 1138, 140, 1773, 328, 926, 1068, 242, 123, 1132, 1090, 357, 112, 321, 894, 37, 165, 22, 206, 410, 566, 207, 1089, 126, 406, 68, 169, 36, 755, 1018, 693, 1838, 223, 188, 1129, 99, 110, 1220, 1682, 717, 340, 488, 1053]
            split_256 = [768, 1280, 512, 256, 1024, 768, 768, 1280, 768, 256, 256, 512, 256, 768, 768, 512, 512, 1536, 768, 256, 1024, 256, 1024, 256, 512, 512, 512, 512, 1792, 512, 1280, 512, 256, 512, 256, 1792, 512, 256, 512, 256, 256, 768, 768, 512, 768, 512, 768, 1792, 768, 768, 256, 256, 1024, 512, 1024, 1536, 256, 768, 1024, 1024, 1024, 256, 256, 768, 256, 512, 1024, 256, 512, 768, 512, 1792, 1024, 1024, 1536, 512, 256, 256, 1024]
            split_128 = [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128]
            split_64 = [8, 77, 43, 69, 55, 1, 40, 76, 73, 125, 17, 54, 29, 29, 93, 95, 108, 126, 110, 82, 7, 5, 36, 20, 42, 98, 5, 52, 127, 99, 116, 114, 111, 73, 56, 81, 85, 8, 41, 97, 107, 80, 21, 69, 92, 77, 116, 41, 89, 86, 112, 86, 28, 60, 71, 18, 56, 19, 70, 52, 46, 18, 76, 22, 110, 45, 66, 91, 124, 11, 26, 17, 82, 95, 9, 71, 2, 19, 109, 60, 86, 54, 22, 126, 92, 28, 114, 12, 109, 72, 30, 44, 114, 123, 108, 66, 101, 112, 65, 126, 37, 37, 22, 78, 26, 54, 79, 65, 126, 22, 68, 41, 36, 115, 122, 53, 46, 95, 60, 105, 99, 110, 68, 18, 77, 84, 104, 29]

            request_500=[3, 28, 131, 36, 68, 176, 9, 20, 106, 101, 10, 6, 11, 6, 120, 36, 2, 138, 28, 17, 11, 10, 141, 4, 3, 50, 1, 34, 31, 9, 3, 19, 11, 44, 2, 27, 22, 13, 5, 29, 74, 9, 12, 52, 17, 6, 66, 12, 48, 14, 2, 19, 1, 12, 10, 137, 25, 8, 28, 5, 4, 10, 8, 21, 22, 5, 123, 23, 44, 2, 27, 17, 50, 18, 20, 4, 37, 2, 96, 24, 3, 4, 44, 7, 64, 5, 25, 19, 5, 149, 113, 20, 2, 22, 3, 1, 3, 7, 8, 4, 33, 7, 9, 1, 16, 18, 20, 10, 70, 3, 1, 225, 4, 15, 53, 38, 39, 77, 27, 191]
            request_1000=[9, 52, 251, 115, 84, 272, 34, 42, 196, 175, 25, 16, 21, 23, 141, 88, 7, 163, 60, 41, 13, 13, 312, 14, 11, 82, 5, 61, 93, 47, 7, 40, 18, 103, 2, 1, 52, 46, 34, 7, 47, 130, 12, 19, 173, 38, 14, 148, 27, 101, 18, 11, 47, 5, 1, 20, 21, 323, 2, 50, 17, 55, 11, 9, 17, 19, 61, 61, 13, 140, 70, 56, 3, 71, 50, 187, 80, 76, 5, 55, 4, 102, 70, 3, 19, 160, 20, 191, 15, 70, 56, 6, 6, 203, 196, 36, 1, 10, 52, 4, 7, 1, 10, 23, 25, 14, 122, 12, 22, 4, 26, 1, 65, 53, 36, 189, 10, 10, 300, 13, 24, 106, 156, 76, 122, 50, 260]
            request_2000=[1, 23, 159, 435, 214, 101, 348, 155, 115, 356, 252, 59, 38, 65, 78, 168, 190, 32, 241, 133, 106, 25, 17, 453, 33, 32, 155, 20, 118, 194, 106, 22, 60, 44, 228, 11, 8, 98, 85, 124, 26, 114, 190, 18, 47, 424, 129, 28, 320, 44, 155, 27, 55, 95, 19, 1, 35, 40, 549, 26, 113, 40, 138, 35, 17, 32, 50, 171, 158, 24, 201, 180, 70, 12, 138, 160, 477, 181, 189, 13, 89, 7, 120, 206, 13, 78, 332, 32, 451, 56, 160, 206, 34, 22, 290, 326, 69, 18, 45, 172, 7, 19, 1, 34, 62, 122, 31, 257, 29, 76, 13, 37, 3, 158, 162, 112, 428, 31, 36, 386, 24, 34, 220, 425, 145, 137, 103, 339]
            request_4000=[4, 60, 410, 723, 363, 141, 544, 365, 326, 659, 411, 127, 74, 173, 221, 247, 389, 54, 449, 256, 233, 46, 21, 753, 67, 92, 360, 58, 222, 463, 207, 73, 103, 83, 488, 27, 24, 177, 203, 279, 87, 255, 344, 54, 91, 854, 312, 72, 647, 74, 298, 42, 119, 217, 31, 5, 79, 119, 912, 71, 312, 91, 306, 128, 42, 67, 138, 433, 385, 51, 331, 423, 107, 28, 290, 397, 891, 368, 376, 29, 153, 19, 166, 481, 31, 219, 559, 53, 810, 135, 387, 478, 103, 53, 523, 547, 139, 39, 118, 385, 15, 56, 3, 80, 152, 244, 82, 498, 54, 174, 27, 72, 10, 344, 424, 284, 843, 79, 84, 596, 46, 52, 515, 771, 309, 187, 217, 533]
            request_8000=[8, 175, 833, 1326, 644, 236, 954, 746, 729, 1256, 708, 270, 143, 374, 533, 436, 773, 117, 890, 540, 479, 113, 30, 1375, 149, 208, 782, 156, 455, 1000, 451, 210, 208, 181, 958, 71, 70, 349, 482, 558, 205, 513, 595, 168, 196, 1775, 669, 144, 1235, 184, 552, 74, 252, 491, 65, 16, 167, 248, 1665, 157, 610, 241, 631, 354, 95, 146, 288, 893, 783, 119, 604, 804, 189, 80, 576, 850, 1720, 694, 778, 55, 296, 43, 258, 1019, 77, 463, 1012, 124, 1586, 276, 823, 967, 217, 108, 999, 976, 319, 102, 292, 785, 35, 144, 18, 181, 346, 496, 178, 970, 112, 364, 63, 151, 29, 665, 909, 629, 1644, 196, 170, 1026, 89, 96, 1078, 1508, 619, 314, 424, 947]
            request_21000=[10, 612, 2237, 3345, 1307, 502, 2368, 2042, 2009, 3070, 1446, 751, 369, 934, 1484, 1041, 2066, 290, 2311, 1371, 1273, 345, 69, 3425, 423, 563, 2406, 575, 1190, 2620, 1129, 735, 601, 517, 2563, 197, 282, 1006, 1429, 1442, 606, 1388, 1560, 582, 609, 4386, 1799, 379, 3027, 591, 1465, 220, 718, 1473, 187, 34, 497, 614, 3969, 492, 1644, 618, 1643, 1128, 302, 476, 751, 2285, 2265, 352, 1386, 2211, 515, 252, 1441, 2273, 4389, 1848, 2065, 114, 771, 187, 517, 2683, 232, 1467, 2606, 355, 3692, 1006, 2191, 2407, 608, 271, 2693, 2577, 883, 346, 850, 2142, 100, 468, 74, 546, 1055, 1326, 511, 2670, 282, 1022, 163, 375, 74, 1976, 2409, 1591, 4099, 561, 484, 2102, 210, 211, 2935, 3734, 1638, 639, 1112, 2240]


            # Test correctness
            #masked_m_sample_0 = [1, 293, 944, 1407, 444, 182, 983, 888, 823, 1258, 521, 315, 165, 394, 642, 416, 909, 120, 966, 601, 545, 141, 23, 1432, 189, 237, 1112, 285, 515, 1134, 474, 355, 266, 237, 1070, 84, 148, 443, 675, 634, 283, 577, 654, 287, 280, 1858, 798, 159, 1247, 268, 600, 98, 320, 689, 84, 11, 234, 262, 1636, 214, 721, 268, 691, 533, 134, 219, 333, 960, 1013, 151, 541, 985, 226, 117, 585, 999, 1910, 786, 898, 41, 319, 96, 171, 1162, 108, 695, 1110, 141, 1533, 506, 934, 1035, 266, 111, 1149, 1146, 390, 167, 396, 934, 47, 234, 33, 261, 485, 569, 210, 1193, 129, 444, 69, 142, 33, 934, 1035, 649, 1729, 257, 214, 759, 74, 58, 1299, 1604, 676, 219, 438, 896]
            #masked_m_sample_1 = [1, 15, 104, 374, 185, 96, 320, 100, 76, 296, 227, 46, 28, 44, 51, 157, 152, 27, 208, 106, 81, 20, 16, 410, 22, 20, 117, 13, 93, 151, 85, 13, 48, 39, 171, 8, 7, 84, 66, 82, 14, 79, 170, 14, 34, 318, 89, 21, 256, 37, 130, 25, 32, 78, 13, 1, 25, 31, 469, 14, 84, 32, 99, 23, 12, 27, 31, 128, 115, 19, 180, 136, 67, 7, 114, 118, 371, 142, 153, 10, 75, 6, 113, 153, 8, 50, 294, 26, 349, 38, 124, 142, 16, 15, 253, 278, 51, 10, 29, 122, 5, 15, 1, 19, 46, 82, 24, 218, 26, 50, 11, 31, 3, 125, 115, 79, 343, 20, 26, 352, 21, 31, 172, 326, 106, 133, 80, 311]
            #masked_m_sample_2 = [266, 237, 1070, 84, 148, 443, 675, 634, 283, 577, 654, 287, 280, 1858, 798, 159, 1247, 268, 600, 98, 320, 689, 84, 11, 234, 262, 1636, 214, 721, 268, 691, 533]
            #masked_m_sample_3 = [48, 39, 171, 8, 7, 84, 66, 82, 14, 79, 170, 14, 34, 318, 89, 21, 256, 37, 130, 25, 32, 78, 13, 1, 25, 31, 469, 14, 84, 32, 99, 23]
            #masked_m_sample_4 = [1, 15, 104, 374, 185, 96, 320, 100, 76, 296, 227, 46, 28, 44, 51, 157, 152, 27, 208, 106, 81, 20, 16, 410, 22, 20, 117, 13, 93, 151, 85, 13]
            #masked_m_sample_5 = [1, 293, 944, 1407, 444, 182, 983, 888, 823, 1258, 521, 315, 165, 394, 642, 416, 909, 120, 966, 601, 545, 141, 23, 1432, 189, 237, 1112, 285, 515, 1134, 474, 355]
            # masked_m_sample_1 = [1, 338, 997, 1381, 450, 196, 970, 885, 898, 1194, 488, 337, 166, 417, 683, 475, 863, 137, 992, 540, 571, 184, 29, 1310, 173, 278, 1174, 343, 516, 1088, 401, 422, 287, 253, 1153, 115, 134, 503, 633, 633, 278, 597, 772, 319, 357, 1592, 747, 189, 1270, 313, 647, 96, 351, 633, 95, 12, 237, 251, 1447, 257, 713, 255, 734, 543, 178, 244, 319, 1002, 1052, 207, 566, 973, 251, 134, 612, 903, 1752, 819, 887, 38, 340, 110, 201, 1114, 106, 631, 1090, 202, 1254, 480, 958, 977, 280, 123, 1195, 1137, 409, 215, 388, 907, 84, 214, 54, 257, 477, 574, 270, 1172, 124, 493, 88, 191, 18, 853, 1057, 737, 1643, 253, 253, 635, 116, 119, 1192, 1429, 698, 250, 490, 892]
            # masked_m_sample_2 = [8, 201, 902, 1374, 415, 236, 987, 905, 889, 1215, 572, 349, 212, 504, 620, 513, 869, 134, 900, 550, 575, 212, 77, 1346, 217, 280, 1181, 201, 556, 1130, 397, 243, 296, 212, 1132, 136, 146, 479, 594, 616, 260, 613, 863, 322, 368, 1602, 724, 170, 1253, 290, 623, 212, 373, 656, 127, 25, 257, 341, 1485, 251, 680, 296, 746, 448, 206, 189, 338, 1106, 1110, 172, 549, 942, 278, 165, 544, 889, 1710, 804, 875, 66, 289, 157, 248, 1059, 184, 512, 1066, 205, 1251, 383, 973, 945, 240, 221, 1149, 1231, 316, 193, 345, 872, 95, 254, 63, 255, 403, 499, 237, 1109, 162, 456, 172, 183, 42, 821, 1128, 755, 1637, 268, 320, 646, 215, 106, 1091, 1553, 727, 301, 473, 881]
            # masked_m_sample_3 = [11, 201, 939, 1378, 374, 219, 997, 842, 964, 1230, 492, 336, 185, 479, 650, 477, 915, 119, 881, 563, 557, 192, 87, 1304, 185, 319, 1240, 185, 579, 1195, 377, 240, 262, 251, 1190, 144, 149, 449, 609, 572, 280, 625, 928, 275, 332, 1598, 737, 195, 1383, 328, 636, 192, 371, 623, 95, 32, 266, 337, 1389, 283, 720, 327, 880, 447, 175, 211, 348, 1022, 1132, 191, 570, 1010, 259, 147, 425, 861, 1608, 703, 815, 61, 306, 140, 225, 1048, 181, 559, 997, 187, 1311, 374, 993, 974, 246, 169, 1174, 1278, 296, 184, 437, 902, 70, 314, 64, 274, 414, 573, 272, 1059, 189, 510, 117, 210, 22, 853, 1078, 742, 1569, 316, 257, 578, 184, 119, 1139, 1508, 743, 276, 506, 908]
            # masked_m_sample_4 = [428, 214, 307, 55, 252, 358, 103, 201, 905, 193, 817, 174, 455, 3787, 53, 12, 454, 1238, 1009, 73, 52, 916, 2014, 130, 521, 574, 414, 260, 83, 9, 677, 285, 23, 306, 1694, 435, 386, 560, 103, 287, 57, 497, 770, 135, 91, 642, 41, 1659, 1108, 305, 278, 997, 130, 280, 770, 287, 1100, 108, 515, 216, 71, 1159, 219, 1139, 489, 65, 938, 271, 1349, 14, 1546, 393, 71, 259, 1851, 1037, 237, 202, 1440, 145, 1965, 40, 1837, 268, 187, 378, 336, 1102, 138, 107, 506, 45, 207, 227, 548, 483, 1164, 599, 98, 444, 345, 34, 1400, 536, 94, 1354, 337, 1964, 638, 162, 217, 1262, 182, 87, 131, 954, 1073, 1429, 21, 807, 242, 50, 835, 170, 44, 1281, 1610, 356]
            # masked_m_sample= [8 ,6 ,11,29 ,7 ,6,12 ,2 ,1,64 ,1 ,0 ,2 ,1 ,2 ,0 ,3 ,0 ,5 ,1 ,9,12 ,2 ,1
#   ,8 ,17  ,5  ,1  ,4  ,3  ,9 ,56]
            # masked_m_sample_0= [8,6,11,29,7,6,12,2,1,32,1,0,2,1,2,0,3,0,5,1,9,12,2,1,8,17,5,1,4,3,9,32]
            # masked_m_sample_1 = [7,5,6,39,10,9,15,1,3,51,0,0,3,2,2,0,3,1,3,4,12,15,6,3,5,16,11,2,4,1,1,51]
            # masked_m_sample_2 = [10,4,6,33,10,11,20,4,1,46,1,0,5,2,4,0,1,1,5,9,15,16,6,2,2,17,8,0,7,0,6,44]
            # masked_m_sample_0 = [8,6,11,29,7,6,12,2,1,32,1,0,2,1,2,0,3,0,5,1,9,12,2,1,8,17,5,1,4,3,9,32]
            # masked_m_sample_1 = [8,6,11,29,7,6,12,2,1,32,1,0,2,1,2,0,3,0,5,1,9,12,2,1,8,17,5,1,4,3,9,32]
            # masked_m_sample_2 = [8,6,11,29,7,6,12,2,1,32,1,0,2,1,2,0,3,0,5,1,9,12,2,1,8,17,5,1,4,3,9,32]
            # masked_m_sample_3 = masked_m_sample_0+masked_m_sample_1+masked_m_sample_2
            # masked_m_sample_3 = [10,4,6,33,10,11,20,4,1,46,1,0,5,2,4,0,1,1,5,9,15,16,6,2,2,17,8,0,7,0,6,44]
            # masked_m_sample_3 = [64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64]
            # masked_m_sample_0 = [512]*128
            # masked_m_sample_1 = [128]*128
            # masked_m_sample_2 = [256]*128
            # masked_m_sample_3 = [512]*128

            # print(masked_m_sample_3)
            # masked_m_sample_0 = [48,34,37,194,27,34,91,18,6,217,3,8,17,11,20,6]
            # masked_m_sample_1 = [51,35,40,188,34,32,89,14,13,198,7,3,15,7,21,6]
            # masked_m_sample_2 = [60,31,39,171,37,29,90,25,12,198,6,5,18,9,25,4]
            # masked_m_sample = [masked_m_sample_4]
            # masked_m_sample_5 = [530]*64+[530]*64
            '''
            expert_num_test = []
            for exponent in range(0,1):
                #expert_num_test.append([m]*(2**exponent))
                expert_num_test.append([m]*(7))
            '''

            masked_m_sample = [request_21000,]  #todo [jqruan] modify this to test different input batch
            # masked_m_sample = [masked_m_sample_0,masked_m_sample_1,masked_m_sample_2,masked_m_sample_3,masked_m_sample_4]
            # print(f'begin:{sum(masked_m_sample[0]),sum(masked_m_sample[1]),sum(masked_m_sample[2])}')
            for i in range(len(masked_m_sample)):
                rr = 0
                if accumulation:  #* [jqruan] False here
                    masked_m_new = []
                    for j in range(len(masked_m_sample[i])):
                        if i == len(masked_m_sample)-1:
                            masked_m_new = masked_m_sample[i]
                        else:
                            if masked_m_sample[i][j] >10:
                                masked_m_new.append(masked_m_sample[i][j])
                            else:
                                masked_m_sample[i+1][j] += masked_m_sample[i][j]
                    if i != len(masked_m_sample)-1:
                        
                        print(masked_m_sample[i+1])

            # masked_m_sample =  [x for x in masked_m_sample if x >10]
            # print(masked_m_sample)
                else:
                    masked_m_new = masked_m_sample[i]
                # print(f'masked_m_new: {masked_m_new}')
                rr+=sum(masked_m_sample[i])
                masked_m_sample_sum = sum(masked_m_new)
                p = rr - masked_m_sample_sum
                print(f'have {sum(masked_m_sample[i])} execute {masked_m_sample_sum} p:{p}')

                num_groups = len(masked_m_new)
                # masked_m_candidates = list(filter(lambda candidate: candidate <= m, (63, 128, 192, 256, 320, 384)))
                # for i in range(10):
                x_fp8, y_fp8, out, ref_out = construct_masked_grouped(num_groups, m, k, n)

                masked_m = torch.tensor(masked_m_new, device='cuda', dtype=torch.int)
                # for j in range(num_groups):
                #     masked_m[j] = random.choice(masked_m_candidates)
                # print(f'x_fp8.shape: {x_fp8[0].shape}, y_fp8.shape: {y_fp8[0].shape}, out.shape: {out.shape}, ref_out.shape: {ref_out.shape}')
                #* [jqruan] AVG of the recieved tokens in all experts
                #expected_m = min(int(masked_m.float().mean())+1, m)
                expected_m = min(ceil_div(sum(masked_m_new),num_groups), m)

                #* [jqruan] warmup of groupgemm
                deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_masked(x_fp8, y_fp8, out, masked_m, expected_m)
            

                for j in range(num_groups):  #* [jqruan] check if the difference is tolerable
                    diff = calc_diff(out[j, :masked_m[j].item()], ref_out[j, :masked_m[j].item()])
                    
                    assert diff < 0.001 or masked_m_new[j]==0 , f'{m=}, {k=}, {n=}, {j=}, masked_m={masked_m[j]}, {num_groups=}, {diff:.5f}'
                # print(f'------------------------------------------------')
                # Construct new tensors only once to avoid L2 cache acceleration (creating them puts them in L2)
                
                print()
                x_fp8, y_fp8, out, ref_out = construct_masked_grouped(num_groups, m, k, n)
                # masked_m = torch.ones((num_groups, ), device='cuda', dtype=torch.int) * m
                # print(f'x_fp8.shape: {x_fp8[0].shape}, y_fp8.shape: {y_fp8[0].shape}, out.shape: {out.shape}, ref_out.shape: {ref_out.shape}')
                # noinspection PyShadowingNames
                def test_func():
                    deep_gemm.m_grouped_gemm_fp8_fp8_bf16_nt_masked(x_fp8, y_fp8, out, masked_m, expected_m)

                # Test performance with fixed shapes
                t = bench_kineto(test_func, 'fp8_gemm', suppress_kineto_output=True)
                print(f' > Performance ({num_groups=}, masked_m_sample_sum ={masked_m_sample_sum :4}, n={n:4}, k={k:4}): {t * 1e6:4.0f} us | '
                    f'throughput: {2 * masked_m_sample_sum * n * k / t / 1e12:4.0f} TFLOPS, ')
                #   f'{(num_groups * (m * k + k * n + m * n * 2)) / 1e9 / t:4.0f} GB/s')


def test_wgrad_gemm():
    print('Testing weight gradient GEMM:')

    for k in (4096, 8192):
        for m, n in ((7168, 2112), (1536, 24576), (512, 32768), (16384, 7168), (7168, 4096), (2048, 7168)):
            # Test correctness
            x_fp8, y_fp8, residual, out, ref_out = construct_wgrad(m, k, n)
            deep_gemm.wgrad_gemm_fp8_fp8_fp32_nt(x_fp8, y_fp8, out)
            diff = calc_diff(out, ref_out)
            assert diff < 0.001, f'{m=}, {k=}, {n=}, {diff:.5f}'

            # Construct new tensors only once to avoid L2 cache acceleration (creating them puts them in L2)
            x_fp8, y_fp8, residual, out, ref_out = construct_wgrad(m, k, n)

            # noinspection PyShadowingNames
            def test_func():
                deep_gemm.wgrad_gemm_fp8_fp8_fp32_nt(x_fp8, y_fp8, out)

            t = bench_kineto(test_func, 'fp8_wgrad_gemm', suppress_kineto_output=True)
            print(f' > Performance (m={m:5}, n={n:5}, k={k:5}): {t * 1e6:4.0f} us | '
                  f'throughput: {2 * m * n * k / t / 1e12:4.0f} TFLOPS, '
                  f'{(m * k + k * n + m * n * 2) / 1e9 / t:4.0f} GB/s')
    print()


def test_k_grouped_wgrad_gemm():
    print('Testing grouped weight gradient GEMM:')

    for num_groups, base_k in ((4, 4096), (4, 8192), (8, 4096)):
        for m, n in ((7168, 4096), (2048, 7168)):
            # Vary k sizes around base_k
            k_sizes = [base_k + random.randint(-1, 1) * 128 for _ in range(num_groups - 1)]
            k_sizes.append(base_k * num_groups - sum(k_sizes))
            
            # Test correctness
            x_fp8, y_fp8, out, ref_out, k_sizes = construct_k_grouped_wgrad(m, n, k_sizes)
            deep_gemm.k_grouped_wgrad_gemm_fp8_fp8_fp32_nt(x_fp8, y_fp8, out, k_sizes)

            for idx in range(num_groups):
                diff = calc_diff(out[idx], ref_out[idx])
                assert diff < 0.001, f'{num_groups=}, {m=}, {n=}, k={k_sizes[idx]}, batch={idx}, {diff:.5f}'

            # Construct new tensors to avoid L2 cache acceleration
            x_fp8, y_fp8, out, ref_out, k_sizes = construct_k_grouped_wgrad(m, n, k_sizes)
            total_k = sum(k_sizes)
            
            def test_func():
                deep_gemm.k_grouped_wgrad_gemm_fp8_fp8_fp32_nt(x_fp8, y_fp8, out, k_sizes)
            
            t = bench_kineto(test_func, 'fp8_wgrad_gemm', suppress_kineto_output=True, with_multiple_kernels=True) * num_groups
            print(f' > Performance ({num_groups=}, m={m:5}, n={n:5}, avg_k={total_k//num_groups:5}): {t * 1e6:4.0f} us | '
                  f'throughput: {2 * num_groups * m * n * (total_k/num_groups) / t / 1e12:4.0f} TFLOPS, '
                  f'{(m * total_k + n * total_k + num_groups * m * n * 2) / 1e9 / t:4.0f} GB/s')
    print()


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    # test_gemm()
    # test_m_grouped_gemm_contiguous()
    test_m_grouped_gemm_masked()

    #test_wgrad_gemm()
    #test_k_grouped_wgrad_gemm()