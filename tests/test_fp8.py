import copy
import random
import time
import torch
from typing import List, Tuple

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]  # DG_720_test/DeepGEMM
print("REPO_ROOT:", REPO_ROOT)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))



import deep_gemm
from deep_gemm.testing import (
    bench, bench_kineto,
    calc_diff, count_bytes
)

from deep_gemm.utils import (
    align, ceil_div,
    per_token_cast_to_fp8, per_channel_cast_to_fp8, per_block_cast_to_fp8,
    get_mk_alignment_for_contiguous_layout
)

from generators import (
    KernelType, get_arch_major, get_ue8m0_usage,
    enumerate_normal, enumerate_m_grouped_contiguous, enumerate_m_grouped_masked, enumerate_k_grouped_contiguous,
    generate_normal, generate_m_grouped_contiguous, generate_m_grouped_masked, generate_k_grouped_contiguous
)


def test_gemm() -> None:
    print('Testing GEMM:')
    for kernel_type, m, n, k, major_a, major_b, accumulate, out_dtype in enumerate_normal(torch.float8_e4m3fn):
        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'
        out_opt    = 'FP32' if out_dtype == torch.float else 'BF16'
        acc_opt    = f'acc={int(accumulate)}'
        kernel_opt = f'1D1D' if kernel_type.is_1d1d() else '1D2D'
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
        recipe = (1, 1, 128) if kernel_type.is_1d1d() and accumulate else None

        for test_alias in (False, True):
            a, b, c, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type, use_ue8m0=use_ue8m0)
            func_name = f'fp8_gemm_{major_opt.lower() if test_alias else "nt"}'
            if test_alias:
                a = a if major_a.is_k_major() else (a[0].T, a[1].T)
                b = b if major_b.is_k_major() else (b[0].T, b[1].T)
                assert a[0].is_contiguous() and b[0].is_contiguous()
            getattr(deep_gemm, func_name)(a, b, d, c=c, disable_ue8m0_cast=disable_ue8m0_cast, recipe=recipe)
            diff = calc_diff(d, ref_d)
            assert diff < 0.001, (f'{m=}, {n=}, {k=}, {kernel_opt}, {major_opt=}, {accumulate=}, {out_dtype=}, '
                                  f'{diff:.5f}, alias={test_alias}')

        a, b, c, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type, use_ue8m0=use_ue8m0)
        t = bench_kineto(lambda: deep_gemm.fp8_gemm_nt(a, b, d, c=c, disable_ue8m0_cast=disable_ue8m0_cast, recipe=recipe),
                         'fp8_gemm', suppress_kineto_output=True)
        cublas_t, split_k_t = bench_kineto(lambda: deep_gemm.cublaslt_gemm_nt(a[0], b[0], d, c=c), ('nvjet', 'reduce'), suppress_kineto_output=True)
        print(f' > Perf (m={m:6}, n={n:6}, k={k:6}, {kernel_opt}, layout={major_opt}, {out_opt}, {acc_opt}): '
              f'{t * 1e6:4.0f} us | {2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{(count_bytes(a, b, d) + count_bytes(c) * int(accumulate)) / 1e9 / t:4.0f} GB/s | '
              f'{(cublas_t + split_k_t) / t:.2f}x cuBLAS')
    print()


def test_m_grouped_gemm_contiguous() -> None:
    print('Testing m-grouped contiguous GEMM:')

    for kernel_type, num_groups, expected_m_per_group, n, k, major_a, major_b in enumerate_m_grouped_contiguous(dtype=torch.float8_e4m3fn):
        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'
        kernel_opt = f'1D1D' if kernel_type.is_1d1d() else '1D2D'
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0

        for test_alias in (False, True):
            m, a, b, m_indices, d, ref_d = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b, use_ue8m0=use_ue8m0)
            func_name = f"m_grouped_fp8_gemm_{(major_opt.lower() if test_alias else 'nt')}_contiguous"
            if test_alias:
                assert major_a.is_k_major()
                b = b if major_b.is_k_major() else (b[0].mT, b[1].mT)
                assert a[0].is_contiguous() and b[0].is_contiguous()
            getattr(deep_gemm, func_name)(a, b, d, m_indices, disable_ue8m0_cast=disable_ue8m0_cast)
            d = torch.where((m_indices == -1).unsqueeze(1), torch.zeros_like(d), d)
            diff = calc_diff(d, ref_d)
            assert diff < 0.001, f'{m=}, {n=}, {k=}, {major_opt}, {kernel_opt}, {diff:.5f}, alias={test_alias}'
        m, a, b, m_indices, d, ref_d = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b, use_ue8m0=use_ue8m0)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(a, b, d, m_indices, disable_ue8m0_cast=disable_ue8m0_cast)

        t = bench_kineto(test_func, 'fp8_gemm', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=}, m={m:5}, n={n:6}, k={k:5}, {kernel_opt}, layout={major_opt}): '
              f'{t * 1e6:4.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{count_bytes(a, b, d) / 1e9 / t:4.0f} GB/s')
    print()


def test_m_grouped_gemm_masked() -> None:
    print('Testing m-grouped masked GEMM:')


    origin_800 = [158, 28, 18, 33, 68, 8, 5, 101, 111, 62, 14, 1, 7, 68, 16, 6, 140, 5, 74, 24, 51, 281, 115, 76, 117, 19, 76, 1, 31, 64, 63, 6, 3, 74, 18, 6, 4, 309, 0, 148, 3, 24, 133, 105, 0, 21, 34, 101, 19, 127, 61, 26, 9, 17, 29, 68, 17, 0, 86, 28, 20, 133, 2, 30, 134, 17, 0, 103, 44, 118, 24, 105, 7, 61, 7, 4, 1, 1, 44, 64, 4, 17, 112, 0, 5, 31, 85, 85, 17, 85, 34, 11, 89, 2, 44, 14, 346, 124, 57, 54, 40, 40, 20, 19, 5, 88, 3, 94, 3, 48, 7, 20, 16, 4, 39, 28, 125, 3, 3, 2, 8, 1, 92, 1, 5, 78, 151, 5]
    origin_2000 = [137, 57, 227, 162, 54, 5, 75, 118, 21, 16, 3, 105, 264, 74, 124, 7, 114, 115, 106, 4, 12, 256, 104, 217, 69, 25, 116, 103, 331, 255, 108, 207, 96, 92, 147, 41, 177, 46, 93, 14, 19, 141, 24, 83, 126, 106, 28, 100, 87, 94, 215, 460, 39, 188, 44, 1, 32, 169, 33, 102, 59, 323, 394, 198, 161, 208, 129, 193, 127, 213, 91, 182, 177, 191, 62, 135, 72, 274, 96, 71, 163, 180, 104, 167, 107, 31, 131, 190, 52, 38, 7, 158, 106, 249, 7, 80, 28, 226, 133, 39, 141, 138, 33, 241, 174, 180, 231, 151, 6, 74, 199, 255, 287, 19, 184, 21, 176, 47, 164, 76, 291, 31, 112, 64, 170, 186, 286, 123]


    origin_500 = [2, 3, 70, 140, 43, 15, 36, 27, 27, 4, 12, 8, 2, 10, 68, 60, 10, 6, 55, 12, 69, 37, 6, 5, 50, 14, 15, 44, 59, 11, 16, 18, 10, 77, 16, 41, 86, 45, 58, 44, 7, 25, 27, 110, 43, 16, 144, 30, 6, 16, 12, 62, 4, 7, 6, 34, 11, 49, 1, 9, 55, 86, 19, 26, 45, 27, 41, 35, 5, 10, 25, 1, 25, 2, 12, 0, 4, 13, 2, 10, 138, 18, 80, 9, 59, 8, 119, 14, 17, 3, 30, 28, 5, 30, 46, 68, 18, 13, 7, 50, 13, 8, 5, 79, 51, 43, 65, 6, 8, 72, 29, 68, 2, 3, 0, 2, 163, 17, 10, 24, 14, 46, 41, 18, 2, 10, 6, 42]

    max_m = 4096
    k = 4096
    n = 3072


    masked_m_sample = [origin_500,]  #todo [jqruan] modify this to test different input batch
    # masked_m_sample = [masked_m_sample_0,masked_m_sample_1,masked_m_sample_2,masked_m_sample_3,masked_m_sample_4]
    # print(f'begin:{sum(masked_m_sample[0]),sum(masked_m_sample[1]),sum(masked_m_sample[2])}')
    for i in range(len(masked_m_sample)):

        kernel_opt = '1D2D'
        use_ue8m0 = False
        disable_ue8m0_cast = not use_ue8m0
        
        masked_m_new = masked_m_sample[i]
        # print(f'masked_m_new: {masked_m_new}')

        num_groups = len(masked_m_new)
        # masked_m_candidates = list(filter(lambda candidate: candidate <= m, (63, 128, 192, 256, 320, 384)))
        # for i in range(10):

        expected_m_per_group = min(ceil_div(sum(masked_m_new),num_groups), max_m)

        masked_m = torch.tensor(masked_m_new, device='cuda', dtype=torch.int)
        # for j in range(num_groups):
        #     masked_m[j] = random.choice(masked_m_candidates)
        # print(f'x_fp8.shape: {x_fp8[0].shape}, y_fp8.shape: {y_fp8[0].shape}, out.shape: {out.shape}, ref_out.shape: {ref_out.shape}')
        #* [jqruan] AVG of the recieved tokens in all experts
        #expected_m = min(int(masked_m.float().mean())+1, m)

        
        test_stream = torch.cuda.Stream()
        for i in range(10):
            a, b, _, d, ref_d = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, k, use_ue8m0=use_ue8m0)
            handle = deep_gemm.prepare_m_grouped_fp8_gemm_nt_masked(a, b, d, masked_m, expected_m_per_group, disable_ue8m0_cast=disable_ue8m0_cast,sm_cap=114,stream=test_stream.cuda_stream)
            
            torch.cuda.synchronize()
            handle.run()
            test_stream.synchronize()
            
        

        # Test correctness
        for i in range(10):
            a, b, _, d, ref_d = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, k, use_ue8m0=use_ue8m0)
            deep_gemm.m_grouped_fp8_gemm_nt_masked(a, b, d, masked_m, expected_m_per_group, disable_ue8m0_cast=disable_ue8m0_cast)
            for j in range(num_groups):
                diff = calc_diff(d[j, :masked_m[j].item()], ref_d[j, :masked_m[j].item()])
                assert diff < 0.001 or masked_m_new[j] ==0, f'{max_m=}, {n=}, {k=}, {j=}, masked_m={masked_m[j]}, {kernel_opt}, {num_groups=}, {diff:.5f}'

        # Construct full cases
        a, b, _, d, ref_d = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, k, use_ue8m0=use_ue8m0)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.m_grouped_fp8_gemm_nt_masked(a, b, d, masked_m, expected_m_per_group, disable_ue8m0_cast=disable_ue8m0_cast)

        # Test performance with fixed shapes
        valid_m = masked_m.sum().item()
        t = bench_kineto(test_func, 'fp8_gemm', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=}, expected_m_per_group={expected_m_per_group:4}, n={n:4}, k={k:4}, {kernel_opt}): '
            f'{t * 1e6:4.0f} us | '
            f'{2 * valid_m * n * k / t / 1e12:4.0f} TFLOPS | '
            f'{(count_bytes(a, d) * valid_m / (max_m * num_groups) + count_bytes(b)) / 1e9 / t:4.0f} GB/s')
    print()


    '''
    # TODO: when the actual `m` is greater than `expected_m_per_group`, efficiency may significantly decrease.
    for kernel_type, num_groups, max_m, expected_m_per_group, n, k in enumerate_m_grouped_masked(torch.float8_e4m3fn):
        kernel_opt = f'1D1D' if kernel_type.is_1d1d() else '1D2D'
        use_ue8m0 = get_ue8m0_usage(kernel_type)
        disable_ue8m0_cast = not use_ue8m0
    '''





def test_k_grouped_gemm_contiguous() -> None:
    print('Testing k-grouped contiguous GEMM:')

    k_grouped_fp8_gemm_contiguous = deep_gemm.k_grouped_fp8_gemm_nt_contiguous if get_arch_major() == 9 \
                                    else deep_gemm.k_grouped_fp8_gemm_tn_contiguous
    for num_groups, m, n, major_a, major_b, ks, expected_k_per_group in enumerate_k_grouped_contiguous():
        use_ue8m0 = get_ue8m0_usage(KernelType.Kernel1D1D)

        for test_empty_groups in (False, True):
            new_ks = copy.deepcopy(ks)
            if test_empty_groups and len(ks) > 1:
                new_ks[random.randint(0, num_groups - 1)] = 0
            k, a, b, c, d, ref_d = generate_k_grouped_contiguous(num_groups, m, n, major_a, major_b, new_ks, use_ue8m0=use_ue8m0)
            new_ks_tensor = torch.tensor(new_ks, dtype=torch.int, device='cuda')
            k_grouped_fp8_gemm_contiguous(a, b, d, new_ks, new_ks_tensor, c)

            do_check = True
            if do_check:
                diff = calc_diff(d, ref_d)
                assert diff < 0.001, f'{m=}, {n=}, {k=}, {ks=}, {diff:.5f}'

        # Test performance
        k, a, b, c, d, ref_d = generate_k_grouped_contiguous(num_groups, m, n, major_a, major_b, ks, use_ue8m0=use_ue8m0)
        ks_tensor = torch.tensor(ks, dtype=torch.int, device='cuda')

        # noinspection PyShadowingNames
        def test_func():
            k_grouped_fp8_gemm_contiguous(a, b, d, ks, ks_tensor, c)

        t = bench_kineto(test_func, 'fp8_gemm', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=:2}, m={m:5}, n={n:5}, k={k:5}): '
              f'{t * 1e6:4.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{count_bytes(a, b, c, d) / 1e9 / t:4.0f} GB/s')
    print()


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    #test_gemm()
    #test_m_grouped_gemm_contiguous()
    test_m_grouped_gemm_masked()
    #test_k_grouped_gemm_contiguous()
