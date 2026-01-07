import torch
import random
import csv
import math
import os

import deep_gemm
from deep_gemm.utils import align
from deep_gemm.testing import (
    bench_kineto,
    calc_diff, count_bytes
)
from generators import (
    get_arch_major,
    enumerate_normal, enumerate_m_grouped_contiguous, enumerate_m_grouped_masked, enumerate_low_rank_settings, generate_normal,
    generate_m_grouped_contiguous, generate_m_grouped_masked, MajorTypeAB
)


def test_gemm() -> None:
    print('Testing GEMM:')
    for kernel_type, m, n, k, major_a, major_b, accumulate, out_dtype in enumerate_normal(torch.bfloat16):
        # TODO: support accumulation for SM90 BF16 GEMM 
        if get_arch_major() == 9 and accumulate:
            continue

        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'
        out_opt    = 'FP32' if out_dtype == torch.float else 'BF16'
        acc_opt    = f'acc={int(accumulate)}'

        for test_alias in (False, True):
            a, b, c, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type, use_bf16=True)
            func_name = f'bf16_gemm_{major_opt.lower() if test_alias else "nt"}'
            if test_alias:
                a = a if major_a.is_k_major() else a.T
                b = b if major_b.is_k_major() else b.T
                assert a.is_contiguous() and b.is_contiguous()
            getattr(deep_gemm, func_name)(a, b, d, c=c)
            diff = calc_diff(d, ref_d)
            assert diff < 0.0001, (f'{m=}, {n=}, {k=}, {major_opt=}, {accumulate=}, {out_dtype=}, '
                                   f'{diff:.5f}, alias={test_alias}')
        a, b, c, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type, use_bf16=True)

        t = bench_kineto(lambda: deep_gemm.bf16_gemm_nt(a, b, d, c=c), 'bf16_gemm', suppress_kineto_output=True)
        cublas_t, split_k_t = bench_kineto(lambda: deep_gemm.cublaslt_gemm_nt(a, b, d, c=c), ('nvjet', 'reduce'), suppress_kineto_output=True)
        print(f' > Perf (m={m:6}, n={n:6}, k={k:6}, layout={major_opt}, {out_opt}, {acc_opt}): '
              f'{t * 1e6:5.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{(count_bytes(a, b, d) + count_bytes(c) * int(accumulate)) / 1e9 / t:4.0f} GB/s | '
              f'{(cublas_t + split_k_t) / t:.2f}x cuBLAS')
    print()


def test_m_grouped_gemm_contiguous() -> None:
    print('Testing m-grouped contiguous GEMM:')

    for _, num_groups, expected_m_per_group, n, k, major_a, major_b in enumerate_m_grouped_contiguous(torch.bfloat16):
        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'

        for test_alias in (False, True):
            m, a, b, m_indices, d, ref_d = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b, use_bf16=True)
            func_name = f"m_grouped_bf16_gemm_{(major_opt.lower() if test_alias else 'nt')}_contiguous"
            if test_alias:
                assert major_a.is_k_major()
                b = b if major_b.is_k_major() else b.mT
                assert a[0].is_contiguous() and b[0].is_contiguous()
            getattr(deep_gemm, func_name)(a, b, d, m_indices)
            d = torch.where((m_indices == -1).unsqueeze(1), torch.zeros_like(d), d)
            diff = calc_diff(d, ref_d)
            assert diff < 0.001, f'{m=}, {n=}, {k=}, {major_opt}, {kernel_opt}, {diff:.5f}, alias={test_alias}'
        m, a, b, m_indices, d, ref_d = generate_m_grouped_contiguous(num_groups, expected_m_per_group, n, k, major_a, major_b, use_bf16=True)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, d, m_indices)

        t = bench_kineto(test_func, 'bf16_gemm', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=}, m={m:5}, n={n:5}, k={k:5}, layout={major_opt}): '
              f'{t * 1e6:4.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{count_bytes(a, b, d) / 1e9 / t:4.0f} GB/s')
    print()


def test_m_grouped_gemm_masked() -> None:
    print('Testing m-grouped masked GEMM:')

    # TODO: when the actual `m` is greater than `expected_m_per_group`, efficiency may significantly decrease.
    for _, num_groups, max_m, expected_m_per_group, n, k in enumerate_m_grouped_masked(torch.bfloat16):
        # Test correctness
        for i in range(10):
            a, b, masked_m, d, ref_d = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, k, use_bf16=True)
            deep_gemm.m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m_per_group)
            for j in range(num_groups):
                diff = calc_diff(d[j, :masked_m[j].item()], ref_d[j, :masked_m[j].item()])
                assert diff < 0.001, f'{m=}, {n=}, {k=}, {j=}, masked_m={masked_m[j]}, {num_groups=}, {diff:.5f}'

        # Construct full cases
        a, b, masked_m, d, ref_d = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, k, use_bf16=True)

        # noinspection PyShadowingNames
        def test_func():
            deep_gemm.m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m_per_group)

        # Test performance with fixed shapes
        valid_m = masked_m.sum().item()
        t = bench_kineto(test_func, 'bf16_gemm', suppress_kineto_output=True)
        print(f' > Perf ({num_groups=}, expected_m_per_group={expected_m_per_group:4}, n={n:4}, k={k:4}): '
              f'{t * 1e6:4.0f} us | '
              f'{2 * valid_m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{(count_bytes(a, d) * valid_m / (max_m * num_groups) + count_bytes(b)) / 1e9 / t:4.0f} GB/s')
    print()


def test_cublaslt_gemm() -> None:
    print('Testing cuBLASLt GEMM:')
    for kernel_type, m, n, k, major_a, major_b, accumulate, out_dtype in enumerate_normal(dtype=torch.bfloat16):
        major_opt  = 'N' if major_a.is_k_major() else 'T'
        major_opt += 'T' if major_b.is_k_major() else 'N'
        out_opt    = 'FP32' if out_dtype == torch.float else 'BF16'
        acc_opt    = f'acc={int(accumulate)}'

        a, b, c, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type, use_bf16=True)
        deep_gemm.cublaslt_gemm_nt(a, b, d, c=c)
        diff = calc_diff(d, ref_d)
        assert diff < 5e-7, f'{diff=}, ({m=}, {n=}, {k=}, {major_opt=}, {accumulate=}, {out_dtype=})'

        t = bench_kineto(lambda: deep_gemm.cublaslt_gemm_nt(a, b, d, c=c), 'nvjet', suppress_kineto_output=True,)
        print(f' > Perf (m={m:6}, n={n:6}, k={k:6}, layout={major_opt}, {out_opt}, {acc_opt}): '
              f'{t * 1e6:5.0f} us | '
              f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
              f'{(count_bytes(a, b, d) + count_bytes(c) * int(accumulate)) / 1e9 / t:4.0f} GB/s')
    print()


def test_low_rank_performance() -> None:
    # Set mode to 'decode' or 'prefill'
    test_mode = 'prefill'
    # test_mode = 'prefill'

    print(f'Testing Low-Rank GEMM Performance Comparison (Mode: {test_mode}):')

    csv_path = 'test_configs.csv'
    if not os.path.exists(csv_path):
        print(f"Skipping CSV test: {csv_path} not found.")
        return

    n = 1024
    k = 2048

    print(f"{'ExpertNum':<10} {'ActRatio':<10} {'TokenNum':<10} {'CompRatio':<10} | {'Groups':<8} {'M/Grp':<8} {'N':<6} {'K':<6} {'Rank':<6} | {'Orig(us)':<10} {'LR(us)':<10} {'Speedup':<8}")
    print("-" * 130)

    output_csv_path = 'performance_results.csv'
    with open(output_csv_path, mode='w', newline='') as out_f, open(csv_path, mode='r') as f:
        writer = csv.writer(out_f)
        writer.writerow(['original_kernel', 'low_rank', 'speedup'])

        reader = csv.DictReader(f)
        for row in reader:
            try:
                expert_num = int(row['expert_num'])
                expert_act_ratio = float(row['expert_act_ratio'])
                token_num = int(row['token_num'])
                compress_ratio = float(row['compress_ratio'])
            except (ValueError, KeyError) as e:
                print(f"Skipping invalid row {row}: {e}")
                continue

            # Calculations
            num_groups = math.ceil(expert_num * expert_act_ratio)
            m_per_group = math.ceil(token_num / num_groups) if num_groups > 0 else 0
            # Assuming r is based on K (input dimension) as is common in projection compression
            # And align r to 32 to satisfy kernel requirements
            r = align(math.ceil((k*n) * compress_ratio/(n+k)), 64)

            if num_groups == 0:
                continue

            for kernel_type, _g, max_m, expected_m_per_group, _n, _k, _r in enumerate_low_rank_settings(
                    torch.bfloat16, [num_groups], [m_per_group], [n], [k], [r]):
                
                t_orig, t_s1, t_s2 = 0.0, 0.0, 0.0
                tflops_orig, tflops_s1, tflops_s2 = 0.0, 0.0, 0.0

                if test_mode == 'decode':
                    # 1. Benchmark Original (N, K)
                    a, b, masked_m, d, _ = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, k, use_bf16=True)
                    valid_m_orig = masked_m.sum().item()
                    def run_original():
                        deep_gemm.m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m_per_group)
                    
                    t_orig = bench_kineto(run_original, 'bf16_gemm', suppress_kineto_output=True)
                    tflops_orig = 2 * valid_m_orig * n * k / t_orig / 1e12 if t_orig > 1e-9 else 0.0

                    # 2. Benchmark Low Rank Stage 1 (R, K)
                    a1, b1, masked_m1, d1, _ = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, r, k, use_bf16=True)
                    valid_m_s1 = masked_m1.sum().item()
                    def run_lr_stage1():
                        deep_gemm.m_grouped_bf16_gemm_nt_masked(a1, b1, d1, masked_m1, expected_m_per_group)
                    
                    t_s1 = bench_kineto(run_lr_stage1, 'bf16_gemm', suppress_kineto_output=True)
                    tflops_s1 = 2 * valid_m_s1 * r * k / t_s1 / 1e12 if t_s1 > 1e-9 else 0.0

                    # 3. Benchmark Low Rank Stage 2 (N, R)
                    a2, b2, masked_m2, d2, _ = generate_m_grouped_masked(num_groups, max_m, expected_m_per_group, n, r, use_bf16=True)
                    valid_m_s2 = masked_m2.sum().item()
                    def run_lr_stage2():
                        deep_gemm.m_grouped_bf16_gemm_nt_masked(a2, b2, d2, masked_m2, expected_m_per_group)
                    
                    t_s2 = bench_kineto(run_lr_stage2, 'bf16_gemm', suppress_kineto_output=True)
                    tflops_s2 = 2 * valid_m_s2 * n * r / t_s2 / 1e12 if t_s2 > 1e-9 else 0.0
                
                elif test_mode == 'prefill':
                    # For Hopper (SM90), m-grouped contiguous kernels use K-Major (NT layout)
                    major = MajorTypeAB.KMajor
                    valid_m_total = num_groups * expected_m_per_group
                    
                    # 1. Benchmark Original (N, K)
                    _, a, b, m_indices, d, _ = generate_m_grouped_contiguous(
                        num_groups, expected_m_per_group, n, k, major, major, use_bf16=True)
                    # NOTE: generate_m_grouped_contiguous returns `m` (total), but we care about valid TFLOPS
                    
                    def run_original_pf():
                        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a, b, d, m_indices)
                    
                    t_orig = bench_kineto(run_original_pf, 'bf16_gemm', suppress_kineto_output=True)
                    tflops_orig = 2 * valid_m_total * n * k / t_orig / 1e12 if t_orig > 1e-9 else 0.0

                    # 2. Benchmark Low Rank Stage 1 (R, K)
                    # Output (M, R)
                    _, a1, b1, m_indices1, d1, _ = generate_m_grouped_contiguous(
                        num_groups, expected_m_per_group, r, k, major, major, use_bf16=True)
                    
                    def run_lr_stage1_pf():
                        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a1, b1, d1, m_indices1)

                    t_s1 = bench_kineto(run_lr_stage1_pf, 'bf16_gemm', suppress_kineto_output=True)
                    tflops_s1 = 2 * valid_m_total * r * k / t_s1 / 1e12 if t_s1 > 1e-9 else 0.0

                    # 3. Benchmark Low Rank Stage 2 (N, R)
                    # Input (M, R), Weight (N, R) -> Output (M, N)
                    _, a2, b2, m_indices2, d2, _ = generate_m_grouped_contiguous(
                        num_groups, expected_m_per_group, n, r, major, major, use_bf16=True)

                    def run_lr_stage2_pf():
                        deep_gemm.m_grouped_bf16_gemm_nt_contiguous(a2, b2, d2, m_indices2)

                    t_s2 = bench_kineto(run_lr_stage2_pf, 'bf16_gemm', suppress_kineto_output=True)
                    tflops_s2 = 2 * valid_m_total * n * r / t_s2 / 1e12 if t_s2 > 1e-9 else 0.0
                
                else:
                    print(f"Unknown mode: {test_mode}")
                    return

                t_lr_total = t_s1 + t_s2
                speedup = t_orig / t_lr_total if t_lr_total > 1e-9 else float('nan')

                writer.writerow([f"{t_orig*1e6:.2f}", f"{t_lr_total*1e6:.2f}", f"{speedup:.2f}"])

                print(f"{expert_num:<10} {expert_act_ratio:<10.2f} {token_num:<10} {compress_ratio:<10.2f} | "
                      f"{num_groups:<8} {expected_m_per_group:<8} {n:<6} {k:<6} {r:<6} | "
                      f"{t_orig*1e6:<10.1f} {t_lr_total*1e6:<10.1f} {speedup:<8.2f}x")
                print(f"  > Details: Orig TFLOPS: {tflops_orig:.0f} | S1: {t_s1*1e6:.1f}us ({tflops_s1:.0f} TF) + S2: {t_s2*1e6:.1f}us ({tflops_s2:.0f} TF)")
                print("-" * 130)
    print()


if __name__ == '__main__':
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    random.seed(0)

    print('Library path:')
    print(f' > {deep_gemm.__path__}\n')

    #test_gemm()
    # TODO: support SM100
    if get_arch_major() == 9:
        #test_m_grouped_gemm_contiguous()
        # test_m_grouped_gemm_masked()
        test_low_rank_performance()

    #test_cublaslt_gemm()
