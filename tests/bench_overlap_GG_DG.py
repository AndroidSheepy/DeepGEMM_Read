import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple
import importlib.util
import sys, pkgutil
import torch
sys.path.insert(0, "/home/ubuntu/DeepGEMM")

import deep_gemm
from deep_gemm import calc_diff, ceil_div, get_col_major_tma_aligned_tensor
from deep_gemm.jit_kernels.gemm import prepare_gemm_fp8_fp8_bf16_nt_runtime
from deep_gemm.jit_kernels.m_grouped_gemm import prepare_m_grouped_gemm_fp8_fp8_bf16_nt_masked_runtime

from math import ceil
from itertools import product
sys.path.insert(0, "/home/ubuntu/libsmctrl")
import pysmctrl

import numpy as np
import matplotlib
matplotlib.use("Agg")           # 无显示环境也能出图
import matplotlib.pyplot as plt
# import sglang
# from sgl_kernel import (
#     apply_shuffle_mul_sum,
#     cutlass_fp4_group_mm,
#     fp8_blockwise_scaled_grouped_mm,
#     prepare_moe_input,
#     scaled_fp4_experts_quant,
#     shuffle_rows,
#     silu_and_mul,
# )
from test_flash_attention_kvcache import create_flash_attention_runtime, is_fa3_supported
# print(f'123')
# def swiglu(c1,intermediate):
#     return silu_and_mul(c1, intermediate)
def swiglu(c1, intermediate):
    return torch.nn.functional.silu(c1[..., : intermediate.shape[-1]]) * intermediate
def ceil_div(a, b):
    return (a + b - 1) // b

def build_block_ns(is_wgrad: bool, is_fp32_out: bool):
    # 候选 block_n
    block_ns = tuple(range(16, 129, 8)) + ((136, 152) if is_wgrad else (144, 160))
    # FP32 输出避免 bank conflict：仅保留 n % 16 == 8
    if is_fp32_out:
        block_ns = [x for x in block_ns if x % 16 == 8]
    else:
        block_ns = list(block_ns)
    return block_ns

def tiles(m, n, bm, bn, num_groups):
    return ceil_div(m, bm) * ceil_div(n, bn) * num_groups

def last_wave_util(T, s_i):
    # 余数为 0 视为满载一波
    r = T % s_i
    return s_i if r == 0 else r

def feasible_bn_for_bm(block_m, block_ns):
    # 与原逻辑一致：至少一维 < 128
    return [bn for bn in block_ns if (block_m <= 128 or bn <= 128)]

def optimize_three_workloads(
    # origin_64 的参数
    m64: int,  g64: int,
    # origin_128 的参数
    m128: int, g128: int,
    # origin_256 的参数
    m256: int,  g256: int,
    # 通用参数
    n:int,
    num_sms: int = 114,
    is_wgrad: bool = False,
    is_fp32_out: bool = False,
):
    """
    返回: (s64, s128, s256)
    - 三个 workload 的 (m, n, num_groups) 分别独立传入
    - 固定 block_m = 64 / 128 / 256；block_n 从候选中选择
    - 目标：最小化 makespan = max(w64, w128, w256)
      打平：先最大化 min(last_wave_util)，再最大化 util 之和，再最小化波数和
    """
    bm64, bm128, bm256 = 64, 128, 256

    block_ns_all = build_block_ns(is_wgrad, is_fp32_out)
    cand64  = feasible_bn_for_bm(bm64,  block_ns_all)
    cand128 = feasible_bn_for_bm(bm128, block_ns_all)
    cand256 = feasible_bn_for_bm(bm256, block_ns_all)

    best_obj = None
    best_sm  = (None, None, None)  # (s64, s128, s256)

    # 穷举三档 block_n 的组合
    for bn64, bn128, bn256 in product(cand64, cand128, cand256):
        T64  = tiles(m64,  n,  bm64,  bn64,  g64)
        T128 = tiles(m128, n, bm128, bn128, g128)
        T256 = tiles(m256, n, bm256, bn256, g256)

        # 穷举 SM 划分（保证每个 workload 至少 1 个 SM）
        # 小优化：为每个 T 计算一个粗下界的合理范围，避免无谓搜索。
        # 但保持简单，依旧遍历所有整数划分。
        for s64 in range(1, num_sms - 1):
            for s128 in range(1, num_sms - s64):
                s256 = num_sms - s64 - s128
                # 计算波数
                w64  = ceil_div(T64,  s64)
                w128 = ceil_div(T128, s128)
                w256 = ceil_div(T256, s256)

                makespan = max(w64, w128, w256)

                # 最后一波利用率（越大越好）
                u64  = last_wave_util(T64,  s64)
                u128 = last_wave_util(T128, s128)
                u256 = last_wave_util(T256, s256)

                min_util = min(u64, u128, u256)
                sum_util = u64 + u128 + u256
                sum_waves = w64 + w128 + w256

                # 目标：先最小化 makespan；再最大化 min_util；再最大化 sum_util；再最小化 sum_waves
                obj = (makespan, -min_util, -sum_util, sum_waves)

                if (best_obj is None) or (obj < best_obj):
                    best_obj = obj
                    best_sm  = (s64, s128, s256)

    return best_sm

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

    x_fp8 = (x_fp8[0], get_col_major_tma_aligned_tensor(x_fp8[1]))
    return x_fp8, y_fp8, out, ref_out


@dataclass
class MaskedCase:
    name: str
    masked_rows: Sequence[int]
    sm_cap: int


@dataclass
class GemmCase:
    name: str
    sm_cap: int
    m: int
    k: int
    n: int


def prepare_case(case: MaskedCase, m: int, k: int, n: int,):
    num_groups = len(case.masked_rows)
    lhs, rhs, out, ref_out = construct_masked_grouped(num_groups, m, k, n)

    masked_m = torch.tensor(case.masked_rows, device='cuda', dtype=torch.int32)
    expected_m = min(ceil_div(int(masked_m.sum().item()), num_groups), m)

    runtime, kwargs = prepare_m_grouped_gemm_fp8_fp8_bf16_nt_masked_runtime(
        lhs, rhs, out, masked_m, expected_m, num_sms_override=case.sm_cap)

    return {
        'case': case,
        'lhs': lhs,
        'rhs': rhs,
        'out': out,
        'ref_out': ref_out,
        'masked_m': masked_m,
        'expected_m': expected_m,
        'runtime': runtime,
        'kwargs': kwargs,
        'type': 'masked',
    }


def prepare_gemm_case(case: GemmCase):
    lhs = torch.randn((case.m, case.k), device='cuda', dtype=torch.bfloat16)
    rhs = torch.randn((case.n, case.k), device='cuda', dtype=torch.bfloat16)
    out = torch.empty((case.m, case.n), device='cuda', dtype=torch.bfloat16)
    ref_out = lhs @ rhs.t()

    lhs_fp8 = per_token_cast_to_fp8(lhs)
    rhs_fp8 = per_block_cast_to_fp8(rhs)
    lhs_fp8 = (lhs_fp8[0], get_col_major_tma_aligned_tensor(lhs_fp8[1]))

    runtime, kwargs = prepare_gemm_fp8_fp8_bf16_nt_runtime(
        lhs_fp8,
        rhs_fp8,
        out,
        num_sms_override=case.sm_cap,
    )
    if runtime is None:
        raise RuntimeError('prepare_gemm_fp8_fp8_bf16_nt_runtime returned no runtime for non-empty workload')

    return {
        'case': case,
        'lhs': lhs_fp8,
        'rhs': rhs_fp8,
        'out': out,
        'ref_out': ref_out,
        'runtime': runtime,
        'kwargs': kwargs,
        'masked_m': None,
        'type': 'gemm',
    }


def prepare_swiglu_case(B: int, F: int, sm_cap: int):
    # 两个输入同形状 [B, F]
    c1 = torch.randn(B, 2*F, device='cuda', dtype=torch.half)
    inter = torch.randn(B, F, device='cuda', dtype=torch.half)

    # 构造一个 runtime，签名与 deep_gemm 的 runtime 一致：接受 STREAM (cuda原生句柄)
    def runtime_swiglu(*, STREAM=None, **_):
        # STREAM 是 cuda 原生句柄，需要包成 ExternalStream 才能用到 with 上下文
        stream = torch.cuda.ExternalStream(STREAM) if STREAM is not None else torch.cuda.current_stream()
        with torch.cuda.stream(stream):
            # 你已有的 swiglu(c1, inter) = silu_and_mul(c1, inter)
            _ = swiglu(c1, inter)

    payload = {
        'case': MaskedCase('swiglu', masked_rows=[F]*B, sm_cap=sm_cap),  # masked_rows 对我们无实义，仅占位
        'runtime': runtime_swiglu,
        'kwargs': {},          # 运行时只需要 STREAM
        # 下面这些字段 deep_gemm 会用，但 swiglu 不需要；打印时我们会分支处理，避免访问
        'masked_m': None,
        'out': None,
        'ref_out': None,
    }
    return payload


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(0)
    warmup_times = 10


    device_index = torch.cuda.current_device()
    total_sms_available = torch.cuda.get_device_properties(device_index).multi_processor_count

    split_256 = [768, 1280, 512, 256, 1024, 768, 768, 1280, 768, 256, 256, 512, 256, 768, 768, 512, 512, 1536, 768, 256, 1024, 256, 1024, 256, 512, 512, 512, 512, 1792, 512, 1280, 512, 256, 512, 256, 1792, 512, 256, 512, 256, 256, 768, 768, 512, 768, 512, 768, 1792, 768, 768, 256, 256, 1024, 512, 1024, 1536, 256, 768, 1024, 1024, 1024, 256, 256, 768, 256, 512, 1024, 256, 512, 768, 512, 1792, 1024, 1024, 1536, 512, 256, 256, 1024]
    
    split_256_2x = [ elem *2 for elem in split_256]


    split_128 = [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128]
    split_64 = [8, 77, 43, 69, 55, 1, 40, 76, 73, 125, 17, 54, 29, 29, 93, 95, 108, 126, 110, 82, 7, 5, 36, 20, 42, 98, 5, 52, 127, 99, 116, 114, 111, 73, 56, 81, 85, 8, 41, 97, 107, 80, 21, 69, 92, 77, 116, 41, 89, 86, 112, 86, 28, 60, 71, 18, 56, 19, 70, 52, 46, 18, 76, 22, 110, 45, 66, 91, 124, 11, 26, 17, 82, 95, 9, 71, 2, 19, 109, 60, 86, 54, 22, 126, 92, 28, 114, 12, 109, 72, 30, 44, 114, 123, 108, 66, 101, 112, 65, 126, 37, 37, 22, 78, 26, 54, 79, 65, 126, 22, 68, 41, 36, 115, 122, 53, 46, 95, 60, 105, 99, 110, 68, 18, 77, 84, 104, 29]

    split_256_100 = [256]*100

    #origin = [1, 43, 285, 572, 291, 122, 437, 266, 222, 496, 333, 94, 53, 120, 154, 206, 294, 42, 345, 187, 178, 39, 19, 600, 44, 63, 265, 40, 166, 326, 156, 42, 85, 64, 360, 17, 16, 132, 133, 206, 59, 181, 275, 31, 71, 646, 225, 41, 483, 58, 231, 34, 85, 168, 28, 1, 58, 74, 721, 46, 225, 62, 217, 78, 29, 54, 91, 315, 260, 36, 261, 300, 84, 19, 213, 285, 680, 274, 283, 18, 116, 12, 144, 350, 22, 156, 429, 47, 650, 102, 274, 365, 73, 30, 402, 433, 106, 34, 79, 287, 10, 37, 2, 59, 106, 193, 54, 366, 39, 121, 18, 53, 6, 253, 302, 198, 636, 58, 58, 480, 37, 41, 370, 585, 238, 163, 164, 428]
    origin_sorted = [721, 680, 650, 646, 636, 600, 585, 572, 496, 483, 480, 437, 433, 429, 428, 402, 370, 366, 365, 360, 350, 345, 333, 326, 315, 302, 300, 294, 291, 287, 285, 285, 283, 275, 274, 274, 266, 265, 261, 260, 253, 238, 231, 225, 225, 222, 217, 213, 206, 206, 198, 193, 187, 181, 178, 168, 166, 164, 163, 156, 156, 154, 144, 133, 132, 122, 121, 120, 116, 106, 106, 102, 94, 91, 85, 85, 84, 79, 78, 74, 73, 71, 64, 63, 62, 59, 59, 58, 58, 58, 58, 54, 54, 53, 53, 47, 46, 44, 43, 42, 42, 41, 41, 40, 39, 39, 37, 37, 36, 34, 34, 31, 30, 29, 28, 22, 19, 19, 18, 18, 17, 16, 12, 10, 6, 2, 1, 1]
    # 92 8 14
    # cases = [
    #     #92 8 14
    #     #MaskedCase('origin_sorted', origin_sorted, 110),
    # ]
    # origin_256 = [721, 680, 650, 646, 636, 600, 585, 572, 496, 483, 480, 437, 433, 429, 428, 402, 370, 366, 365, 360, 350, 345, 333, 326, 315, 302, 300, 294, 291, 287, 285, 285, 283, 275, 274, 274, 266, 265, 261, 260, 253, 238, 231, 225, 225, 222, 217, 213, 206, 206, 198, 193, 187, 181, 178, 168, 166, 164, 163, 156, 156, 154, 144, 133, 132,]
    # origin_128 = [122, 121, 120, 116, 106, 106, 102, 94, 91, 85, 85, 84, 79, 78, 74, 73, 71]
    # origin_64 = [64, 63, 62, 59, 59, 58, 58, 58, 58, 54, 54, 53, 53, 47, 46, 44, 43, 42, 42, 41, 41, 40, 39, 39, 37, 37, 36, 34, 34, 31, 30, 29, 28, 22, 19, 19, 18, 18, 17, 16, 12, 10, 6, 2, 1, 1]
    origin_500 = [2, 3, 70, 140, 43, 15, 36, 27, 27, 4, 12, 8, 2, 10, 68, 60, 10, 6, 55, 12, 69, 37, 6, 5, 50, 14, 15, 44, 59, 11, 16, 18, 10, 77, 16, 41, 86, 45, 58, 44, 7, 25, 27, 110, 43, 16, 144, 30, 6, 16, 12, 62, 4, 7, 6, 34, 11, 49, 1, 9, 55, 86, 19, 26, 45, 27, 41, 35, 5, 10, 25, 1, 25, 2, 12, 0, 4, 13, 2, 10, 138, 18, 80, 9, 59, 8, 119, 14, 17, 3, 30, 28, 5, 30, 46, 68, 18, 13, 7, 50, 13, 8, 5, 79, 51, 43, 65, 6, 8, 72, 29, 68, 2, 3, 0, 2, 163, 17, 10, 24, 14, 46, 41, 18, 2, 10, 6, 42]
    origin_1000 = [38, 104, 194, 53, 20, 8, 41, 39, 9, 10, 0, 46, 101, 41, 76, 1, 97, 56, 29, 1, 59, 227, 61, 74, 13, 11, 81, 27, 110, 96, 31, 66, 102, 46, 100, 10, 57, 14, 31, 1, 13, 60, 13, 32, 86, 71, 8, 51, 20, 73, 225, 245, 10, 149, 20, 0, 23, 92, 16, 77, 106, 97, 180, 114, 50, 133, 46, 36, 35, 52, 33, 63, 120, 72, 37, 143, 18, 81, 74, 14, 42, 50, 27, 55, 64, 61, 30, 91, 7, 14, 3, 46, 48, 124, 8, 24, 19, 150, 129, 59, 133, 38, 20, 191, 183, 48, 126, 56, 8, 11, 99, 136, 78, 2, 151, 21, 80, 14, 66, 32, 112, 5, 21, 15, 72, 92, 121, 41]
    origin_2000 = [137, 57, 227, 162, 54, 5, 75, 118, 21, 16, 3, 105, 264, 74, 124, 7, 114, 115, 106, 4, 12, 256, 104, 217, 69, 25, 116, 103, 331, 255, 108, 207, 96, 92, 147, 41, 177, 46, 93, 14, 19, 141, 24, 83, 126, 106, 28, 100, 87, 94, 215, 460, 39, 188, 44, 1, 32, 169, 33, 102, 59, 323, 394, 198, 161, 208, 129, 193, 127, 213, 91, 182, 177, 191, 62, 135, 72, 274, 96, 71, 163, 180, 104, 167, 107, 31, 131, 190, 52, 38, 7, 158, 106, 249, 7, 80, 28, 226, 133, 39, 141, 138, 33, 241, 174, 180, 231, 151, 6, 74, 199, 255, 287, 19, 184, 21, 176, 47, 164, 76, 291, 31, 112, 64, 170, 186, 286, 123]
    origin_3000 = [49, 8, 9, 21, 149, 44, 113, 384, 388, 157, 6, 313, 132, 200, 179, 463, 140, 237, 660, 172, 362, 129, 20, 122, 324, 18, 196, 74, 56, 270, 261, 80, 31, 152, 59, 60, 117, 77, 36, 167, 334, 32, 383, 413, 207, 544, 61, 91, 418, 4, 387, 262, 92, 41, 55, 372, 3, 276, 106, 500, 252, 31, 158, 14, 60, 428, 26, 293, 151, 13, 59, 4, 69, 424, 12, 241, 156, 414, 324, 160, 474, 250, 79, 700, 734, 190, 0, 7, 4, 273, 62, 278, 25, 249, 285, 17, 3, 302, 194, 58, 234, 159, 269, 250, 0, 170, 33, 78, 337, 176, 264, 124, 15, 23, 295, 727, 6, 212, 0, 279, 89, 334, 238, 339, 473, 51, 154, 182]
    origin_4000 = [233, 42, 19, 187, 209, 70, 27, 287, 1123, 181, 355, 15, 249, 291, 257, 4, 69, 102, 14, 363, 177, 160, 211, 337, 74, 896, 512, 332, 341, 17, 624, 178, 168, 29, 687, 131, 43, 309, 457, 170, 109, 166, 603, 96, 481, 20, 805, 86, 189, 28, 127, 387, 980, 13, 192, 246, 895, 98, 169, 249, 28, 188, 92, 732, 1107, 92, 91, 263, 246, 197, 230, 391, 53, 17, 178, 450, 59, 29, 134, 674, 988, 33, 48, 530, 44, 406, 625, 183, 234, 126, 76, 38, 27, 57, 120, 0, 155, 302, 85, 246, 297, 162, 251, 276, 92, 531, 21, 253, 86, 146, 835, 106, 471, 215, 192, 180, 521, 6, 551, 97, 58, 88, 40, 188, 8, 103, 418, 345]
    origin_5000 = [577, 312, 37, 64, 670, 649, 158, 81, 7, 292, 451, 829, 123, 45, 69, 134, 35, 17, 290, 303, 318, 315, 895, 833, 77, 703, 272, 767, 260, 314, 180, 33, 313, 206, 311, 175, 313, 755, 184, 613, 332, 17, 21, 316, 246, 22, 146, 686, 1325, 55, 475, 333, 594, 156, 108, 29, 704, 188, 347, 367, 375, 48, 279, 479, 295, 192, 54, 285, 11, 237, 268, 69, 54, 324, 377, 50, 649, 642, 307, 594, 187, 164, 176, 838, 189, 594, 602, 382, 102, 153, 85, 661, 106, 445, 50, 294, 208, 748, 162, 76, 199, 143, 428, 130, 985, 689, 653, 95, 232, 140, 182, 532, 12, 344, 290, 381, 495, 58, 341, 360, 173, 456, 89, 49, 945, 125, 106, 110]
    origin_800 = [20, 58, 160, 72, 74, 24, 99, 121, 7, 41, 115, 75, 69, 63, 5, 0, 306, 9, 3, 4, 56, 21, 19, 11, 79, 114, 93, 13, 15, 114, 5, 82, 58, 18, 39, 113, 16, 52, 178, 125, 76, 76, 7, 13, 59, 12, 43, 19, 4, 8, 34, 22, 4, 54, 22, 73, 31, 7, 5, 189, 29, 104, 92, 5, 123, 59, 12, 17, 0, 3, 109, 24, 12, 117, 13, 17, 116, 83, 68, 75, 19, 14, 56, 1, 100, 33, 16, 15, 5, 139, 92, 70, 89, 31, 61, 12, 4, 36, 24, 26, 4, 56, 10, 34, 36, 183, 85, 17, 8, 16, 11, 5, 139, 27, 17, 47, 10, 14, 12, 19, 94, 69, 24, 86, 105, 14, 6, 27]
    # origin_800 = [20, 58, 160, 72, 74, 24, 99, 121, 7, 41, 115, 75, 69, 63, 5, 0, 306, 9, 3, 4, 56, 21, 19, 11, 79, 114, 93, 13, 15, 114, 5, 82, 58, 18, 39, 113, 16, 52, 178, 125, 76, 76, 7, 13, 59, 12, 43, 19, 4, 8, 34, 22, 4, 54, 22, 73, 31, 7, 5, 189, 29, 104, 92, 5, 123, 59, 12, 17, 0, 3, 109, 24, 12, 117, 13, 17, 116, 83, 68, 75, 19, 14, 56, 1, 100, 33, 16, 15, 5, 139, 92, 70, 89, 31, 61, 12, 4, 36, 24, 26, 4, 56, 10, 34, 36, 183, 85, 17, 8, 16, 11, 5, 139, 27, 17, 47, 10, 14, 12, 19, 94, 69, 24, 86, 105, 14, 6, 27]
    
    origin_1600 = [171, 87, 36, 2, 212, 192, 45, 40, 1, 94, 190, 350, 22, 13, 7, 46, 26, 0, 101, 39, 103, 92, 340, 254, 3, 239, 19, 244, 73, 74, 77, 19, 133, 48, 55, 54, 120, 279, 92, 227, 63, 0, 0, 50, 98, 8, 42, 243, 552, 6, 145, 89, 156, 30, 22, 11, 273, 114, 112, 158, 149, 7, 64, 150, 57, 15, 2, 137, 2, 38, 70, 18, 4, 151, 121, 24, 201, 227, 107, 172, 47, 112, 38, 204, 63, 189, 347, 103, 25, 19, 27, 260, 34, 156, 2, 25, 59, 286, 33, 18, 23, 67, 119, 24, 511, 314, 205, 20, 21, 35, 18, 198, 4, 112, 51, 135, 143, 13, 108, 86, 11, 46, 19, 14, 264, 15, 45, 25]

    m = 2048    #*
    dense_m = 1600  #*
    k, n = 2048, 1536 #*
    dense_k, dense_n = 4096, 2048 #*

    target_list = origin_1600 #*

    # sum64 = sum(origin_64)
    # sum128 = sum(origin_128)
    # sum256 = sum(origin_256)
    # total_sum = sum64 + sum128 + sum256

    # # 按比例分配 114 个 SM
    # sm64 = round(114 * sum64 / total_sum)
    # sm128 = round(114 * sum128 / total_sum)
    # sm256 = 114 - sm64 - sm128  # 保证总和为114
    # len64 = len(origin_64)
    # len128 = len(origin_128)
    # len256 = len(origin_256)
    # total_len = len64 + len128 + len256

    # # 按比例分配 114 个 SM
    # sm64 = round(114 * len64 / total_len)
    # sm128 = round(114 * len128 / total_len)
    # sm256 = 114 - sm64 - sm128  # 保证总和为114
    # sm64,sm128,sm256 = optimize_three_workloads(sum64,len(origin_64),sum128,len(origin_128),sum256,len(origin_256),n, num_sms=114, is_wgrad=False, is_fp32_out=False)
    #print(sm64, sm128, sm256)
    sm_gg = 70 #*
    sm_dg = 12 #*
    sm_flash = 54   # 给 FlashAttention 分配 SM，可按需调整

    for sm_gg in range(60, 65, 10):

        cases = [
            MaskedCase(name, rows, sm)
            for name, rows, sm in (
                ('origin_GG',  target_list,  sm_gg),
            )
            if sm > 0 and rows
        ]

        # NEW: 先准备 deep_gemm 的 payload
        prepared = [prepare_case(case, m, k, n) for case in cases]

        gemm_case = GemmCase('fp8_gemm', sm_dg, dense_m, dense_k, dense_n) if sm_dg > 0 else None
        
        prepared.append(prepare_gemm_case(gemm_case))

        # NEW: 追加 Flash Attention payload
        if not is_fa3_supported():
            raise RuntimeError("flash_attn_with_kvcache requires SM80+/CUDA >= 12.3.")

        flash_runtime = create_flash_attention_runtime(sm_margin=60)
        flash_payload = {
            'case': MaskedCase('flash_attn', masked_rows=[], sm_cap=sm_flash),
            'runtime': flash_runtime['runtime'],
            'kwargs': {},
            'masked_m': None,
            'out': None,
            'ref_out': None,
            'call_kwargs': flash_runtime['call_kwargs'],
            'type': 'flash',
        }
        #prepared.insert(0,flash_payload)

        # --- 校验总 SM ---
        device_index = torch.cuda.current_device()
        total_sms_available = torch.cuda.get_device_properties(device_index).multi_processor_count
        total_sms_requested = sum(p['case'].sm_cap for p in prepared)
        '''
        if total_sms_requested > total_sms_available:
            raise RuntimeError(
                f'Requested {total_sms_requested} SMs across streams but device {device_index} '
                f'only reports {total_sms_available} SMs.'
            )
        '''

        streams = []
        enable_mask = True  #! [jqruan] Need to modify!!

        if enable_mask:
            print("[jqruan] enable sm mask")
            mask_shift = 0
            for payload in prepared:
                case = payload['case']
                stream = torch.cuda.Stream()
                # MOD: 精确切分，不要 //2，确保不重叠
                mask = pysmctrl.generate_tpc_mask(case.sm_cap//2, mask_shift)
                pysmctrl.set_stream_mask(stream, mask)
                streams.append(stream)
                mask_shift += case.sm_cap//2
        else:
            print("[jqruan] using DG consistent block")
            streams = [torch.cuda.Stream() for _ in prepared]

        # --- Warm up ---
        timeline = []
        for i in range(warmup_times):
            for stream, payload in zip(streams, prepared):
                kwargs = dict(payload['kwargs'])
                kwargs['STREAM'] = stream.cuda_stream
                payload['runtime'](**kwargs)
            for stream in streams:
                stream.synchronize()
            torch.cuda.synchronize()

        # --- 并发 launch + 计时 ---
        torch.cuda.nvtx.range_push('concurrent run of multi-DG Kernels + FlashAttention')
        launch_start = time.time()
        for stream, payload in zip(streams, prepared):
            kwargs = dict(payload['kwargs'])
            kwargs['STREAM'] = stream.cuda_stream

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record(stream)
            payload['runtime'](**kwargs)
            end_event.record(stream)

            timeline.append((payload, start_event, end_event, stream))
            #stream.synchronize() #* [jqruan] Sync flag

        for stream in streams:
            stream.synchronize()
        torch.cuda.synchronize()
        launch_end = time.time()
        torch.cuda.nvtx.range_pop()

        print('Concurrent masked GEMM + FlashAttention launches:')
        for payload, start_event, end_event, _ in timeline:
            kernel_ms = start_event.elapsed_time(end_event)
            case = payload['case']
            case_type = payload.get('type')

            if case_type == 'gemm':
                diff = calc_diff(payload['out'], payload['ref_out'])
                print(f' - {case.name}: {kernel_ms:7.3f} ms | SM cap {case.sm_cap:3d} | diff={diff:.4f}')
                continue

            if case_type == 'flash':
                print(f' - {case.name}: {kernel_ms:7.3f} ms | SM cap {case.sm_cap:3d}')
                continue

            if payload.get('masked_m') is None:
                print(f' - {case.name}: {kernel_ms:7.3f} ms | SM cap {case.sm_cap:3d}')
                continue

            # deep_gemm 路径（保持你原先的打印）
            masked_m = payload['masked_m']
            out = payload['out']
            ref_out = payload['ref_out']
            max_diff = max(
                calc_diff(out[idx, :masked_m[idx].item()], ref_out[idx, :masked_m[idx].item()])
                for idx in range(masked_m.numel())
            )
            print(f' - {case.name}: {kernel_ms:7.3f} ms | '
                f'SM cap {case.sm_cap:3d} -> launched {payload["kwargs"]["NUM_SMS"]:3d} grids | '
                f'block_n{payload["kwargs"]["BLOCK_N"]:3d}'
                f' masked_m sum={int(masked_m.sum().item()):6d} | max diff={max_diff:.4f}')

        print(f'\nHost elapsed time for all launches: {(launch_end - launch_start) * 1e3:.3f} ms')
if __name__ == '__main__':
    main()
