import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import torch

from deep_gemm import calc_diff, ceil_div, get_col_major_tma_aligned_tensor
from deep_gemm.jit_kernels.m_grouped_gemm import prepare_m_grouped_gemm_fp8_fp8_bf16_nt_masked_runtime


TRIM_RATIO = 0.10  # fraction of samples trimmed from each tail when aggregating per-iteration maxima


'''
Need to Enable CUDA MPS Serveice to test the real concurrency
- enable
sudo nvidia-cuda-mps-control -d

- disable
printf "quit\n" | sudo nvidia-cuda-mps-control
'''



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


def prepare_case(case: MaskedCase, m: int, k: int, n: int):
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
    }


def worker_process(case: MaskedCase, m: int, k: int, n: int,
                   barrier: mp.Barrier, result_queue: mp.Queue,
                   num_iterations: int) -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_device(0)
    torch.manual_seed(0)

    payload = prepare_case(case, m, k, n)
    runtime = payload['runtime']

    stream = torch.cuda.Stream()
    kwargs = dict(payload['kwargs'])
    kwargs['STREAM'] = stream.cuda_stream

    for _ in range(5):
        runtime(**kwargs)
        stream.synchronize()
        torch.cuda.synchronize()

    barrier.wait()

    runtimes = []
    for iteration in range(num_iterations):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        barrier.wait()
        prefix = f'run_{iteration}'
        torch.cuda.nvtx.range_push(f'{prefix}:{case.name}')
        start_event.record(stream)
        runtime(**kwargs)
        end_event.record(stream)
        stream.synchronize()
        torch.cuda.nvtx.range_pop()
        kernel_ms = start_event.elapsed_time(end_event)
        runtimes.append(kernel_ms)

    masked_m = payload['masked_m']
    out = payload['out']
    ref_out = payload['ref_out']
    max_diff = max(
        calc_diff(out[idx, :masked_m[idx].item()], ref_out[idx, :masked_m[idx].item()])
        for idx in range(masked_m.numel())
    )

    result_queue.put({
        'name': case.name,
        'kernel_ms_list': runtimes,
        'num_sms': kwargs['NUM_SMS'],
        'sm_cap': case.sm_cap,
        'masked_sum': int(masked_m.sum().item()),
        'max_diff': max_diff,
    })


def main(num_iterations: int = 40):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    m = 4096
    k, n = 2048, 1536

    split_256 = [768, 1280, 512, 256, 1024, 768, 768, 1280, 768, 256, 256, 512, 256, 768, 768, 512, 512, 1536, 768, 256, 1024, 256, 1024, 256, 512, 512, 512, 512, 1792, 512, 1280, 512, 256, 512, 256, 1792, 512, 256, 512, 256, 256, 768, 768, 512, 768, 512, 768, 1792, 768, 768, 256, 256, 1024, 512, 1024, 1536, 256, 768, 1024, 1024, 1024, 256, 256, 768, 256, 512, 1024, 256, 512, 768, 512, 1792, 1024, 1024, 1536, 512, 256, 256, 1024]
    split_128 = [128] * 60
    split_64 = [8, 77, 43, 69, 55, 1, 40, 76, 73, 125, 17, 54, 29, 29, 93, 95, 108, 126, 110, 82, 7, 5, 36, 20, 42, 98, 5, 52, 127, 99, 116, 114, 111, 73, 56, 81, 85, 8, 41, 97, 107, 80, 21, 69, 92, 77, 116, 41, 89, 86, 112, 86, 28, 60, 71, 18, 56, 19, 70, 52, 46, 18, 76, 22, 110, 45, 66, 91, 124, 11, 26, 17, 82, 95, 9, 71, 2, 19, 109, 60, 86, 54, 22, 126, 92, 28, 114, 12, 109, 72, 30, 44, 114, 123, 108, 66, 101, 112, 65, 126, 37, 37, 22, 78, 26, 54, 79, 65, 126, 22, 68, 41, 36, 115, 122, 53, 46, 95, 60, 105, 99, 110, 68, 18, 77, 84, 104, 29]

    origin_256 = [721, 680, 650, 646, 636, 600, 585, 572, 496, 483, 480, 437, 433, 429, 428, 402, 370, 366, 365, 360, 350, 345, 333, 326, 315, 302, 300, 294, 291, 287, 285, 285, 283, 275, 274, 274, 266, 265, 261, 260, 253, 238, 231, 225, 225, 222, 217, 213, 206, 206, 198, 193, 187, 181, 178, 168, 166, 164, 163, 156, 156, 154, 144, 133, 132,]
    origin_128 = [122, 121, 120, 116, 106, 106, 102, 94, 91, 85, 85, 84, 79, 78, 74, 73, 71]
    origin_64 = [64, 63, 62, 59, 59, 58, 58, 58, 58, 54, 54, 53, 53, 47, 46, 44, 43, 42, 42, 41, 41, 40, 39, 39, 37, 37, 36, 34, 34, 31, 30, 29, 28, 22, 19, 19, 18, 18, 17, 16, 12, 10, 6, 2, 1, 1]


    cases: List[MaskedCase] = [ #todo need to modify
        MaskedCase('origin_256', origin_256, 92),  
        MaskedCase('origin_128', origin_128, 8),
        MaskedCase('origin_64', origin_64, 14),
        #MaskedCase('split_256', split_256, 76),
        #MaskedCase('split_128', split_128, 14),
        #MaskedCase('split_64', split_64, 24),
    ]

    mp.set_start_method('spawn', force=True)
    barrier = mp.Barrier(len(cases))
    result_queue: mp.Queue = mp.Queue()
    processes: List[mp.Process] = []

    for case in cases:
        p = mp.Process(target=worker_process, args=(case, m, k, n, barrier, result_queue, num_iterations))
        p.start()
        processes.append(p)

    results = [result_queue.get() for _ in cases]

    for p in processes:
        p.join()

    print('Multiprocess concurrent masked GEMM launches:')
    for result in results:
        avg_kernel_ms = sum(result['kernel_ms_list']) / len(result['kernel_ms_list'])
        max_kernel_ms = max(result['kernel_ms_list'])
        print(f" - {result['name']}: avg {avg_kernel_ms:7.3f} ms | "
              f"max {max_kernel_ms:7.3f} ms | "
              f"SM cap {result['sm_cap']:3d} -> launched {result['num_sms']:3d} grids | "
              f"masked_m sum={result['masked_sum']:6d} | max diff={result['max_diff']:.4f}")

    if results:
        per_iteration_max = []
        num_iters = len(results[0]['kernel_ms_list'])
        for idx in range(num_iters):
            per_iteration_max.append(max(result['kernel_ms_list'][idx] for result in results))

        trimmed_iter_max = sorted(per_iteration_max)
        trim_count = int(len(trimmed_iter_max) * TRIM_RATIO)
        if trim_count * 2 < len(trimmed_iter_max):
            trimmed_iter_max = trimmed_iter_max[trim_count:len(trimmed_iter_max) - trim_count]

        if trimmed_iter_max:
            concurrent_avg = sum(trimmed_iter_max) / len(trimmed_iter_max)
            longest_iteration = max(trimmed_iter_max)
        else:
            concurrent_avg = sum(per_iteration_max) / len(per_iteration_max)
            longest_iteration = max(per_iteration_max)

        print(f'\nConcurrent execution time (avg of per-iteration maxima): {concurrent_avg:7.3f} ms')
        print(f'Longest per-iteration maximum: {longest_iteration:7.3f} ms')


if __name__ == '__main__':
    main()
