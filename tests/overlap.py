import torch
import torch.nn.functional as F
import sys
sys.path.insert(0, "/mnt/jiaqi-volume/libsmctrl")
import pysmctrl
sys.path.insert(0, "/mnt/jiaqi-volume/PP-SGLang")
from sglang.sgl_kernel import (
    apply_shuffle_mul_sum,
    cutlass_fp4_group_mm,
    fp8_blockwise_scaled_grouped_mm,
    prepare_moe_input,
    scaled_fp4_experts_quant,
    shuffle_rows,
    silu_and_mul,
)
def swiglu(c1,intermediate):

    return silu_and_mul(c1, intermediate)
# ======= 两个算子 =======
def gemm_op(A, B, *, STREAM):
    with torch.cuda.stream(STREAM):
        return torch.matmul(A, B)

def layernorm_op(X, gamma, beta, *, STREAM):
    with torch.cuda.stream(STREAM):
        return F.layer_norm(X, X.shape[-1:], gamma, beta)

# ======= 自动造数据 =======
def make_inputs():
    M, K, N = 1024, 2048, 2048   # GEMM
    LN_B, LN_F = 1024, 2048        # LayerNorm
    A = torch.randn(M, K, device='cuda', dtype=torch.float16)
    B = torch.randn(K, N, device='cuda', dtype=torch.float16)
    X = torch.randn(LN_B, LN_F, device='cuda', dtype=torch.float16)
    gamma = torch.ones(LN_F, device='cuda', dtype=torch.float16)
    beta  = torch.zeros(LN_F, device='cuda', dtype=torch.float16)
    c1 = torch.empty((M * 8, 1536 * 2), device='cuda', dtype=torch.float16)
    intermediate = torch.empty((M * 8, 1546), device='cuda', dtype=torch.float16)
    return (A, B), (X, gamma, beta),(c1,intermediate)

def _set_masks(enable_mask, s_gemm, s_ln, sm_Tensor, sm_Cuda):
    total_sm = torch.cuda.get_device_properties(0).multi_processor_count
    if not enable_mask:
        print("[jqruan] using DG consistent block (no mask)")
        return

    assert sm_Tensor >= 0 and sm_Cuda >= 0 and sm_Tensor + sm_Cuda <= total_sm, \
        f"invalid SM split: Tensor={sm_Tensor}, Cuda={sm_Cuda}, total={total_sm}"

    print(f"[jqruan] enable SM masks: total={total_sm}, GEMM={sm_Tensor}, LN={sm_Cuda}")
    # 注意：不再使用 //2；按用户配额精确切分，保证 GEMM 与 LN 不重叠
    mask_gemm = pysmctrl.generate_mask(sm_Tensor//2, 0)           # [0, sm_Tensor)
    mask_ln   = pysmctrl.generate_mask(sm_Cuda//2, sm_Tensor//2)     # [sm_Tensor, sm_Tensor+sm_Cuda)

    pysmctrl.set_stream_mask(s_gemm, mask_gemm)
    pysmctrl.set_stream_mask(s_ln,   mask_ln)

def _warmup(s_gemm, s_ln, A, B, X, gamma, beta, rounds=3):
    for _ in range(rounds):
        gemm_op(A, B, STREAM=s_gemm)
        layernorm_op(X, gamma, beta, STREAM=s_ln)
        # s_gemm.synchronize(); s_ln.synchronize()

def _time_serial(iters, A, B, X, gamma, beta):
    # 新建一条不设置任何 mask 的流
    s_ser = torch.cuda.Stream()
    flush_L2(s_ser)
    # torch.cuda.synchronize()
    # start = torch.cuda.Event(enable_timing=True)
    # end   = torch.cuda.Event(enable_timing=True)
    # start.record()

    for _ in range(iters):
        # 同一条流上顺序执行：天然串行、且不受 SM 掩码限制
        gemm_op(A, B, STREAM=s_ser)
        layernorm_op(X, gamma, beta, STREAM=s_ser)

    # s_ser.synchronize()
    # end.record()
    # torch.cuda.synchronize()
    # return start.elapsed_time(end)
def flush_L2(stream, bytes_multiplier=8, min_bytes=64<<20):
    """
    用一个远大于 L2 的 buffer 做一次就地加法，迫使 L2 被新数据覆盖。
    - bytes_multiplier: 工作集相对 L2 的倍数（默认 8x）
    - min_bytes: 至少刷 64MB，避免小卡 L2 过小导致不明显
    """
    props = torch.cuda.get_device_properties(0)
    l2_bytes = getattr(props, "l2_cache_size", 4<<20)  # 兜底 4MB
    work_bytes = max(min_bytes, l2_bytes * bytes_multiplier)

    # 选用 FP16，2 字节/elem；你也可用 FP32
    elem_size = 2
    numel = work_bytes // elem_size
    buf = torch.empty(numel, device="cuda", dtype=torch.float16)

    # 在指定 stream 上做一次就地写（会触发整段读写，顶掉 L2）
    with torch.cuda.stream(stream):
        buf.add_(1)  # 简单、有效；整段遍历
    stream.synchronize()

def _time_parallel(s_gemm, s_ln, iters, A, B, X, gamma, beta):
    # 并行：同一轮里同时 launch 两个算子，在不同 stream 上并发
    flush_L2(s_gemm)
    flush_L2(s_ln)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    start.record()

    for _ in range(iters):
        gemm_op(A, B, STREAM=s_gemm)
        layernorm_op(X, gamma, beta, STREAM=s_ln)

    # s_gemm.synchronize(); s_ln.synchronize()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)

def run_two_streams(enable_mask=True, warmup=3, iters=10, sm_Tensor=40, sm_Cuda=20):
    (A, B), (X, gamma, beta) = make_inputs()

    s0 = torch.cuda.Stream()  # GEMM
    s1 = torch.cuda.Stream()  # LN

    _set_masks(enable_mask, s0, s1, sm_Tensor, sm_Cuda)

    # ✅ 绑定张量到各自流，避免跨流隐式同步（只读也建议绑定，减少事件）
    A.record_stream(s0); B.record_stream(s0)
    X.record_stream(s1); gamma.record_stream(s1); beta.record_stream(s1)

    # warmup
    # _warmup(s0, s1, A, B, X, gamma, beta, rounds=warmup)

    # 串行（不带掩码，用新流或默认流）——保持你之前的实现即可
    _time_serial(iters, A, B, X, gamma, beta)

    # 并行
    # _time_parallel(s0, s1, iters, A, B, X, gamma, beta)
    # print(f"[parallel] total={parallel_ms:.3f} ms, avg/iter={parallel_ms/iters:.3f} ms")

if __name__ == "__main__":
    # 例：GEMM 用 94 个 SM，LayerNorm 用 20 个 SM（请确保两者之和不超过该卡 total SM）
    run_two_streams(enable_mask=True, warmup=3, iters=10, sm_Tensor=20, sm_Cuda=20)
