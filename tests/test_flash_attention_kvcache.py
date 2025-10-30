import math
from typing import Any, Dict, Optional, Tuple

#import pytest
import torch

from sgl_kernel.flash_attn import flash_attn_with_kvcache


PAGE_SIZE = 1


def is_fa3_supported(device: Optional[torch.device] = None) -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major in {8, 9} and torch.version.cuda >= "12.3"


def _generate_paged_cache(
    batch_size: int,
    seqlen_k: int,
    nheads_k: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks_per_seq = math.ceil(seqlen_k / PAGE_SIZE)
    total_blocks = batch_size * blocks_per_seq
    k_cache_storage = torch.randn(
        total_blocks, PAGE_SIZE, nheads_k, head_dim, device=device, dtype=dtype
    )
    v_cache_storage = torch.randn(
        total_blocks, PAGE_SIZE, nheads_k, head_dim, device=device, dtype=dtype
    )
    page_table = (
        torch.arange(total_blocks, device=device, dtype=torch.int32)
        .view(batch_size, blocks_per_seq)
        .contiguous()
    )
    return k_cache_storage, v_cache_storage, page_table


def _generate_inputs(
    batch_size: int,
    seqlen_q: int,
    seqlen_k: int,
    nheads: int,
    nheads_k: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    use_paged_cache: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    torch.manual_seed(0)
    q = torch.randn(
        batch_size, seqlen_q, nheads, head_dim, device=device, dtype=dtype
    ).contiguous()
    if use_paged_cache:
        k_cache, v_cache, page_table = _generate_paged_cache(
            batch_size, seqlen_k, nheads_k, head_dim, dtype, device
        )
    else:
        k_cache = torch.randn(
            batch_size, seqlen_k, nheads_k, head_dim, device=device, dtype=dtype
        ).contiguous()
        v_cache = torch.randn(
            batch_size, seqlen_k, nheads_k, head_dim, device=device, dtype=dtype
        ).contiguous()
        page_table = None
    return q, k_cache, v_cache, page_table


def prepare_flash_attention_inputs(
    batch_size: int,
    seqlen_q: int,
    seqlen_k: int,
    nheads: int,
    nheads_k: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    use_paged_cache: bool,
    causal: bool,
    return_softmax_lse: bool,
    *,
    softcap: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    softmax_scale: Optional[float] = None,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    if use_paged_cache and seqlen_k % PAGE_SIZE != 0:
        raise ValueError("Paged cache requires sequence length multiple of page size")

    torch.manual_seed(seed)
    q, k_cache, v_cache, page_table = _generate_inputs(
        batch_size,
        seqlen_q,
        seqlen_k,
        nheads,
        nheads_k,
        head_dim,
        dtype,
        device,
        use_paged_cache,
    )
    q_reshaped = q.contiguous().view(-1, nheads, head_dim)
    cache_seqlens = torch.full(
        (batch_size,), seqlen_k, dtype=torch.int32, device=device
    )
    cu_seqlens_q = torch.arange(
        0,
        (batch_size + 1) * seqlen_q,
        step=seqlen_q,
        dtype=torch.int32,
        device=device,
    )
    cu_seqlens_k_new = torch.arange(
        0,
        (batch_size + 1) * seqlen_k,
        step=seqlen_k,
        dtype=torch.int32,
        device=device,
    )

    resolved_scale = (
        softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    )
    call_kwargs: Dict[str, Any] = {
        "cache_seqlens": cache_seqlens,
        "page_table": page_table,
        "causal": causal,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k_new": cu_seqlens_k_new,
        "max_seqlen_q": seqlen_q,
        "softmax_scale": resolved_scale,
        "window_size": window_size,
        "softcap": softcap,
        "k_descale": None,
        "v_descale": None,
        "return_softmax_lse": return_softmax_lse,
    }
    return q_reshaped, k_cache, v_cache, call_kwargs


def _benchmark_flash_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    call_kwargs: Dict[str, Any],
    iterations: int = 20,
) -> float:
    warmup = max(2, iterations // 5)
    with torch.inference_mode():
        for _ in range(warmup):
            flash_attn_with_kvcache(q, k_cache, v_cache, **call_kwargs)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    with torch.inference_mode():
        for _ in range(iterations):
            flash_attn_with_kvcache(q, k_cache, v_cache, **call_kwargs)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iterations


def create_flash_attention_runtime(
    *,
    device: Optional[torch.device] = None,
    batch_size: int = 800,
    seqlen_q: int = 1,
    seqlen_k: int = 128,
    nheads: int = 16,
    nheads_k: int = 4,
    head_dim: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    use_paged_cache: bool = True,
    causal: bool = True,
    return_softmax_lse: bool = True,
    softcap: float = 0.0,
    window_size: Tuple[int, int] = (-1, -1),
    softmax_scale: Optional[float] = None,
    seed: int = 0,
    sm_margin: int = 0
) -> Dict[str, Any]:
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for flash attention runtime")
        device = torch.device("cuda")

    (
        q_reshaped,
        k_cache,
        v_cache,
        call_kwargs,
    ) = prepare_flash_attention_inputs(
        batch_size,
        seqlen_q,
        seqlen_k,
        nheads,
        nheads_k,
        head_dim,
        dtype,
        device,
        use_paged_cache,
        causal,
        return_softmax_lse,
        softcap=softcap,
        window_size=window_size,
        softmax_scale=softmax_scale,
        seed=seed,
    )
    call_kwargs["sm_margin"] = sm_margin
    def runtime_flash_attn(*, STREAM=None, **_):
        stream = (
            torch.cuda.ExternalStream(STREAM)
            if STREAM is not None
            else torch.cuda.current_stream()
        )
        with torch.cuda.stream(stream), torch.inference_mode():
            flash_attn_with_kvcache(q_reshaped, k_cache, v_cache, **call_kwargs)

    return {
        "runtime": runtime_flash_attn,
        "call_kwargs": call_kwargs,
    }

'''
@pytest.mark.skipif(
    not is_fa3_supported(), reason="flash_attn_with_kvcache requires SM80+/CUDA >= 12.3"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("causal", [True])
@pytest.mark.parametrize("use_paged_cache", [True])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k", [(1, 128)]
)
'''
def test_flash_attn_with_kvcache_speed(
    dtype: torch.dtype,
    causal: bool,
    use_paged_cache: bool,
    seqlen_q: int,
    seqlen_k: int,
) -> None:
    if not torch.cuda.is_available():
        pass
        #pytest.skip("CUDA device is required for flash_attn_with_kvcache benchmarks")

    device = torch.device("cuda")
    batch_size = 800
    nheads = 16
    nheads_k = 4
    head_dim = 128
    assert nheads % nheads_k == 0

    (
        q_reshaped,
        k_cache,
        v_cache,
        call_kwargs,
    ) = prepare_flash_attention_inputs(
        batch_size,
        seqlen_q,
        seqlen_k,
        nheads,
        nheads_k,
        head_dim,
        dtype,
        device,
        use_paged_cache,
        causal,
        return_softmax_lse=True,
    )

    avg_ms = _benchmark_flash_attn(q_reshaped, k_cache, v_cache, call_kwargs)
    print(
        f"flash_attn_with_kvcache speed | dtype={dtype} causal={causal} "
        f"paged={use_paged_cache} seqlen_q={seqlen_q} seqlen_k={seqlen_k} "
        f"batch={batch_size} heads={nheads} head_dim={head_dim} -> {avg_ms:.3f} ms"
    )

'''
if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
'''
