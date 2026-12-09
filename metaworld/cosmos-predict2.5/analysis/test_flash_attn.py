import torch
from torch.utils import benchmark
from flash_attn import flash_attn_func

"""
python analysis/test_flash_attn.py
测试 FlashAttention 与 PyTorch 原生 Attention 的速度对比
结论：一样快
"""

batch = 4
seqlen = 8192
num_heads = 16
head_dim = 64


q = torch.randn(batch, seqlen, num_heads, head_dim, device="cuda", dtype=torch.float16)
k = torch.randn(batch, seqlen, num_heads, head_dim, device="cuda", dtype=torch.float16)
v = torch.randn(batch, seqlen, num_heads, head_dim, device="cuda", dtype=torch.float16)


# =============================
#  FlashAttention
# =============================
def run_flash():
    out = flash_attn_func(q, k, v)
    torch.cuda.synchronize()


# =============================
#  普通Attention (scaled_dot_product_attention)
# =============================
def run_torch():
    q2 = q.transpose(1, 2)  # (b, n, s, h)
    k2 = k.transpose(1, 2)
    v2 = v.transpose(1, 2)

    out = torch.nn.functional.scaled_dot_product_attention(
        q2, k2, v2, attn_mask=None, dropout_p=0.0, is_causal=False
    )
    torch.cuda.synchronize()


print("==== 使用 FlashAttention ====")
print(benchmark.Timer(stmt='run_flash()', globals=globals()).blocked_autorange())

print("==== 使用 PyTorch 普通 Attention ====")
print(benchmark.Timer(stmt='run_torch()', globals=globals()).blocked_autorange())
