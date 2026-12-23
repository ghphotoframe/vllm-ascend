"""核对 #23552 的请求行与页号。仅在 CPU 模拟算子，输入文件取自 45e4ff8。

运行方式见《人工评审六条解读》。只取已核对的 _convolve，
用散列校验限定代码版本。不会导入提供的整个模块。
"""
import argparse
from hashlib import sha256
from itertools import accumulate, product
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import torch


def reviewed_method(path):
    rows = path.read_text(encoding="utf-8").splitlines(keepends=True)
    method = "".join(rows[37:91])
    if sha256(method.encode()).hexdigest() != "eb570cc50b65aae01385f7fd7050794e1979fde64365dd48fdd71a9e72ee740c":
        raise ValueError("请使用 #23552 提交 45e4ff8 中的原文件，已停止执行")
    return compile(dedent(method), "45e4ff8:_convolve", "exec")


def run(method, lengths, prefill, dim_first, verbose=False):
    # 整个缓存有 6 页。每页前 12 个数存状态，末尾 8 个数用来检查误写。
    n = len(lengths)
    ids = torch.arange(2, n + 2, dtype=torch.int32)
    starts = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
    flags = torch.tensor([i % 2 == 0 for i in range(n)], dtype=torch.bool)
    meta = SimpleNamespace(non_spec_state_indices_tensor=ids, non_spec_query_start_loc=starts,
                           num_prefills=n if prefill else 0, has_initial_state=flags)
    shape = (6, 2) if dim_first else (2, 6)
    raw = torch.arange(6, dtype=torch.float16)[:, None].repeat(1, 20)
    state = raw[:, :12].view(6, *shape)
    expected = raw.clone()
    for i, length in enumerate(lengths):
        if length > 0:
            expected[i + 2, :12] = 10 * (i + 1)
    conv = SimpleNamespace(weight=torch.ones(2, 1, 3), bias=None)
    layer = SimpleNamespace(kv_cache=(state, None), q_conv1d=conv, k_conv1d=conv,
                            v_conv1d=conv, local_num_heads=1, head_dim=2)
    x = [torch.ones(sum(lengths), 2, dtype=torch.bfloat16) for _ in range(3)]

    def gather(cache, indices, keep, output_dtype):
        assert indices.tolist() == ids.tolist() + [0]
        assert keep.tolist() == [bool(v and (not prefill or flags[i])) for i, v in enumerate(lengths)] + [False]
        return torch.where(keep[:, None, None], cache[indices.long()], 0).to(output_dtype)

    def update(x, rows, weights, **kwargs):
        mapping = kwargs["conv_state_indices"].tolist()
        assert mapping == [i if size else n for i, size in enumerate(lengths)]
        assert rows.shape == (n + 1, 2, 6) and kwargs["null_block_id"] == n
        # 不算卷积。只让不同请求产生不同的标记，便于发现交换或误写。
        for i, pos in enumerate(mapping):
            if pos != n:
                rows[pos].fill_(10 * (i + 1))
        if verbose:
            print("starts", starts.tolist(), "indices", ids.tolist(), "temporary rows", mapping)
        return x

    def chunk(x, weights, bias, *, conv_states, cache_indices, **kwargs):
        return update(x, conv_states, weights, conv_state_indices=cache_indices, **kwargs)

    def scatter(cache, indices, rows, active_rows):
        assert active_rows.tolist() == [v > 0 for v in lengths]
        assert len(rows) == len(indices) == n
        cache[indices[active_rows].long()] = rows[active_rows].to(cache.dtype)
        if verbose:
            print("active", active_rows.tolist(), "target pages", indices[active_rows].tolist(),
                  "pages 2..", raw[2:2+n, 0].tolist())

    ns = dict(torch=torch, NULL_BLOCK_ID=0, PAD_SLOT_ID=-1, is_conv_state_dim_first=lambda: dim_first,
              gather_ssm_states=gather, scatter_ssm_states_=scatter, causal_conv1d_fn=chunk,
              causal_conv1d_update=update)
    exec(method, ns)
    ns["_convolve"](layer, x, meta)
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    method = reviewed_method(args.source)
    for values in ([0, 1], [0, 0], [0], [0, 0, 2]):
        starts = torch.tensor(values)
        print("boundaries", values, "has tokens", (starts[1:] > starts[:-1]).tolist())
    count = 0
    for prefill in (False, True):
        for dim_first in (False, True):
            for n in (1, 2, 3):
                for lengths in product(range(3 if prefill else 2), repeat=n):
                    run(method, lengths, prefill, dim_first,
                        prefill and not dim_first and lengths in [(0, 2), (2, 0), (1, 0, 2)])
                    count += 1
    print(count, "CPU cases passed. Convolution, gather and scatter are simulated. No NPU.")
