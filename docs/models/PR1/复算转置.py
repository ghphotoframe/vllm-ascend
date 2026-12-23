"""用普通 PyTorch 张量比较直接按下标乘、转置视图和连续副本。无需 NPU 或模型文件。"""

import torch


def check_example():
    # 四行权重分别计算四个输出。为便于手算，忽略偏移和输入量化。
    q = torch.tensor([[2, 1], [5, 3], [4, 2], [1, 6]], dtype=torch.int8)
    x = torch.tensor([[2.0, 4.0]])
    scale = torch.tensor([0.5, 0.25, 0.5, 0.25])
    w = q.float() * scale[:, None]
    y = torch.tensor([[sum(x[0, k] * w[j, k] for k in range(2)) for j in range(4)]])
    assert w.T.data_ptr() == w.data_ptr()
    assert torch.equal(y, x @ w.T) and torch.equal(y, x @ w.T.contiguous())
    assert y.tolist() == [[4.0, 5.5, 8.0, 6.5]]
    print("按原权重下标相乘、使用转置视图、使用连续副本，三个结果均为", y.tolist())

    # 本例只含正数。把同一列相邻两行各取四位放在一起。
    b = q[::2] + q[1::2] * 16
    t = b.transpose(-2, -1)
    c = t.contiguous()
    assert b.tolist() == [[82, 49], [20, 98]]
    assert t.tolist() == c.tolist() == [[82, 20], [49, 98]]
    assert t.data_ptr() == b.data_ptr() and c.data_ptr() != b.data_ptr()
    for name, a in [("文件字节矩阵", b), ("转置视图", t), ("连续副本", c)]:
        order = list(a.untyped_storage())
        print(name, "按行读", a.tolist(), "底层字节顺序", order)
    assert list(t.untyped_storage()) == [82, 49, 20, 98]
    assert list(c.untyped_storage()) == [82, 20, 49, 98]


def check_full_size():
    # 取一个专家，用相同形状的普通连续张量。这里只验证步长和类型转换条件。
    b = torch.zeros((1, 1280, 768), dtype=torch.int8)
    t = b.transpose(-2, -1)
    c = t.contiguous()
    assert t.data_ptr() == b.data_ptr() and c.data_ptr() != b.data_ptr()
    for name, a in [("加载后", b), ("转置视图", t), ("连续副本", c)]:
        print(name, "形状", list(a.shape), "步长", list(a.stride()))
    assert t.stride(-1) == 768 and c.stride(-1) == 1
    try:
        t.view(torch.int32)
    except RuntimeError as error:
        print("直接对转置视图调用 view(torch.int32)", error)
    else:
        raise AssertionError(
            "当前 PyTorch 接受了末维步长为 768 的类型转换，需重新核对接口"
        )
    grouped = c.view(torch.int32)
    assert grouped.shape == (1, 768, 320) and grouped.data_ptr() == c.data_ptr()
    print("对连续副本按四个字节一组查看", list(grouped.shape), "与副本共用存储")
    print("单专家一份权重的字节数", b.numel() * b.element_size())


if __name__ == "__main__":
    print("PyTorch", torch.__version__, "CPU。未执行昇腾专用格式转换和 NPU 计算。")
    check_example()
    check_full_size()
