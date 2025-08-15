# depgraph_prune_dfine.py
import torch
import torch.nn as nn
import torch_pruning as tp

# ====== 1) 你的模型构建 / 加载 ======
def create_model():
    # TODO: 替换为 D-FINE 的构造
    # from networks.dfine import DFine
    # return DFine(...)
    raise NotImplementedError

def load_checkpoint(model, ckpt=None):
    if ckpt:
        sd = torch.load(ckpt, map_location='cpu')
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        # 兼容 DataParallel 前缀
        new_sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(new_sd, strict=False)
    return model

# ====== 2) 一些通用规则：忽略层/约束 ======
def is_depthwise(m: nn.Conv2d):
    return isinstance(m, nn.Conv2d) and m.groups == m.in_channels == m.out_channels

def collect_ignored_layers(model: nn.Module):
    ignored = set()
    for m in model.modules():
        # a) 忽略 depthwise（收益小、约束多）
        if is_depthwise(m):
            ignored.add(m)
        # b) 忽略“最后输出到 RGB”的卷积（通常 out=3）
        if isinstance(m, nn.Conv2d) and m.out_channels in (1, 3):
            ignored.add(m)
        # c) 强分组卷积也建议忽略（按需）
        if isinstance(m, nn.Conv2d) and m.groups > 1 and not is_depthwise(m):
            ignored.add(m)
    return list(ignored)

def detect_round_to(model: nn.Module, base_round=8):
    # 若模型里有 PixelShuffle(r)，建议让通道按 r^2 对齐
    r2_max = 1
    for m in model.modules():
        if isinstance(m, nn.PixelShuffle):
            r2_max = max(r2_max, m.upscale_factor * m.upscale_factor)
    return max(base_round, r2_max)

# ====== 3) 重要性 & 选通道工具 ======
@torch.no_grad()
def _channel_scores(module: nn.Module, p=2):
    if isinstance(module, nn.Conv2d):
        W = module.weight.data.flatten(1)  # [out, in*k*k]
    elif isinstance(module, nn.Linear):
        W = module.weight.data  # [out, in]
    else:
        return None
    if p == 1:
        return W.abs().mean(dim=1)  # L1
    else:
        return torch.sqrt((W * W).sum(dim=1) + 1e-12)  # L2

def select_idxs_by_ratio(root_module, ratio: float, multiple_of: int):
    scores = _channel_scores(root_module, p=2)
    if scores is None:
        return []
    outc = scores.numel()
    k = int(outc * ratio)
    # 保障硬件/PixelShuffle 对齐：按 multiple_of 向下取整
    if multiple_of > 1:
        k = (k // multiple_of) * multiple_of
    # 避免把通道剪没
    k = max(0, min(k, max(0, outc - 1)))
    if k == 0:
        return []
    idxs = scores.argsort()[:k].tolist()  # 选“最不重要”的通道
    return idxs

# ====== 4) 主流程：逐组剪 ======
def main(
    ckpt=None,
    save_path="dfine_depgraph_pruned.pth",
    example_res=(3, 256, 256),
    group_ratio=0.25,     # 每个 group 剪 25% 输出通道（可调）
    base_round_to=8,      # 硬件友好对齐
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_model().to(device).eval()
    model = load_checkpoint(model, ckpt)

    example_inputs = torch.randn(1, *example_res, device=device)

    # 统计基线
    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"[BASE] {base_macs/1e9:.3f}G MACs, {base_params/1e6:.3f}M params")

    # **不要用 no_grad**：需要开启 autograd 构图
    DG = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)

    ignored_layers = collect_ignored_layers(model)
    round_to = detect_round_to(model, base_round=base_round_to)
    print(f"round_to = {round_to}, ignored_layers = {len(ignored_layers)}")

    # 顺序扫描所有可剪组（Conv/Linear 作为根）
    for group in DG.get_all_groups(
        ignored_layers=ignored_layers,
        root_module_types=[nn.Conv2d, nn.Linear],
    ):
        dep, _ = group[0]  # 根依赖
        root = dep.target.module

        # 针对当前 root 计算要剪的通道索引
        idxs = select_idxs_by_ratio(root, ratio=group_ratio, multiple_of=round_to)

        if not idxs:
            continue

        # 安全性检查
        if DG.check_pruning_group(group, idxs=idxs):
            print(f"Prune {root.__class__.__name__}({getattr(root, 'out_channels', getattr(root, 'out_features', '?'))}) -> -{len(idxs)} ch")
            group.prune(idxs=idxs)

    # 剪后跑一次前向，确保图没断
    with torch.no_grad():
        _ = model(example_inputs)

    macs, params = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"[PRUNED] {macs/1e9:.3f}G MACs, {params/1e6:.3f}M params "
          f"({macs/base_macs:.3f}x of MACs)")

    # **保存结构+权重**（不是 state_dict）
    model.zero_grad()
    torch.save(model, save_path)  # PyTorch 2.6+ 可能需要 weights_only=False
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    main(
        ckpt="path/to/dfine.ckpt",
        save_path="dfine_depgraph_pruned.pth",
        example_res=(3, 256, 256),
        group_ratio=0.2,   # 先温和一点
        base_round_to=8,
    )
