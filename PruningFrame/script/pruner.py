# pruner_prune_dfine.py
import torch
import torch.nn as nn
import torch_pruning as tp

def create_model():
    # TODO: 替换为你的 D-FINE 构造
    raise NotImplementedError

def load_checkpoint(model, ckpt=None):
    if ckpt:
        sd = torch.load(ckpt, map_location='cpu')
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
    return model

def collect_ignored_layers(model):
    ignored = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.out_channels in (1, 3):
            ignored.append(m)           # 输出到灰度/RGB
        if isinstance(m, nn.Conv2d) and (m.groups > 1):
            ignored.append(m)           # 深度可分离/分组卷积
    return ignored

def detect_round_to(model, base_round=8):
    r2_max = 1
    for m in model.modules():
        if isinstance(m, nn.PixelShuffle):
            r2_max = max(r2_max, m.upscale_factor * m.upscale_factor)
    return max(base_round, r2_max)

def main(
    ckpt=None,
    example_res=(3, 256, 256),
    pruning_ratio=0.35,   # “通道”剪 35%（注意不是参数比例）
    save_path="dfine_pruner_pruned.pth",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_model().to(device).eval()
    model = load_checkpoint(model, ckpt)
    example_inputs = torch.randn(1, *example_res, device=device)

    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"[BASE] {base_macs/1e9:.3f}G MACs, {base_params/1e6:.3f}M params")

    imp = tp.importance.GroupMagnitudeImportance(p=2)
    ignored = collect_ignored_layers(model)
    round_to = detect_round_to(model, base_round=8)

    pruner = tp.pruner.BasePruner(
        model,
        example_inputs,
        importance=imp,
        pruning_ratio=pruning_ratio,       # 默认通道剪比例
        # pruning_ratio_dict={(model.encoder,):0.3, (model.decoder,):0.4},  # 可选：分块不同配比
        ignored_layers=ignored,
        round_to=round_to,
        global_pruning=True,               # 全局排名
        isomorphic=True,                   # 更稳的全局匹配
    )

    tp.utils.print_tool.before_pruning(model)
    pruner.step()  # 一步到位
    tp.utils.print_tool.after_pruning(model)

    macs, params = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"[PRUNED] {base_macs/1e9:.3f}G -> {macs/1e9:.3f}G, "
          f"Params {base_params/1e6:.3f}M -> {params/1e6:.3f}M, "
          f"MACs ratio={macs/base_macs:.3f}")

    model.zero_grad()
    torch.save(model, save_path)  # 非 state_dict
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    main(
        ckpt="path/to/dfine.ckpt",
        example_res=(3, 256, 256),
        pruning_ratio=0.30,   # 先从 0.3 试起
        save_path="dfine_pruner_pruned.pth",
    )
