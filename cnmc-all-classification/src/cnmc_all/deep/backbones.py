"""Phần mở rộng – Backbone ResNet18 / 34 / 50 và chiến lược đóng băng / mở băng (PDF 11.2, 11.3).

Người phụ trách: B.

Chiến lược (``STRATEGIES``):

- ``frozen``   : chỉ lớp fc mới được học (ResNet18/34: 1.026 tham số, ResNet50: 4.098)
- ``partial``  : layer4 + fc (tuỳ chọn)
- ``unfrozen`` : toàn bộ mạng

Luôn dùng trọng số ``IMAGENET1K_V1`` cho cả ba mạng: ``DEFAULT`` của ResNet50 là bản V2
(top-1 80,858%), so sánh sẽ không công bằng.
"""

import pandas as pd
from torch import nn
from torchvision import models

BACKBONES = ("resnet18", "resnet34", "resnet50")
STRATEGIES = ("frozen", "partial", "unfrozen")
WEIGHTS = "IMAGENET1K_V1"
NUM_CLASSES = 2  # 0 = hem, 1 = ALL

# phần được học thêm (ngoài fc) theo chiến lược
_TRAINABLE_PREFIXES = {"frozen": ("fc.",), "partial": ("layer4.", "fc."), "unfrozen": ("",)}


def _check(name=None, strategy=None):
    if name is not None and name not in BACKBONES:
        raise ValueError(f"Backbone không hỗ trợ: {name!r}. Chọn một trong {BACKBONES}.")
    if strategy is not None and strategy not in STRATEGIES:
        raise ValueError(f"Chiến lược không hỗ trợ: {strategy!r}. Chọn một trong {STRATEGIES}.")


def build_backbone(name, pretrained=True):
    """Tạo ResNet của torchvision, trọng số ImageNet ``IMAGENET1K_V1`` (lớp fc vẫn 1000 lớp).

    Args:
        name: "resnet18", "resnet34" hoặc "resnet50".
        pretrained: False để khởi tạo ngẫu nhiên (chạy test, đếm tham số mà không tải trọng số).
    """
    _check(name=name)
    return getattr(models, name)(weights=WEIGHTS if pretrained else None)


def replace_head(model, num_classes=NUM_CLASSES):
    """Thay fc 1000 lớp bằng fc ``num_classes`` lớp: 512 -> 2 (ResNet18/34), 2048 -> 2 (R50)."""
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def apply_strategy(model, strategy):
    """Đặt ``requires_grad`` theo chiến lược; trả về chính ``model``."""
    _check(strategy=strategy)
    prefixes = _TRAINABLE_PREFIXES[strategy]
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(prefixes)
    return model


def build_model(name, strategy, pretrained=True, num_classes=NUM_CLASSES):
    """Gộp 3 bước: ``build_backbone`` -> ``replace_head`` -> ``apply_strategy``."""
    model = build_backbone(name, pretrained=pretrained)
    replace_head(model, num_classes)
    return apply_strategy(model, strategy)


def set_train_mode(model, strategy):
    """Gọi THAY cho ``model.train()`` trước mỗi epoch.

    ``requires_grad = False`` chỉ ngăn trọng số đổi. Ở chế độ train, BatchNorm vẫn cập nhật
    running mean / var theo ảnh tế bào, tức backbone vẫn bị thay đổi. Vì vậy phần bị đóng băng
    được đặt về ``eval()``; chỉ phần được học ở chế độ ``train()``.
    """
    _check(strategy=strategy)
    if strategy == "unfrozen":
        return model.train()
    model.eval()
    model.fc.train()
    if strategy == "partial":
        model.layer4.train()
    return model


def count_parameters(model):
    """Trả ``(tổng số tham số, số tham số được học)``.

    Ví dụ ResNet18 mở băng: 11.689.512 − (512·1000 + 1000) + 1.026 = 11.177.538 (PDF 11.3).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def param_groups(model, lr_backbone=1e-4, lr_head=1e-3, weight_decay=1e-4):
    """Hai nhóm tham số cho ``torch.optim.AdamW``: backbone (lr nhỏ, đã tốt sẵn) và fc mới (lr lớn).

    Chỉ gồm tham số có ``requires_grad``; nhóm rỗng bị bỏ (đóng băng thì chỉ còn nhóm fc).

    Ví dụ:
        optimizer = torch.optim.AdamW(param_groups(model))
    """
    head, backbone = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (head if name.startswith("fc.") else backbone).append(p)
    groups = []
    if backbone:
        groups.append(
            {
                "params": backbone,
                "lr": lr_backbone,
                "weight_decay": weight_decay,
                "name": "backbone",
            }
        )
    if head:
        groups.append({"params": head, "lr": lr_head, "weight_decay": weight_decay, "name": "head"})
    return groups


def param_table(backbones=BACKBONES, strategies=STRATEGIES):
    """Bảng số tham số tổng / được học theo backbone x chiến lược (xuất ``b7_param_table.csv``).

    Đếm trên mạng khởi tạo ngẫu nhiên nên không cần tải trọng số; số lượng y hệt bản đã huấn luyện.
    """
    rows = []
    for name in backbones:
        original_total, _ = count_parameters(build_backbone(name, pretrained=False))
        for strategy in strategies:
            total, trainable = count_parameters(build_model(name, strategy, pretrained=False))
            rows.append(
                {
                    "backbone": name,
                    "strategy": strategy,
                    "total_params_imagenet": original_total,
                    "total_params": total,
                    "trainable_params": trainable,
                    "trainable_percent": round(100 * trainable / total, 4),
                }
            )
    return pd.DataFrame(rows)
