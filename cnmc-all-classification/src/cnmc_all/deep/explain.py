"""Phần mở rộng – Grad-CAM: mạng nhìn vào đâu khi quyết định (PDF 11.7).

Người phụ trách: B.

Với ảnh x và điểm y_c của lớp c (mặc định ALL = 1), lấy bản đồ đặc trưng A_k của layer4
(7 x 7 với ảnh 224):

    α_k = (1/Z) Σ_ij ∂y_c / ∂A_k[i, j]       (mức quan trọng của kênh k)
    L   = ReLU(Σ_k α_k A_k)

L được phóng về kích thước ảnh và chuẩn hoá về [0, 1] để chồng lên ảnh.
"""

import numpy as np
import torch
from torch.nn import functional


def grad_cam(model, image, target_class=1, layer=None):
    """Tính bản đồ Grad-CAM cho một ảnh.

    Args:
        model: ResNet (đã ``replace_head``). Trong lúc tính hàm chuyển sang ``eval()``, xong thì
            trả lại đúng chế độ cũ của từng module và không để lại ``.grad`` trên tham số, nên
            gọi giữa lúc huấn luyện cũng an toàn.
        image: tensor đã chuẩn hoá ImageNet, shape (3, H, W) hoặc (1, 3, H, W).
        target_class: lớp cần giải thích (1 = ALL, 0 = hem); None = lớp mạng dự đoán.
        layer: lớp lấy bản đồ đặc trưng; mặc định ``model.layer4``.

    Returns:
        ``(cam, probs)``: ``cam`` là mảng numpy (H, W) trong [0, 1]; ``probs`` là xác suất
        softmax (numpy, 2 phần tử) để ghi kèm nhận xét.
    """
    layer = model.layer4 if layer is None else layer
    x = image.unsqueeze(0) if image.dim() == 3 else image
    device = next(model.parameters()).device
    x = x.to(device)

    store = {}

    def forward_hook(_module, _inp, out):
        store["act"] = out

    # Lưu chế độ train / eval của TỪNG module để trả lại y nguyên: grad_cam có thể được gọi giữa
    # lúc huấn luyện, khi set_train_mode đang để BatchNorm phần đóng băng ở eval. Dùng
    # model.train(cũ) sẽ bật lại train cho cả mạng và làm mất điều này.
    modes = {m: m.training for m in model.modules()}
    handle = layer.register_forward_hook(forward_hook)
    try:
        model.eval()
        with torch.enable_grad():
            # backbone đóng băng (requires_grad = False) thì layer4 không có gradient; cho ảnh
            # đầu vào requires_grad để đồ thị tính toán đi qua layer4
            x = x.detach().requires_grad_(True)
            logits = model(x)
            if target_class is None:
                target_class = int(logits.argmax(dim=1)[0])
            score = logits[0, target_class]
            # autograd.grad chỉ trả gradient theo bản đồ đặc trưng, không cộng dồn vào .grad của
            # tham số (backward() sẽ để lại .grad, có thể lẫn vào bước huấn luyện kế tiếp)
            (store["grad"],) = torch.autograd.grad(score, store["act"])
    finally:
        handle.remove()
        for m, training in modes.items():  # cha trước, con sau: con ghi đè đúng chế độ cũ
            m.train(training)

    act, grad = store["act"].detach(), store["grad"].detach()  # (1, K, h, w)
    alpha = grad.mean(dim=(2, 3), keepdim=True)  # α_k
    cam = functional.relu((alpha * act).sum(dim=1, keepdim=True))  # L = ReLU(Σ α_k A_k)
    cam = functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() > 0 else cam
    probs = torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()
    return cam.cpu().numpy().astype(np.float32), probs


def cam_inside_ratio(cam, mask):
    """Phần trăm "năng lượng" Grad-CAM nằm trong ``mask`` (ví dụ mask vùng đậm của Bước 3).

    ``mask`` phải cùng kích thước với ``cam`` (resize mask về 224 x 224 với INTER_NEAREST trước).
    Giá trị cao: mạng tập trung vào vùng nhân / vùng đậm, hợp lý về sinh học; thấp: mạng có thể
    dựa vào nền hoặc khác biệt nhuộm màu.
    """
    mask = np.asarray(mask) > 0
    total = float(cam.sum())
    return float(cam[mask].sum() / total) if total > 0 else float("nan")


def cam_lift(cam, mask):
    """``cam_inside_ratio`` chia cho tỉ lệ diện tích ``mask`` trong ảnh.

    Vùng đậm chỉ chiếm khoảng 8% ảnh 224 x 224, nên một bản đồ nhiệt rải đều cũng cho
    ``cam_inside_ratio`` khoảng 0,08. ``cam_lift`` > 1: mạng tập trung vào vùng đậm nhiều hơn
    mức ngẫu nhiên; ≈ 1: không hơn ngẫu nhiên; < 1: mạng nhìn chỗ khác (nền, viền ảnh).
    """
    mask = np.asarray(mask) > 0
    area = float(mask.mean())
    return cam_inside_ratio(cam, mask) / area if area > 0 else float("nan")
