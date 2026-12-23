"""Test phần mở rộng – backbone, đóng / mở băng, Grad-CAM (B). Số tham số theo PDF mục 11.3."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from cnmc_all.deep import backbones as bb  # noqa: E402
from cnmc_all.deep import explain  # noqa: E402

EXPECTED = {
    ("resnet18", "frozen"): 1_026,
    ("resnet18", "partial"): 8_394_754,
    ("resnet18", "unfrozen"): 11_177_538,
    ("resnet34", "frozen"): 1_026,
    ("resnet34", "partial"): 13_115_394,
    ("resnet34", "unfrozen"): 21_285_698,
    ("resnet50", "frozen"): 4_098,
    ("resnet50", "partial"): 14_968_834,
    ("resnet50", "unfrozen"): 23_512_130,
}
ORIGINAL_TOTAL = {"resnet18": 11_689_512, "resnet34": 21_797_672, "resnet50": 25_557_032}


@pytest.mark.parametrize("name,strategy", list(EXPECTED))
def test_trainable_parameters_match_pdf(name, strategy):
    model = bb.build_model(name, strategy, pretrained=False)
    _, trainable = bb.count_parameters(model)
    assert trainable == EXPECTED[(name, strategy)]


@pytest.mark.parametrize("name", bb.BACKBONES)
def test_original_total_parameters(name):
    total, _ = bb.count_parameters(bb.build_backbone(name, pretrained=False))
    assert total == ORIGINAL_TOTAL[name]


def test_invalid_names():
    with pytest.raises(ValueError):
        bb.build_backbone("resnet101", pretrained=False)
    with pytest.raises(ValueError):
        bb.apply_strategy(bb.build_backbone("resnet18", pretrained=False), "half")


def test_frozen_batchnorm_stays_in_eval_mode():
    model = bb.build_model("resnet18", "frozen", pretrained=False)
    bb.set_train_mode(model, "frozen")
    assert model.fc.training and not model.bn1.training and not model.layer4[0].bn1.training
    before = model.bn1.running_mean.clone()
    model(torch.randn(4, 3, 64, 64))
    assert torch.equal(before, model.bn1.running_mean)  # BatchNorm không cập nhật

    bb.set_train_mode(model, "partial")
    assert model.layer4[0].bn1.training and not model.layer3[0].bn1.training
    bb.set_train_mode(model, "unfrozen")
    assert model.bn1.training


def test_param_groups_two_learning_rates():
    model = bb.build_model("resnet18", "unfrozen", pretrained=False)
    groups = bb.param_groups(model)
    assert [g["name"] for g in groups] == ["backbone", "head"]
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    n = sum(p.numel() for g in groups for p in g["params"])
    assert n == EXPECTED[("resnet18", "unfrozen")]
    frozen = bb.build_model("resnet18", "frozen", pretrained=False)
    assert [g["name"] for g in bb.param_groups(frozen)] == ["head"]
    torch.optim.AdamW(groups)  # tạo được optimizer


def test_grad_cam_shape_and_range():
    model = bb.build_model("resnet18", "frozen", pretrained=False).eval()
    cam, probs = explain.grad_cam(model, torch.randn(3, 224, 224))
    assert cam.shape == (224, 224)
    assert cam.min() >= 0 and cam.max() <= 1
    assert probs.shape == (2,) and abs(probs.sum() - 1) < 1e-5
    assert not model.training  # đã trả lại chế độ cũ (eval)


def test_grad_cam_keeps_partial_train_modes_and_no_grad_left():
    torch.manual_seed(0)
    model = bb.build_model("resnet18", "partial", pretrained=False)
    # Trọng số ngẫu nhiên có thể cho Σ α_k A_k < 0 ở mọi điểm, ReLU ra toàn 0 (test chập chờn).
    # Cho trọng số fc dương: α_k = w_ck / 49 > 0 và A_k >= 0 nên CAM chắc chắn > 0 nếu gradient
    # thật sự đi qua layer4.
    with torch.no_grad():
        model.fc.weight.abs_()
    bb.set_train_mode(model, "partial")
    before = {name: m.training for name, m in model.named_modules()}
    cam, _ = explain.grad_cam(model, torch.randn(3, 224, 224))
    assert {name: m.training for name, m in model.named_modules()} == before
    assert all(p.grad is None for p in model.parameters())
    assert cam.max() > 0  # có gradient đi qua layer4 dù phần lớn mạng bị đóng băng


def test_cam_lift():
    mask = np.zeros((224, 224), np.uint8)
    mask[:56] = 1  # 25% ảnh
    assert explain.cam_lift(np.ones((224, 224), np.float32), mask) == pytest.approx(1.0)
    cam = np.zeros((224, 224), np.float32)
    cam[:56] = 1  # toàn bộ nhiệt nằm trong mask
    assert explain.cam_lift(cam, mask) == pytest.approx(4.0)
