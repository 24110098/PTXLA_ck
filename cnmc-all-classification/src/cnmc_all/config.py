"""Cấu hình chung (BẢN ĐỀ XUẤT – nếu nhóm đã có config.py thì giữ bản của nhóm)."""

# 3 fold huấn luyện của C-NMC 2019 (tên thư mục con trong C-NMC_training_data)
FOLDS = ["fold_0", "fold_1", "fold_2"]

# tên thư mục lớp -> nhãn số (1 = ALL ung thư, 0 = hem bình thường)
CLASS_LABELS = {"all": 1, "hem": 0}

# đuôi file ảnh được chấp nhận (viết thường)
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png"}

# pixel có kênh màu lớn nhất > ngưỡng này thì coi là tế bào, còn lại là nền đen
BACKGROUND_THRESHOLD = 10

# hạt giống ngẫu nhiên để kết quả lặp lại được
RANDOM_SEED = 42