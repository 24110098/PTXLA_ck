import sys
sys.path.insert(0, r"D:\DO_AN_PTXLA\PTXLA_ck\cnmc-all-classification\src")
from cnmc_all.data import list_images, count_table, read_rgb
from cnmc_all import eda, preprocessing as pp
import cv2, matplotlib.pyplot as plt

TRAIN = r"D:\DO_AN_PTXLA\PTXLA_ck\cnmc-all-classification\data\C-NMC_training_data"

df = list_images(TRAIN)
print(len(df))                                    # phải ra 10661
print(count_table(df))
p = df[df.path.str.contains("UID_H13_10_1_hem")].path.iloc[0]
print(eda.image_info(p))                          # background_ratio ≈ 0.894, gray_mean ≈ 46

denoised, gray, stretched, mask = pp.preprocess(cv2.imread(p))
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].imshow(read_rgb(p)); ax[0].set_title("Gốc")
ax[1].imshow(gray, cmap="gray"); ax[1].set_title("Xám")
ax[2].imshow(stretched, cmap="gray"); ax[2].set_title("Kéo giãn 1–99%")
print(pp.psnr_table(df.path.sample(30, random_state=42)))
plt.show()