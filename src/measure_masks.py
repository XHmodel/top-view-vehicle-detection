import cv2
import os
import numpy as np

# 配置：使用相对路径，通用所有环境
mask_dir = "../data/masks"

# 获取目录下所有 mask_*.png 文件
mask_files = [f for f in os.listdir(mask_dir) if f.startswith("mask_") and f.endswith(".png")]

if not mask_files:
    print("❌ 没有找到 mask 图片")
    print("请先运行 src/mask_capture.py，按 S 键保存典型场景的 mask 截图")
    exit()

all_areas = []
all_widths = []
all_heights = []
all_aspects = []

print(f"📊 开始统计 {len(mask_files)} 张 mask 图片的特征分布...")
print("=" * 60)

for mask_file in mask_files:
    img_path = os.path.join(mask_dir, mask_file)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"⚠️  无法读取文件: {mask_file}，跳过")
        continue

    # 二值化（确保只有0和255）
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    print(f"\n📄 {mask_file} 中检测到 {len(contours)} 个轮廓:")
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h != 0 else 0

        print(f"  轮廓 {i + 1:2d}: 面积={area:6.1f} | 宽={w:3d} | 高={h:3d} | 宽高比={aspect:5.2f}")

        all_areas.append(area)
        all_widths.append(w)
        all_heights.append(h)
        all_aspects.append(aspect)

if all_areas:
    print("\n" + "=" * 60)
    print("📈 最终汇总统计（所有轮廓）")
    print("=" * 60)
    print(f"面积:   最小值={min(all_areas):6.1f} | 最大值={max(all_areas):6.1f} | 平均值={np.mean(all_areas):6.1f}")
    print(f"宽度:   最小值={min(all_widths):6d} | 最大值={max(all_widths):6d} | 平均值={np.mean(all_widths):6.1f}")
    print(f"高度:   最小值={min(all_heights):6d} | 最大值={max(all_heights):6d} | 平均值={np.mean(all_heights):6.1f}")
    print(
        f"宽高比: 最小值={min(all_aspects):6.2f} | 最大值={max(all_aspects):6.2f} | 平均值={np.mean(all_aspects):6.2f}")
    print("=" * 60)
    print("\n💡 建议：")
    print("1. 初始过滤参数可以直接使用统计结果的最小值和最大值")
    print("2. 结合实际运行效果，适当放宽或收紧阈值以平衡召回率和准确率")
else:
    print("\n❌ 所有 mask 图片中都没有检测到任何轮廓")