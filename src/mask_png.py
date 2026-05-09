import cv2
import os

# 配置
video_path = "../data/parking_video.mp4"  # 相对路径，通用
save_dir = "../data/masks"
frame_interval = 1  # 每1帧处理一次（可调整）

# 创建保存目录（自动创建，不存在也不会报错）
os.makedirs(save_dir, exist_ok=True)

# 初始化KNN背景减除器（和main.py保持完全一致的参数）
backSub = cv2.createBackgroundSubtractorKNN(
    history=200,
    dist2Threshold=400.0,
    detectShadows=False
)

# 打开视频
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("错误：无法打开视频文件")
    exit()

# 统计已有mask文件数量，自动续号命名
existing_masks = [f for f in os.listdir(save_dir) if f.endswith(".png")]
save_counter = len(existing_masks)

print("=== KNN Mask 截取工具 ===")
print("按 S 键：保存当前帧的mask到 data/masks/")
print("按 Q 键：退出程序")
print("=========================")

while True:
    ret, frame = cap.read()
    if not ret:
        print("视频播放完毕")
        break

    # 生成mask（和main.py完全一致的处理流程）
    fgMask = backSub.apply(frame)

    # 显示原始帧和mask
    cv2.imshow("Original Video", frame)
    cv2.imshow("KNN Mask", fgMask)

    # 监听键盘事件
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        # 保存mask，自动命名
        save_path = os.path.join(save_dir, f"mask_{save_counter:03d}.png")
        cv2.imwrite(save_path, fgMask)
        print(f"已保存：{save_path}")
        save_counter += 1

# 释放资源
cap.release()
cv2.destroyAllWindows()
print(f"程序退出，共保存了 {save_counter - len(existing_masks)} 张mask")