import cv2
import numpy as np

# ==================== 配置 ====================
video_path = r"../data/parking_video.mp4"
cap = cv2.VideoCapture(video_path)

backSub = cv2.createBackgroundSubtractorKNN(history=200, dist2Threshold=400.0, detectShadows=False)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
kernel_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# 面积/宽高比过滤参数（终极“放水”版，只过滤绝对物理噪点）
MIN_AREA = 15            # 继续降低：放过更小碎片（车辆远光点）
MAX_AREA = 500           # 保持：偶尔连成片的车辆
MIN_WIDTH = 3            # 继续降低：放过极窄的车身切片
MAX_WIDTH = 60           # 保持
MIN_HEIGHT = 3           # 继续降低：放过极扁的车身切片
MAX_HEIGHT = 60          # 保持
ASPECT_RATIO_MIN = 0.05  # 大幅降低：放过几乎是一条竖线的轮廓
ASPECT_RATIO_MAX = 20.0  # 大幅提高：放过几乎是一条横线的轮廓 (宽20高1=20.0)

FLOW_MIN_SPEED = 2.0
FLOW_DIR_CONSISTENCY = 0.8

FLOW_MIN_AVG_SPEED = 3

# 修复：改为1，让每一帧都计算光流，消除闪烁
FLOW_FRAME_INTERVAL = 1

prev_gray = None
frame_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.rotate(frame, cv2.ROTATE_180)
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    fgmask = backSub.apply(gray)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, kernel)
    fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel_big)

    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    final_rects = []
    do_flow = (prev_gray is not None) and (frame_counter % FLOW_FRAME_INTERVAL == 0)

    candidate_rects = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < MIN_WIDTH or w > MAX_WIDTH or h < MIN_HEIGHT or h > MAX_HEIGHT:
            continue
        aspect = w / h if h != 0 else 0
        if aspect < ASPECT_RATIO_MIN or aspect > ASPECT_RATIO_MAX:
            continue
        candidate_rects.append((x, y, w, h))

    if do_flow and candidate_rects:
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                            pyr_scale=0.5, levels=3, winsize=15,
                                            iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
        for (x, y, w, h) in candidate_rects:
            roi_flow = flow[y:y+h, x:x+w]
            if roi_flow.shape[0] == 0 or roi_flow.shape[1] == 0:
                continue
            mag, ang = cv2.cartToPolar(roi_flow[..., 0], roi_flow[..., 1])
            valid_mask = mag > FLOW_MIN_SPEED
            if np.count_nonzero(valid_mask) < 5:
                continue
            valid_ang = ang[valid_mask]
            sin_sum = np.sum(np.sin(valid_ang))
            cos_sum = np.sum(np.cos(valid_ang))
            n = valid_ang.size
            if n == 0:
                continue
            mean_angle = np.arctan2(sin_sum/n, cos_sum/n)
            diff = np.abs(valid_ang - mean_angle)
            diff = np.minimum(diff, 2*np.pi - diff)
            angle_std = np.std(diff)
            # 计算有效运动点的平均速度
            avg_speed = np.mean(mag[valid_mask])

            # 通过条件A：方向一致性高（直行车辆）
            if angle_std < FLOW_DIR_CONSISTENCY:
                final_rects.append((x, y, w, h))
            # 通过条件B：方向不一致但平均速度大（转弯车辆）
            elif avg_speed > FLOW_MIN_AVG_SPEED:  # 阈值可调，单位：像素/帧
                final_rects.append((x, y, w, h))
    else:
        final_rects = candidate_rects

    prev_gray = gray.copy()
    frame_counter += 1

    filtered_mask = np.zeros_like(fgmask)
    for (x, y, w, h) in final_rects:
        cv2.rectangle(filtered_mask, (x, y), (x+w, y+h), 255, -1)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(frame, "Vehicle", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

    filtered_mask_3ch = cv2.cvtColor(filtered_mask, cv2.COLOR_GRAY2BGR)
    display = np.hstack([frame, filtered_mask_3ch])
    cv2.putText(display, "Original + Detection", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(display, "Filtered Mask (Area+Flow)", (frame.shape[1]+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow('KNN + Flow Consistency', display)

    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        timestamp = cv2.getTickCount()
        cv2.imwrite(f"result_{timestamp}.png", display)
        print("截图已保存")

cap.release()
cv2.destroyAllWindows()