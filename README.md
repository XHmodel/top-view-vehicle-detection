# 高空俯拍极端小目标检测系统

## ✨ 项目核心亮点
1.  **解决极端难题**：针对200-300米高空俯拍、目标仅25×24像素的极端小目标场景，实现了稳定检测
2.  **完整技术闭环**：系统性验证了MOG2/YOLO/CNN/ConvLSTM 4种方案的失效边界，用实验数据证明了深度学习在此场景的不可行性
3.  **工业级落地**：最终采用KNN+光流方案，实现噪点100%过滤，直行/转弯车辆检出率接近100%，可在CPU上实时运行

### 探索历程：在最终方案之前的尝试与验证

本项目的最终方案（KNN + 光流方向一致性过滤）并非一步到位，而是在多个方向上进行了系统性探索后得出的最优解。以下是完整的技术选型历程，每一步失败都为最终方案提供了关键线索。


## 1. MOG2 混合高斯背景建模

**思路**：使用OpenCV内置的MOG2背景减除器，对高空俯拍视频进行前后景分割。

**失败现象**：
- 相机高空微抖、光影变化时，大面积噪点涌现
- 视频开头有渐明转场效果，MOG2将其误判为运动状态，产生海量噪点
- 视频结尾渐暗转场同理，噪点同样无法控制

**失败原因**：MOG2对光照变化和相机抖动极度敏感，在此极端场景下，噪点数量远超真实目标，完全无法通过后续逻辑过滤。

**证据**：`experiment_evidence/MOG2/detection_result.png`
![detection_result.png](docs/experiment_evidence/MOG2/detection_result.png)

**结论**：简易背景建模方案无法应对高空场景的环境噪声，需要更强的抗干扰能力。


## 2. YOLOv11 目标检测

**思路**：刚接触深度学习，尝试用当时最先进的YOLOv11直接检测高空车辆。

**实验过程**：
- 手动标注50张图像，共计2438个车辆目标（见 `experiment_evidence/YOLO/label.jpg`, `experiment_evidence/YOLO/label2.jpg`, `experiment_evidence/YOLO/label_result.jpg`）
- ![label.jpg](docs/experiment_evidence/YOLO/label.jpg)
- ![label2.jpg](docs/experiment_evidence/YOLO/label2.jpg)
- ![label_result.jpg](docs/experiment_evidence/YOLO/label_result.jpg)
- 按YOLO标准整理数据集，划分训练集40张、验证集10张（见 `experiment_evidence/YOLO/coor_point.jpg`）
- ![coor_point.jpg](docs/experiment_evidence/YOLO/coor_point.jpg)

**训练结果**（见 `experiment_evidence/YOLO/training.jpg`, `experiment_evidence/YOLO/train_result.jpg`）：
- Precision = 0, Recall = 0, mAP = 0
- 第19轮后触发早停，连续20轮无任何改善
- 训练曲线完全平坦——模型什么都没学到
- ![training.jpg](docs/experiment_evidence/YOLO/training.jpg)
- ![train_result.jpg](docs/experiment_evidence/YOLO/train_result.jpg)
**测试结果**（见 `experiment_evidence/YOLO/test_result.jpg`, `experiment_evidence/YOLO/detection_result.jpg`）：
- 输出 `(no detections)`，画面完好但全程无任何检测框
- ![detection_result.jpg](docs/experiment_evidence/YOLO/detection_result.jpg)
- ![test_result.jpg](docs/experiment_evidence/YOLO/test_result.jpg)
- **失效分析**（见 `experiment_evidence/YOLO/car_size.jpg`, `experiment_evidence/YOLO/img_size.jpg`）：
- 对标注框进行像素级统计：所有车辆的平均尺寸仅 **24.98 × 23.87 像素**
- YOLOv11经过8次下采样后，特征图上的目标尺寸 < 3×3 像素
- **目标在特征图上被物理压缩为噪点，无法被检测头捕获**

**证据汇总**：

| 证据文件 | 内容 |
|---|---|
| `experiment_evidence/YOLO/label.jpg`, `experiment_evidence/YOLO/label2.jpg`, `experiment_evidence/YOLO/label_result.jpg` | 手工标注过程与结果 |
| `experiment_evidence/YOLO/coor_point.jpg` | 标注坐标转换记录 |
| `experiment_evidence/YOLO/training.jpg`, `experiment_evidence/YOLO/train_result.jpg` | 训练过程与最终指标（全零） |
| `experiment_evidence/YOLO/test_result.jpg`, `experiment_evidence/YOLO/detection_result.jpg` | 测试输出（No detections） |
| `experiment_evidence/YOLO/car_size.jpg`, `experiment_evidence/YOLO/img_size.jpg` | 目标尺寸统计分析 |

**结论**：基于CNN下采样的检测框架，在此极端小目标场景下本质不可行。这不是调参问题，是物理层面的限制。


## 3. 自建CNN二分类器

**思路**：既然YOLO因为下采样导致目标消失，那就绕过检测框架，自己搭建一个没有强下采样的CNN，直接对裁剪出的图像块进行二分类（car vs background）。

**实验过程**：
1. 利用YOLO标注阶段生成的坐标文件，从原图中裁剪出车辆patch作为正样本
2. 对非车区域进行标注，裁剪出背景patch作为负样本
3. 分两阶段训练：
   - **CNN定制1.0**：先喂车辆patch，让模型学习“什么是车”（见 `experiment_evidence/CNN/model1_train.jpg`）
   - ![model1_train.jpg](docs/experiment_evidence/CNN/model1_train.jpg)
   - **CNN定制2.0**：在第一版权重基础上，继续喂背景patch，学习“什么不是车”（见 `experiment_evidence/CNN/model2_train.png`）
   - ![model2_train.png](docs/experiment_evidence/CNN/model2_train.png)
**训练表现**：
- 训练集和验证集Loss均正常下降
- 从训练指标看，模型收敛得很好

**部署失败现象**（见 `experiment_evidence/CNN/detection_result_1.jpg`, `experiment_evidence/CNN/detection_result_2.jpg`, `experiment_evidence/CNN/detection_result_3.jpg`）：
- **置信度调低时**：整屏误检，几乎每个滑动窗口都被判定为“car”
- ![detection_result_2.jpg](docs/experiment_evidence/CNN/detection_result_2.jpg)
- **置信度调高时**：完全检测不到任何车辆，输出全空
- ![detection_result_1.jpg](docs/experiment_evidence/CNN/detection_result_1.jpg)
- **不存在任何中间阈值**可以让模型正常工作
- ![detection_result_3.jpg](docs/experiment_evidence/CNN/detection_result_3.jpg)
**根本原因分析**：
高空俯拍场景下，车辆仅为纯色马赛克块（白车=白块，黑车=黑块，红车=红块），几乎没有任何可区分的纹理特征。背景中同样存在大量类似颜色块（路面、楼顶、水塔等）。CNN在像素级外观上找不到“车”与“非车”的可分边界，学到的特征空间在这个场景下完全无法泛化。

**证据汇总**：

| 证据文件 | 内容 |
|---|---|
| `experiment_evidence/CNN/model1_train.jpg` | CNN 1.0 训练日志（纯车训练） |
| `experiment_evidence/CNN/model2_train.png` | CNN 2.0 训练日志（加入背景微调） |
| `experiment_evidence/CNN/detection_result_1.jpg` | 置信度低时：满屏误检 |
| `experiment_evidence/CNN/detection_result_2.jpg` | 置信度高时：完全无检测 |
| `experiment_evidence/CNN/detection_result_3.jpg` | 检测效果截图 |

**结论**：此场景下，基于外观特征的学习从根本上不可行。车辆和背景在像素级外观上不具有可分性——不是模型结构或训练技巧的问题，是信息层面的瓶颈。


## 4. ConvLSTM 时序背景建模

**思路**：既然静态视觉任务（检测、分类）全部失败，转向动态视觉任务。ConvLSTM是深度学习版的时序背景建模，理论上比MOG2更抗噪——这正是我需要的。

**训练数据问题**：
- ConvLSTM需要纯静止背景帧来学习“什么是背景”
- 但原始视频从第一帧起就有车辆在运动，不存在纯静止的背景区间
- **创新尝试**：用手机录屏+暂停/播放视频的方式，人为制造了7秒的静止时序帧作为训练素材

**为什么失败**：
1. **数据质量**：录屏再保存压缩后，那7秒“静止”帧并非完全静态，存在编码噪声
2. **数据不完整**：只截取了前7秒静止帧喂给模型，未让模型看到完整视频流
3. **任务设计错误**（AI生成的初始训练代码存在缺陷）：模型最初是单帧输入→单帧输出，学习目标是“复制输入”，即**恒等映射**，而非“预测背景”。模型没有学到任何背景建模能力

**优化尝试**：
1. 将单帧训练改为连续10帧为一个单元打包训练（已完成，见优化后的 `experiment_evidence/convLSTM/train_result.jpg`）
2. 计划用“复制300+张首帧画面”替代录屏，制造真正的静止时序帧（未完成，因后续KNN已成功收尾）

**训练与测试结果**：
- 训练Loss从0.028平稳下降到0.0017，收敛正常（见 `experiment_evidence/convLSTM/train_result.jpg`）
- ![train_result.jpg](docs/experiment_evidence/convLSTM/train_result.jpg)
- 但测试输出的mask全白无效，完全没有学到前景分割能力（见 `experiment_evidence/convLSTM/detection_result.jpg`）
- ![detection_result.jpg](docs/experiment_evidence/convLSTM/detection_result.jpg)
**证据汇总**：

| 证据文件 | 内容 |
|---|---|
| `experiment_evidence/convLSTM/train_result.jpg` | 训练Loss曲线：正常收敛 |
| `experiment_evidence/convLSTM/detection_result.jpg` | 效果截图：mask全白，无分割能力 |

**结论**：训练能收敛但输出完全不可用，证明任务设计方向存在根本问题。在数据生成和正确训练策略进一步探索之前，KNN方案已成功收尾，此方向暂时搁置。未来可继续验证“复制静止帧”作为训练数据的可行性。


## 5. KNN + 统计过滤 + 光流方向一致性（最终方案）

在所有深度学习方法均被验证不可行后，回归问题本质：

**高空场景下，唯一可靠的特征是“运动本身”。**

| 环节 | 方法 | 作用 |
|---|---|---|
| 前景分割 | KNN背景减除 | 提取运动前景像素 |
| 一级过滤 | 基于统计的面积/宽高比过滤 | 剔除绝对噪点 |
| 二级过滤 | 光流方向一致性分析 | 剔除相机抖动、树叶等无序运动噪点 |
| 转弯赦免 | 平均速度阈值 | 保留方向散乱但速度足够的转弯车辆 |

**效果**：
- 噪点完全清零，所有静态和非运动噪点均被彻底过滤
- 直行、转弯车辆均稳定检出
- 漏检车辆均为慢速/缓行车，属于后续超速判定的自然过滤对象

**证据**：

| 证据文件 | 内容 |
|---|---|
| `experiment_evidence/KNN/detection_result_1.png` | 直行车辆检测效果 |
| `experiment_evidence/KNN/detection_result_2.png` | 转弯/多车场景检测效果 |
![detection_result_1.png](docs/experiment_evidence/KNN/detection_result_1.png)
![detection_result_2.png](docs/experiment_evidence/KNN/detection_result_2.png)
**结论**：该方案完整实现了极端高空场景下的运动车辆前景分割，所有过滤参数均可从统计数据推导，具备完整的可解释性和可复现性。方案代码见 `src/` 目录，参数调优流程见 `README.md`。


## 总结：技术选型收敛路径

MOG2 → 抗噪能力弱，直接淘汰

↓

YOLOv11 → 目标物理消失（下采样），方向性失败

↓

自建CNN → 外观特征不可分（马赛克），方向性失败

↓

ConvLSTM → 任务设计错误（恒等映射），方向性失败

↓

KNN + 光流 → 回归运动本质，成功 ✓


**每一次失败都为最终方案提供了关键约束条件：**
- MOG2 → 需要抗噪声
- YOLO → 不能依赖下采样
- CNN → 不能依赖外观特征
- ConvLSTM → 不能依赖深度时序学习

**逐一排除后，唯一剩下的解：传统CV + 运动分析。**

## 许可证
本项目基于MIT许可证开源。