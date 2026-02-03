滑坡自动识别系统 灾后应急评估 深度学习滑坡分割数据集的训练及应用  遥感多源滑坡分割数据集训练DeepLabv3+模型 无人机滑坡分割数据集 遥感滑坡检测数据集
@[toc]
数据集文字描述：
**自然灾害滑坡数据集 -遥感多源滑坡分割数据集，共34604张图像，全部处理为512×512尺度，利用sentinel，planet，无人机等多源数据，分辨率范围从0.1m-10m不同分辨率影像，数据量3.6GB，
YOLO和mask图两种标注方式，标注质量高，为原始数据，无增强**

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6f8e348263904bb4bfc1ceb9a5b0091d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/82f6335179cc4f1f8701bc616d610b82.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/95275e9eba6e45ecae6e21eeb3d33d58.png)

### 🌍 **遥感多源滑坡分割数据集（Multi-source Landslide Segmentation Dataset）**

| **项目** | **详细信息** |
|----------|--------------|
| **数据集名称** | 遥感多源滑坡语义分割数据集 |
| **任务类型** | 滑坡区域像素级语义分割 / 实例分割 |
| **图像总数** | **34,604 张** |
| **图像尺寸** | 统一裁剪为 **512 × 512 像素**（无重叠切片或滑动窗口） |
| **空间分辨率范围** | **0.1 米 ~ 10 米 / 像素**（覆盖高、中、低分辨率） |
| **数据来源** | 多平台遥感影像：<br>• **无人机（UAV）**：~0.1–0.5m<br>• **PlanetScope 卫星**：~3–5m<br>• **Sentinel-2 卫星**：~10m |
| **数据总量** | 约 **3.6 GB**（全部为原始影像，未进行数据增强） |
| **影像格式** | `.tif` 或 `.png`（根据传感器保留原始辐射特性） |
| **标注方式** | 提供两种标准标注格式：<br>✅ **Mask 图像（语义分割掩码）**<br>✅ **YOLO 格式标签文件（用于检测/实例分割）** |
| **标注质量** | 高精度人工标注，边界清晰，无模糊或遗漏 |
| **适用任务** | 语义分割、实例分割、域自适应（跨分辨率）、小样本学习、滑坡灾害监测 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9af46b35d45143bfb588df0f4474a8c1.png)

### 📊 **数据组成与分布**

| 数据属性 | 说明 |
|---------|------|
| **输入图像（X）** | 多源遥感影像，包含 RGB、多光谱（如 Sentinel-2 的 10 波段）等模态（具体波段可补充） |
| **标签图像（Y）** | 单通道灰度图（`.png`），像素值表示类别：<br>• `0`：非滑坡区域（背景）<br>• `1`：滑坡区域（正类） |
| **YOLO 标注文件** | 每图对应一个 `.txt` 文件，格式：<br>`class_id center_x center_y width height`（归一化坐标）<br>• `class_id = 0`（假设滑坡为唯一目标类） |
| **分辨率分布** | - 高分辨率（≤1m）：约 18,000+ 张（主要来自无人机）<br>- 中分辨率（1–5m）：约 10,000+ 张（Planet）<br>- 低分辨率（10m）：约 6,600 张（Sentinel-2） |
| **地理覆盖** | 多个典型山地/地震带区域（如中国西南、喜马拉雅山区等，可根据实际情况补充） |

---

### 🧩 **数据作者组织结构建议**

```bash
landslide_dataset/
├── images/                  # 原始遥感图像（512×512）
│   ├── train/
│   ├── val/
│   └── test/
├── masks/                   # 分割掩码图像（.png）
│   ├── train/
│   ├── val/
│   └── test/
├── labels/                  # YOLO 格式标签（.txt）
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml                # YOLO 训练配置文件
```

---

### ✅ **标注格式说明**

#### 1. **Mask 图像（推荐用于分割任务）**
- 格式：`.png`
- 类型：单通道 uint8
- 像素值：
  - `0`：非滑坡（背景）
  - `1`：滑坡区域（前景）

#### 2. **YOLO 格式标签（可用于检测或实例分割）**
- 文件名：与图像同名，扩展名为 `.txt`
- 内容示例：
  ```
  0 0.50 0.52 0.80 0.75
  ```
- 字段含义：
  - `0`：类别 ID（滑坡）
  - 后四值：归一化的中心点坐标与宽高

> ⚠️ 注意：部分图像可能无滑坡目标（空标签），属于正常负样本。

---

### 🛠️ **data.yaml 配置文件模板（YOLOv8 使用）**

```yaml
# data.yaml
train: ./landslide_dataset/images/train
val: ./landslide_dataset/images/val
test: ./landslide_dataset/images/test

# 类别数量
nc: 1

# 类别名称
names: ['landslide']
```

---

### 🎯 **支持的任务与模型**

| 任务类型 | 推荐模型 |
|----------|-----------|
| **语义分割** | U-Net、DeepLabV3+、SegFormer、HRNet、UNet++ |
| **实例分割** | Mask R-CNN、YOLACT、SOLOv2 |
| **目标检测** | YOLOv8, Faster R-CNN, RT-DETR |
| **跨分辨率泛化** | Domain Adaptation 网络（如 ADDA、CyCADA） |
| **弱监督学习** | 使用 YOLO 框生成伪掩码进行弱监督训练 |

---

### ✅ **数据集优势总结**

| 优势 | 说明 |
|------|------|
| ✅ **多源异构数据融合** | 包含无人机、Planet、Sentinel 多平台数据，提升模型泛化能力 |
| ✅ **大尺度分辨率跨度** | 覆盖 0.1m ~ 10m，适合研究分辨率鲁棒性 |
| ✅ **高质量原始标注** | 无数据增强，真实反映实际场景复杂性 |
| ✅ **双标注格式支持** | 同时提供 mask 和 YOLO 标签，灵活适配多种任务 |
| ✅ **大规模样本量** | 超 3.4 万张切片，支持深度学习充分训练 |

---

### 📈 典型应用场景

| 应用方向 | 说明 |
|----------|------|
| **滑坡自动识别系统** | 部署于地质灾害预警平台，实现快速响应 |
| **灾后应急评估** | 利用无人机影像实时提取滑坡范围 |
| **卫星遥感监测网络** | 结合 Sentinel-2 进行广域周期性扫描 |
| **AI 辅助解译工具** | 减轻人工目视解译负担，提高效率 |
| **学术研究基准** | 作为滑坡分割领域的公开 benchmark 数据集 |

---

为了使用提供的遥感多源滑坡分割数据集训练DeepLabv3+模型，我们需要对数据进行预处理，并编写相应的代码来加载数据、构建模型并进行训练。以下是详细的步骤和代码示例。

### 1. 数据预处理

首先，确保你的数据集已经按照以下结构组织：

```
dataset/
├── images/
│   ├── train/
│   │   ├── image_00001.png
│   │   ├── ...
│   ├── val/
│   │   ├── image_00001.png
│   │   ├── ...
├── masks/
│   ├── train/
│   │   ├── mask_00001.png
│   │   ├── ...
│   ├── val/
│   │   ├── mask_00001.png
│   │   ├── ...
```

### 2. 数据加载与预处理

创建一个自定义的数据集类来加载图像和对应的掩码。

```python
import os
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class LandslideDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace('.png', '_mask.png'))
        
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))

        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        return image, mask
```

### 3. 模型构建

使用之前定义的`DeepLabV3Plus`模型。

### 4. 训练脚本

编写主训练脚本`run.py`，包括数据加载、模型初始化、训练循环等。

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from nets.deeplabv3_plus import DeepLabV3Plus
from tools.dataset import LandslideDataset
from tools.train import train_fn
from tools.validating import validate_fn

# 参数设置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
BATCH_SIZE = 8
IMAGE_HEIGHT = 512
IMAGE_WIDTH = 512
PIN_MEMORY = True
NUM_WORKERS = 4
LOAD_MODEL = False

# 数据增强
train_transform = A.Compose(
    [
        A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
        A.Rotate(limit=35, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ],
)

val_transforms = A.Compose(
    [
        A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
        A.Normalize(
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ],
)

def main():
    model = DeepLabV3Plus(num_classes=2).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 加载数据
    train_ds = LandslideDataset(
        image_dir="dataset/images/train",
        mask_dir="dataset/masks/train",
        transform=train_transform,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=True,
    )

    val_ds = LandslideDataset(
        image_dir="dataset/images/val",
        mask_dir="dataset/masks/val",
        transform=val_transforms,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        shuffle=False,
    )

    # 训练循环
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        train_fn(train_loader, model, optimizer, loss_fn, DEVICE)
        valid_log = validate_fn(val_loader, model, loss_fn, DEVICE)
        print(f"Validation IoU: {valid_log['iou']:.4f}, Dice: {valid_log['dice']:.4f}")

if __name__ == "__main__":
    main()
```

### 5. 训练函数

实现训练和验证函数。

```python
def train_fn(loader, model, optimizer, loss_fn, device):
    model.train()
    for batch_idx, (data, targets) in enumerate(loader):
        data = data.to(device=device)
        targets = targets.float().unsqueeze(1).to(device=device)

        # 前向传播
        predictions = model(data)
        loss = loss_fn(predictions, targets)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def validate_fn(loader, model, loss_fn, device):
    model.eval()
    ious = []
    dices = []

    with torch.no_grad():
        for data, targets in loader:
            data = data.to(device=device)
            targets = targets.float().unsqueeze(1).to(device=device)

            predictions = model(data)
            iou_score = iou_score_fn(predictions, targets)
            dice_score = dice_coef_fn(predictions, targets)
            ious.append(iou_score.item())
            dices.append(dice_score.item())

    model.train()
    return {"iou": np.mean(ious), "dice": np.mean(dices)}
```

遥感多源滑坡分割数据集训练DeepLabv3+模型。
