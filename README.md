# 基于预训练模型的时尚图像服装检测与解析演示系统

> 《时尚智能：理论、技术及应用》课程论文配套代码
>
> 输入一张时尚街拍 / 秀场图，输出叠加了**人体与配饰检测框**、**人体语义掩码**、**近似服装区域**的可视化结果。

---

## 1. 项目简介

本系统面向"时尚图像理解"这一任务，用两个在 COCO / VOC 上预训练好的通用模型级联，构成一个零训练成本的演示原型：

| 分支 | 模型 | 作用 | 输出 |
| --- | --- | --- | --- |
| 检测分支 | `fasterrcnn_resnet50_fpn`（COCO_V1 权重） | 定位图中的人体与带品类的手部配饰 | 边界框 + 类别 + 置信度 |
| 解析分支 | `deeplabv3_resnet50`（COCO_WITH_VOC_LABELS_V1 权重） | 像素级前景分离 | 21 类语义掩码，仅取 `person` |
| 融合 | 自写后处理 | 按个体推导上装 / 下装区域并着色 | 检测 + 掩码叠加图、2×2 对比图、CSV 汇总 |

设计要点：**不改网络结构、不做微调**，全部能力来自预训练权重与后处理逻辑，因此可以在一台没有 GPU 的普通笔记本上 3–5 秒跑完一张图，便于课程演示与复现。

---

## 2. 环境要求

- Python ≥ 3.9（本项目在 Python 3.13.16 + Windows 11 上验证通过）
- 仅 CPU 即可运行，无需 CUDA
- 首次运行会自动下载约 320 MB 的预训练权重（Faster R-CNN 159.7 MB + DeepLabV3 160.5 MB），缓存在 `~/.cache/torch/hub/checkpoints`

安装依赖：

```bash
pip install -r requirements.txt
```

已验证版本：`torch 2.15.0+cpu`、`torchvision 0.29.2+cpu`、`pillow 13.0.0`、`numpy 2.5.5`。

> **注意**：题目文档中写的 `pretrained=True` 在 torchvision ≥ 0.15 已被移除，本项目改用 `weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1` / `weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1` 的写法。若直接复制旧教程代码会报 `TypeError: __init__() got an unexpected keyword argument 'pretrained'`。

### 权重下载失败的排查

若出现 `ssl.SSLCertVerificationError: CERTIFICATE_VERIFY_FAILED`（常见于开启了 HTTPS 代理或企业证书的环境），torchvision 自带的下载器会失败。此时手动把两个权重文件放到缓存目录即可，文件名必须完全一致：

```
~/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth
~/.cache/torch/hub/checkpoints/deeplabv3_resnet50_coco-cd0a2569.pth
```

下载地址分别为 `https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth` 和 `https://download.pytorch.org/models/deeplabv3_resnet50_coco-cd0a2569.pth`。

---

## 3. 使用步骤

```bash
# 1) 单张图
python main.py --input examples/02_coat_tote.jpg --output results

# 2) 批量（传入目录，处理其中所有 jpg/png）
python main.py --input examples --output results

# 3) 调整参数
python main.py --input examples --output results --threshold 0.5 --max-size 1000
```

### 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | `examples` | 单张图片路径，或图片目录 |
| `--output` | `results` | 结果输出目录，不存在会自动创建 |
| `--threshold` | `0.5` | 检测置信度阈值，低于此值的框被丢弃 |
| `--max-size` | `1000` | 输入长边缩放尺寸；越小越快，越小小目标越易漏检 |

### 输出文件

对每张输入图，`results/` 下会生成 5 个文件 + 1 张汇总图：

| 文件 | 内容 |
| --- | --- |
| `<name>_det.jpg` | 只有检测框与标签 |
| `<name>_seg.jpg` | 只有语义掩码彩色叠加 |
| `<name>_parse.jpg` | 只有近似服装区域（上装/下装双色） |
| `<name>_fused.jpg` | 检测框 + 掩码融合的最终结果 |
| `<name>_panel.png` | 2×2 对比图：原图 / 检测 / 解析 / 融合，论文与 PPT 直接可用 |
| `summary.csv` | 所有图片的框数、类别与置信度、掩码像素数、耗时 |

`summary.csv` 字段：`image, boxes, detections, mask_pixels, seconds`。

---

## 4. 实验结果

测试环境：CPU（无 GPU），长边缩放 1000，置信度阈值 0.5。

| 图片 | 尺寸 | 检测结果 | 框数 | 掩码像素 | 耗时 |
| --- | --- | --- | --- | --- | --- |
| 01_street_full | 667×1000 | person 0.998 / handbag 0.983 / handbag 0.739 / suitcase 0.666 | 4 | 83 052 | 3.57 s |
| 02_coat_tote | 854×1280 | person 0.999 / handbag 0.893 | 2 | 137 429 | 3.49 s |
| 03_runway_black | 600×900 | person 0.999 / 0.968 / 0.955 | 3 | 233 924 | 3.54 s |
| 04_runway_half | 2184×1456 | person 1.000 / handbag 0.604 | 2 | 170 855 | 3.69 s |
| 05_runway_street | 408×612 | person 0.999 / 0.552 / tie 0.535 | 3 | 60 368 | 3.95 s |
| 06_group | 485×793 | person 0.998 / 0.998 / 0.997 / 0.632 | 4 | 227 942 | 4.56 s |

平均单张 3.8 s；人体类置信度普遍 ≥ 0.95，说明预训练模型对"人"这一类的先验极强。

多检出的 `suitcase` 实为站台上的金属垃圾箱，属 COCO 类内语义漂移的典型误检，已在论文"不足"一节分析。

---

## 5. 关键实现说明

### 5.1 为什么用 `weights.transforms()` 而不是 Resize + CenterCrop

课程 PPT 第 3 章的计算案例用 `Resize(256) + CenterCrop(224)` 做分割预处理。CenterCrop 会以画面中心为基准裁出方形区域，对竖版全身街拍会直接裁掉模特的下半身，且破坏长宽比，掩码与人体错位。本项目改用各模型自带的 `weights.transforms()`，它做的是长边缩放 + 保持比例的填充/缩放，整幅图像的信息得以保留。

### 5.2 重复框抑制：改用"包含度"判据

标准的 NMS 对**嵌套框**几乎无效——一个人体内的子区域框与整体框 IoU 常小于 0.5，NMS 不会抑制。本项目对人类别单独做一层后处理：若框 A 的 85% 以上面积落在框 B 内且 A 置信度更低，则删除 A。该规则把 03 图从 5 框降到 3 框、06 图从 5 框降到 4 框。

### 5.3 服装区域：按个体框纵向比例推导

直接把颜色作用在整幅 `person` 掩码上，会在多人场景形成横贯全图的色带。正确做法是**逐个人体框**按纵向比例切分——上装取框高的 0.14–0.52，下装取 0.48–0.90，再与掩码求交。这样每个颜色块都与具体个体对齐。

### 5.4 标签字体

`torchvision.utils.draw_bounding_boxes` 的 `font_size` 参数只有在同时传入 `font` 时才生效，否则回退到 PIL 默认位图字体，标签会小到看不清。代码中显式加载系统字体（Windows 用 `simhei.ttf`，缺失时回退默认）并同时传 `font_size`。

---

## 6. 已知局限

这些局限是**方法论层面**的，不是调参能解决的，也是本课程论文的核心讨论点：

1. **只能给区域，不能给品类**。COCO 80 类中没有"大衣 / 衬衫 / 连衣裙 / 西装"等服装类别，Faster R-CNN 能检出的只有 person、handbag、backpack、tie、umbrella、suitcase 等少数与穿着相关的类。系统能框出"这个人"，却无法说出"她穿的是驼色长大衣"。
2. **DeepLabV3 只有 person 一个可用的前景类**。COCO+VOC 联合权重输出 21 类，其中与服装相关的仅有 person；上装/下装的区别完全依赖几何比例先验，不具备语义判别能力。
3. **分割边界粗**。紧贴身体的手提包、斜挎包常被并入 person 掩码（02 图最明显），导致掩码边缘包住配饰。
4. **遮挡与多人场景不稳**。06 图三人交叠，模型给出 4 个框，其中 0.632 的框为虚检，这是刻意保留的失败案例。
5. **小目标漏检**。长边缩到 1000 后，远处的配饰与鞋履基本丢失。

若要真正实现"服装品类 + 像素级服装部件解析"，需要引入 fashion 领域专用的检测/分割模型（如基于 DeepFashion2 或 ModaNet 训练的网络），这也是后续工作方向。

---

## 7. 目录结构

```
fashion-demo/
├── main.py              # 主程序：检测 + 分割 + 融合可视化
├── requirements.txt     # 依赖
├── README.md
├── .gitignore
├── examples/            # 6 张测试图（街拍 + 秀场 + 多人）
│   ├── 01_street_full.jpg
│   ├── 02_coat_tote.jpg
│   ├── 03_runway_black.jpg
│   ├── 04_runway_half.jpg
│   ├── 05_runway_street.jpg
│   └── 06_group.jpg
└── results/             # 运行后生成（也在仓库中保留了参考结果）
    ├── *_det.jpg / *_seg.jpg / *_parse.jpg / *_fused.jpg
    ├── *_panel.png
    └── summary.csv
```

示例图片来源为公开时尚街拍/秀场图，仅用于课程作业演示。

---

## 8. 参考文献

1. Ren S, He K, Girshick R, et al. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. IEEE TPAMI, 2017, 39(6): 1137–1149.
2. He K, Gkioxari G, Dollár P, et al. Mask R-CNN. ICCV, 2017: 2961–2969.
3. Chen L C, Papandreou G, Kokkinos I, et al. DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs. IEEE TPAMI, 2018, 40(4): 834–848.
4. Lin T Y, Maire M, Belongie S, et al. Microsoft COCO: Common Objects in Context. ECCV, 2014: 740–755.
5. Liu Z, Luo P, Qiu S, et al. DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations. CVPR, 2016: 1096–1104.
6. Jia M, Shi M, Sirotenko M, et al. Fashionpedia: Ontology, Segmentation, and an Attribute Localization Dataset. ECCV, 2020: 316–332.
7. TorchVision maintainers. TorchVision Models and Weights Documentation. https://pytorch.org/vision/stable/models.html
