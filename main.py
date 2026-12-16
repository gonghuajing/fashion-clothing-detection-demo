#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时尚图像服装检测与解析演示系统
Fashion Detection & Parsing Demo

流程:
    输入一张时尚图片
      -> Faster R-CNN 检测人物与服饰配件 (person / handbag / backpack / tie ...)
      -> DeepLabV3 语义分割, 取 person 掩码
      -> 由 person 掩码按人体纵向比例推导上装/下装区域 (服装解析近似)
      -> 检测框 + 分割掩码叠加可视化

用法:
    python main.py --input examples --output results
    python main.py --input examples/01_street.jpg --output results --threshold 0.6
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)
from torchvision.transforms.functional import pil_to_tensor, to_pil_image
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 只保留与时尚场景相关的 COCO 类别 (COCO 没有"连衣裙/衬衫"等细粒度服装类)
KEEP_CLASSES = ("person", "handbag", "backpack", "tie", "umbrella", "suitcase")

BOX_COLORS = {
    "person": "red",
    "handbag": "orange",
    "backpack": "yellow",
    "tie": "magenta",
    "umbrella": "cyan",
    "suitcase": "lime",
}

# 服装区域近似: 人体纵向比例 (相对于每个 person 检测框)
# 顶部 0~14% 大致是头/帽, 结尾 90%~100% 是鞋, 都排除在服装区域之外
UPPER_RANGE = (0.14, 0.52)
LOWER_RANGE = (0.48, 0.90)

UPPER_COLOR = (255, 87, 87)    # 上装 - 红
LOWER_COLOR = (64, 196, 176)   # 下装 - 青绿
PERSON_COLOR = (66, 133, 244)  # 人体掩码 - 蓝


# --------------------------------------------------------------------------- #
# 模型加载
# --------------------------------------------------------------------------- #
def load_models(device):
    """加载两个预训练模型 (torchvision 新版 API 使用 weights 参数)."""
    det_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    detector = fasterrcnn_resnet50_fpn(weights=det_weights).eval().to(device)

    seg_weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    segmenter = deeplabv3_resnet50(weights=seg_weights).eval().to(device)

    return detector, det_weights, segmenter, seg_weights


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #
def run_detection(detector, weights, img_tensor, device, threshold):
    """返回过滤后的框 / 标签 / 分数."""
    with torch.inference_mode():
        pred = detector([img_tensor.to(device)])[0]

    names = weights.meta["categories"]
    keep_ids = {i for i, n in enumerate(names) if n in KEEP_CLASSES}

    boxes, labels, scores = [], [], []
    for box, lab, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        if float(score) < threshold:
            continue
        if int(lab) not in keep_ids:
            continue
        boxes.append(box)
        labels.append(names[int(lab)])
        scores.append(float(score))

    if not boxes:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            [],
            [],
        )
    boxes = torch.stack(boxes).cpu()
    return dedup_person_boxes(boxes, labels, scores)


def dedup_person_boxes(boxes, labels, scores, contain_ratio=0.85):
    """
    去掉被更大 person 框"高度包含"的重复框.

    Faster R-CNN 在多人图上常对同一个人输出嵌套框 (全身 + 腿部),
    这类框的 IoU 不高, NMS 抑制不掉, 因此用"与更小框的交集占其面积比例"判定.
    """
    person_idx = [i for i, l in enumerate(labels) if l == "person"]
    if len(person_idx) < 2:
        return boxes, labels, scores

    def area(b):
        return float((b[2] - b[0]) * (b[3] - b[1]))

    drop = set()
    for a in person_idx:
        for b in person_idx:
            if a == b or a in drop:
                continue
            ba, bb = boxes[a], boxes[b]
            if area(bb) <= area(ba):
                continue
            iw = float(min(ba[2], bb[2]) - max(ba[0], bb[0]))
            ih = float(min(ba[3], bb[3]) - max(ba[1], bb[1]))
            if iw <= 0 or ih <= 0:
                continue
            if (iw * ih) / max(area(ba), 1.0) > contain_ratio:
                drop.add(a)
                break

    keep = [i for i in range(len(labels)) if i not in drop]
    if not keep:
        return boxes, labels, scores
    return boxes[keep], [labels[i] for i in keep], [scores[i] for i in keep]


def run_segmentation(segmenter, weights, img_tensor, device, size_hw):
    """返回 person 的二值掩码 (numpy bool, 原图尺寸)."""
    seg_in = weights.transforms()(img_tensor).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = segmenter(seg_in)["out"]

    person_idx = weights.meta["categories"].index("person")
    mask = logits.argmax(1)[0][None, None].float()
    mask = F.interpolate(mask, size=size_hw, mode="nearest")[0, 0]
    return (mask == person_idx).cpu().numpy()


def build_clothing_regions(person_mask, person_boxes):
    """
    按每个人体检测框, 由 person 掩码的纵向比例推导上装 / 下装区域.

    预训练模型不输出细粒度服装类别, 这里用"每个人"的框内比例做区域近似:
    框顶 14%~52% 记为上装区域, 48%~90% 记为下装区域, 并与人体掩码取交集,
    从而把区域限制在人物轮廓内部 (而不是一整条横贯全图的色带).

    属于工程近似, 不是真正的服装语义分割 (见论文"不足"一节).
    """
    upper = np.zeros_like(person_mask)
    lower = np.zeros_like(person_mask)
    H, W = person_mask.shape

    boxes = list(person_boxes) if person_boxes is not None and len(person_boxes) else []
    if not boxes:
        # 没检测到人体时, 退化为整体掩码外接框
        ys, xs = np.nonzero(person_mask)
        if ys.size == 0:
            return upper, lower
        boxes = [(xs.min(), ys.min(), xs.max(), ys.max())]

    for box in boxes:
        x0 = max(int(box[0]), 0)
        y0 = max(int(box[1]), 0)
        x1 = min(int(box[2]), W - 1)
        y1 = min(int(box[3]), H - 1)
        if x1 <= x0 or y1 <= y0:
            continue

        h = y1 - y0 + 1
        u0 = y0 + int(UPPER_RANGE[0] * h)
        u1 = y0 + int(UPPER_RANGE[1] * h)
        l0 = y0 + int(LOWER_RANGE[0] * h)
        l1 = y0 + int(LOWER_RANGE[1] * h)

        upper[u0:u1, x0:x1 + 1] |= person_mask[u0:u1, x0:x1 + 1]
        lower[l0:l1, x0:x1 + 1] |= person_mask[l0:l1, x0:x1 + 1]

    return upper, lower


# --------------------------------------------------------------------------- #
# 可视化
# --------------------------------------------------------------------------- #
def _font_path():
    for path in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return path
    return None


def _font(size):
    path = _font_path()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_boxes_panel(img_tensor, boxes, labels, scores):
    if len(boxes) == 0:
        return img_tensor
    text = [f"{l} {s:.2f}" for l, s in zip(labels, scores)]
    colors = [BOX_COLORS.get(l, "white") for l in labels]
    font = _font_path()
    kwargs = {"labels": text, "colors": colors, "width": 3}
    if font:
        kwargs["font"] = font
        kwargs["font_size"] = 16
    return draw_bounding_boxes(img_tensor, boxes, **kwargs)


def overlay_masks(img_tensor, masks, colors, alpha=0.55):
    if not masks:
        return img_tensor
    m = torch.from_numpy(np.stack(masks, axis=0))
    return draw_segmentation_masks(
        img_tensor, m, alpha=alpha, colors=list(colors)
    )


def add_caption(pil_img, text):
    """在图片顶部加白色标题条."""
    bar = 40
    canvas = Image.new("RGB", (pil_img.width, pil_img.height + bar), (255, 255, 255))
    canvas.paste(pil_img, (0, bar))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), text, fill=(20, 20, 20), font=_font(22))
    return canvas


def compose_grid(panels):
    """2x2 拼图."""
    w, h = panels[0].size
    grid = Image.new("RGB", (w * 2 + 12, h * 2 + 12), (245, 245, 245))
    for i, p in enumerate(panels):
        r, c = divmod(i, 2)
        grid.paste(p, (c * (w + 12), r * (h + 12)))
    return grid


# --------------------------------------------------------------------------- #
# 单图处理
# --------------------------------------------------------------------------- #
def process_image(
    img_path, out_dir, detector, det_weights, segmenter, seg_weights, device,
    threshold, max_size,
):
    t0 = time.time()
    img = Image.open(img_path).convert("RGB")
    if max_size and max(img.size) > max_size:
        scale = max_size / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

    base = pil_to_tensor(img)  # uint8 CHW
    img_tensor = base.float() / 255.0

    boxes, labels, scores = run_detection(
        detector, det_weights, img_tensor, device, threshold
    )
    person_mask = run_segmentation(
        segmenter, seg_weights, img_tensor, device, (img.height, img.width)
    )
    person_boxes = [b for b, l in zip(boxes, labels) if l == "person"]
    upper, lower = build_clothing_regions(person_mask, person_boxes)

    # 四个面板
    panel_orig = add_caption(to_pil_image(base), "Original")
    panel_det = add_caption(
        to_pil_image(draw_boxes_panel(base, boxes, labels, scores)),
        f"Detection (Faster R-CNN, {len(labels)} boxes)",
    )

    parse = overlay_masks(base, [upper, lower], [UPPER_COLOR, LOWER_COLOR])
    panel_parse = add_caption(to_pil_image(parse), "Parsing (clothing region approx.)")

    fused = overlay_masks(base, [person_mask], [PERSON_COLOR], alpha=0.45)
    fused = draw_boxes_panel(fused, boxes, labels, scores)
    panel_fused = add_caption(to_pil_image(fused), "Fused (boxes + mask)")

    stem = Path(img_path).stem
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    to_pil_image(draw_boxes_panel(base, boxes, labels, scores)).save(
        out_dir / f"{stem}_det.jpg", quality=95)
    to_pil_image(overlay_masks(base, [person_mask], [PERSON_COLOR], 0.5)).save(
        out_dir / f"{stem}_seg.jpg", quality=95)
    to_pil_image(parse).save(out_dir / f"{stem}_parse.jpg", quality=95)
    to_pil_image(fused).save(out_dir / f"{stem}_fused.jpg", quality=95)
    compose_grid([panel_orig, panel_det, panel_parse, panel_fused]).save(
        out_dir / f"{stem}_panel.png")

    dt = time.time() - t0
    print(f"[OK] {Path(img_path).name}  boxes={len(labels)}  "
          f"mask_px={int(person_mask.sum())}  {dt:.1f}s")
    for l, s in zip(labels, scores):
        print(f"       - {l}: {s:.3f}")
    print(f"       -> {out_dir}\\{stem}_*.jpg / {stem}_panel.png")

    return {
        "image": Path(img_path).name,
        "boxes": len(labels),
        "detections": "; ".join(f"{l}:{s:.3f}" for l, s in zip(labels, scores)),
        "mask_pixels": int(person_mask.sum()),
        "seconds": f"{dt:.2f}",
    }


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def collect_images(input_path):
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXTS)
    raise FileNotFoundError(f"输入路径不存在: {input_path}")


def main():
    ap = argparse.ArgumentParser(description="时尚图像服装检测与解析演示")
    ap.add_argument("--input", default="examples", help="输入图片或目录")
    ap.add_argument("--output", default="results", help="结果输出目录")
    ap.add_argument("--threshold", type=float, default=0.5, help="检测置信度阈值")
    ap.add_argument("--max-size", type=int, default=1200, help="长边缩放上限, 0 表示不缩放")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] device = {device}")

    images = collect_images(args.input)
    if not images:
        print(f"[WARN] {args.input} 下没有找到图片")
        return

    print("[INFO] 正在加载预训练模型 (首次运行会自动下载权重) ...")
    detector, det_weights, segmenter, seg_weights = load_models(device)
    print(f"[INFO] detector  : Faster R-CNN ResNet50-FPN ({det_weights})")
    print(f"[INFO] segmenter : DeepLabV3 ResNet50 ({seg_weights})")

    rows = []
    for img in images:
        try:
            rows.append(
                process_image(
                    img, args.output, detector, det_weights, segmenter, seg_weights,
                    device, args.threshold, args.max_size,
                )
            )
        except Exception as exc:  # 单张失败不影响整体
            print(f"[FAIL] {img.name}: {exc}")

    if rows:
        csv_path = Path(args.output) / "summary.csv"
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["image", "boxes", "detections", "mask_pixels", "seconds"]
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"[INFO] 结果汇总表: {csv_path}")

    print(f"\n[INFO] 全部完成, 结果目录: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
