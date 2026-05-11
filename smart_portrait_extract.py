#!/usr/bin/env python3
"""
从活动合影中智能截取「个人主角」人像：全身占比约 70%、背景虚化与轻量美化，
每人输出一张独立图片。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO

    HAS_ULTRALYTICS = True
except ImportError:
    HAS_ULTRALYTICS = False
    YOLO = None  # type: ignore[misc, assignment]

# COCO class id for person
PERSON_CLASS = 0


def hog_detect_people(
    bgr: np.ndarray,
    hit_threshold: float,
    nms_threshold: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    OpenCV 内置 HOG 行人检测，无需 PyTorch；对姿态与遮挡较敏感，适合无 ultralytics 时的后备方案。
    返回 xyxy (N,4) 与 conf (N,) 或 conf 全为 None。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(
        gray,
        winStride=(8, 8),
        padding=(24, 24),
        scale=1.06,
        hitThreshold=hit_threshold,
    )
    if len(rects) == 0:
        return np.zeros((0, 4), dtype=np.float32), None

    boxes_xyxy: list[list[float]] = []
    scores: list[float] = []
    ih, iw = bgr.shape[:2]
    for (x, y, w, h), wt in zip(rects, weights):
        sc = float(np.asarray(wt).ravel()[0])
        x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)
        bh = y2 - y1
        y1 = max(0.0, y1 - 0.06 * bh)
        y2 = min(float(ih - 1), y2 + 0.14 * bh)
        boxes_xyxy.append([x1, y1, x2, y2])
        scores.append(abs(sc))

    xywh = []
    for x1, y1, x2, y2 in boxes_xyxy:
        xywh.append([x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)])
    idx = cv2.dnn.NMSBoxes(xywh, scores, score_threshold=0.0, nms_threshold=nms_threshold)
    if idx is None or len(idx) == 0:
        return np.zeros((0, 4), dtype=np.float32), None
    idx = np.asarray(idx).reshape(-1)
    picked = np.array([boxes_xyxy[i] for i in idx], dtype=np.float32)
    sc = np.array([scores[i] for i in idx], dtype=np.float32)
    return picked, sc


def polygon_to_mask(
    contour_xy: np.ndarray, width: int, height: int
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    if contour_xy is None or len(contour_xy) < 3:
        return mask
    pts = np.round(contour_xy).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def tight_bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2, y2


def expand_rect(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    margin: float,
    w: int,
    h: int,
) -> tuple[int, int, int, int]:
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    bw = x2 - x1
    bh = y2 - y1
    m = margin * max(bw, bh, 1.0)
    nx1 = int(round(cx - bw * 0.5 - m))
    ny1 = int(round(cy - bh * 0.5 - m))
    nx2 = int(round(cx + bw * 0.5 + m))
    ny2 = int(round(cy + bh * 0.5 + m))
    nx1 = max(0, nx1)
    ny1 = max(0, ny1)
    nx2 = min(w - 1, nx2)
    ny2 = min(h - 1, ny2)
    return nx1, ny1, nx2, ny2


def compute_hero_crop(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    img_w: int,
    img_h: int,
    subject_fill: float,
) -> tuple[int, int, int, int]:
    """
    以人物包围盒为中心，裁剪矩形使人物宽高分别约占 subject_fill（默认 0.7），
    适合全身纵向为主的运动照；若越界则在图像内平移裁切窗口。
    """
    pw = max(1, x2 - x1)
    ph = max(1, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5

    crop_w = pw / subject_fill
    crop_h = ph / subject_fill
    crop_w = min(crop_w, float(img_w))
    crop_h = min(crop_h, float(img_h))

    half_w = crop_w * 0.5
    half_h = crop_h * 0.5
    ox1 = int(round(cx - half_w))
    oy1 = int(round(cy - half_h))
    ox2 = int(round(cx + half_w))
    oy2 = int(round(cy + half_h))

    if ox1 < 0:
        ox2 -= ox1
        ox1 = 0
    if oy1 < 0:
        oy2 -= oy1
        oy1 = 0
    if ox2 > img_w:
        shift = ox2 - img_w
        ox1 -= shift
        ox2 = img_w
    if oy2 > img_h:
        shift = oy2 - img_h
        oy1 -= shift
        oy2 = img_h

    ox1 = max(0, ox1)
    oy1 = max(0, oy1)
    ox2 = min(img_w, ox2)
    oy2 = min(img_h, oy2)
    return ox1, oy1, ox2, oy2


def feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    m = (mask.astype(np.float32) / 255.0)
    k = radius * 2 + 1
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(m, (k, k), 0)
    return blurred[..., np.newaxis]


def blur_background_portrait(
    bgr: np.ndarray,
    mask_u8: np.ndarray,
    blur_sigma: float,
    subject_sharpen_amount: float,
) -> np.ndarray:
    h, w = bgr.shape[:2]
    sigma = blur_sigma if blur_sigma > 0 else max(8.0, min(h, w) * 0.04)
    bg = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)

    alpha = feather_mask(mask_u8, max(5, int(min(h, w) * 0.012)))
    comp = alpha * bgr.astype(np.float32) + (1.0 - alpha) * bg.astype(np.float32)

    if subject_sharpen_amount > 0:
        blur_sub = cv2.GaussianBlur(comp, (0, 0), 1.0)
        sharp = cv2.addWeighted(
            comp, 1.0 + subject_sharpen_amount, blur_sub, -subject_sharpen_amount, 0
        )
        comp = alpha * sharp + (1.0 - alpha) * comp

    # 轻量饱和度（整图轻微提升，主体已通过对比更显眼）
    hsv = cv2.cvtColor(np.clip(comp, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    hsv = hsv.astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.06, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def process_image(
    image_path: Path,
    out_dir: Path,
    subject_fill: float,
    conf: float,
    margin: float,
    model_name: str,
    backend: str,
) -> list[Path]:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(str(image_path))
    img_h, img_w = img.shape[:2]

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    saved: list[Path] = []

    masks_xy = None
    confs: np.ndarray | None = None

    if backend == "yolo":
        if not HAS_ULTRALYTICS:
            raise SystemExit(
                "当前环境未安装 ultralytics，无法使用 --backend yolo。\n"
                "请执行: pip install ultralytics\n"
                "或使用轻量方案: --backend hog（仅需 opencv + numpy）"
            )
        model = YOLO(model_name)
        results = model.predict(
            source=img,
            classes=[PERSON_CLASS],
            conf=conf,
            verbose=False,
        )[0]

        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            print("未检测到人物，无输出。")
            return saved

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else None

        if results.masks is not None and results.masks.xy is not None:
            masks_xy = results.masks.xy

        order = np.argsort(-confs) if confs is not None else np.arange(len(xyxy))
        xyxy = xyxy[order]
        if confs is not None:
            confs = confs[order]
        if masks_xy is not None:
            masks_xy = [masks_xy[int(i)] for i in order]
    else:
        hit_thr = max(0.0, min(0.45, 0.55 - conf))
        xyxy, hog_scores = hog_detect_people(img, hit_threshold=hit_thr, nms_threshold=0.42)
        if len(xyxy) == 0:
            print("未检测到人物，无输出。")
            return saved
        confs = hog_scores

    for idx in range(len(xyxy)):
        x1, y1, x2, y2 = map(int, xyxy[idx])

        if masks_xy is not None and idx < len(masks_xy):
            mask_full = polygon_to_mask(
                np.asarray(masks_xy[idx]), img_w, img_h
            )
            tb = tight_bbox_from_mask(mask_full)
            if tb is not None:
                x1, y1, x2, y2 = expand_rect(*tb, margin, img_w, img_h)
        else:
            x1, y1, x2, y2 = expand_rect(x1, y1, x2, y2, margin, img_w, img_h)

        ox1, oy1, ox2, oy2 = compute_hero_crop(
            x1, y1, x2, y2, img_w, img_h, subject_fill
        )

        crop = img[oy1:oy2, ox1:ox2].copy()
        if crop.size == 0:
            continue

        ch, cw = crop.shape[:2]
        if masks_xy is not None and idx < len(masks_xy):
            mask_full = polygon_to_mask(
                np.asarray(masks_xy[idx]), img_w, img_h
            )
            mcrop = mask_full[oy1:oy2, ox1:ox2]
        else:
            # 无分割时：用检测框软椭圆近似主体
            mcrop = np.zeros((ch, cw), dtype=np.uint8)
            px1 = max(0, x1 - ox1)
            py1 = max(0, y1 - oy1)
            px2 = min(cw, x2 - ox1)
            py2 = min(ch, y2 - oy1)
            cx_e = (px1 + px2) // 2
            cy_e = (py1 + py2) // 2
            ax = max(4, (px2 - px1) // 2)
            ay = max(4, (py2 - py1) // 2)
            cv2.ellipse(mcrop, (cx_e, cy_e), (ax, ay), 0, 0, 360, 255, -1)

        blur_sigma = max(10.0, min(ch, cw) * 0.055)
        out_bgr = blur_background_portrait(
            crop, mcrop, blur_sigma=blur_sigma, subject_sharpen_amount=0.35
        )

        if confs is not None:
            c = float(confs[idx])
            if backend == "hog" and c > 1.0:
                c_disp = min(0.99, c / 3.0)
                tag = f"hog{c_disp:.2f}"
            else:
                tag = f"conf{c:.2f}"
        else:
            tag = "na"
        out_path = out_dir / f"{stem}_portrait_{idx + 1:02d}_{tag}.jpg"
        cv2.imwrite(str(out_path), out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        saved.append(out_path)
        print(f"已保存: {out_path}")

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="活动合影中按人截取主角全身照（约 70% 画幅）并虚化背景"
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=Path("test.jpg"),
        help="输入图片路径",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("portrait_output"),
        help="输出目录",
    )
    parser.add_argument(
        "--fill",
        type=float,
        default=0.70,
        help="人物在裁剪区域内目标占比（0~1），默认 0.70",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="人物检测置信度阈值",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.03,
        help="在分割/检测框外扩比例（相对人物尺寸），避免裁切贴边",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n-seg.pt",
        help="Ultralytics 分割模型权重名或路径（仅 yolo 后端）",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "yolo", "hog"],
        default="auto",
        help="auto：已安装 ultralytics 则用 YOLOv8 分割，否则用 OpenCV HOG",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"找不到输入文件: {args.input}")

    backend = args.backend
    if backend == "auto":
        backend = "yolo" if HAS_ULTRALYTICS else "hog"
        if backend == "hog":
            print(
                "提示: 使用 OpenCV HOG 后备检测（轻量）。"
                "安装 ultralytics 可获得更稳的多人分割与虚化边缘: pip install ultralytics"
            )

    fill = min(0.95, max(0.35, args.fill))
    process_image(
        args.input.resolve(),
        args.output_dir.resolve(),
        subject_fill=fill,
        conf=args.conf,
        margin=args.margin,
        model_name=args.model,
        backend=backend,
    )


if __name__ == "__main__":
    main()
