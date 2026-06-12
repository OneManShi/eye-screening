"""通用工具：兼容中文路径的图片读写、图片文件遍历"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _exif_orientation(path: str) -> int:
    """只读文件头取 EXIF Orientation（不解码像素，开销毫秒级）。"""
    try:
        with Image.open(path) as im:
            return int(im.getexif().get(0x0112, 1))
    except Exception:
        return 1


def _apply_orientation(img: np.ndarray, orient: int) -> np.ndarray:
    if orient == 2:
        return cv2.flip(img, 1)
    if orient == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orient == 4:
        return cv2.flip(img, 0)
    if orient == 5:
        return cv2.flip(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 1)
    if orient == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orient == 7:
        return cv2.flip(cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)
    if orient == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def imread(path: str | Path) -> np.ndarray | None:
    """读取图片为 BGR ndarray。

    - 主路径走 cv2.imdecode（libjpeg-turbo，比 PIL 全解码快约一倍），
      用 np.fromfile 兼容中文路径；
    - EXIF Orientation 只读文件头，解码后用 cv2 旋转（相机竖拍照片）；
    - 解不出来再兜底走 PIL。
    """
    path = str(path)
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is not None:
        orient = _exif_orientation(path)
        return _apply_orientation(img, orient) if orient != 1 else img
    # 兜底：PIL 全解码（少见格式）
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            rgb = np.asarray(im.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def imwrite(path: str | Path, bgr: np.ndarray) -> bool:
    """写出 BGR 图片，兼容中文路径。"""
    path = str(path)
    ext = os.path.splitext(path)[1] or ".jpg"
    try:
        ok, buf = cv2.imencode(ext, bgr)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


def iter_images(folder: str | Path, recursive: bool = True) -> Iterator[Path]:
    """遍历文件夹下的所有图片文件，按路径排序。"""
    folder = Path(folder)
    pattern = folder.rglob("*") if recursive else folder.glob("*")
    files = [p for p in pattern if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return iter(sorted(files))


def clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int]:
    """把框裁剪到图片范围内并转为 int。"""
    x1 = max(0, min(int(round(x1)), w - 1))
    y1 = max(0, min(int(round(y1)), h - 1))
    x2 = max(x1 + 1, min(int(round(x2)), w))
    y2 = max(y1 + 1, min(int(round(y2)), h))
    return x1, y1, x2, y2
