"""检测结果可视化标注：人脸框、左右眼框、逐人结论、整图状态横幅

用 PIL 绘制以支持中文标签；找不到中文字体时自动改用英文标签。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detector import (
    PhotoResult,
    STATE_CLOSED,
    STATE_OPEN,
    STATE_UNCERTAIN,
    STATUS_SURE,
    STATUS_SUSPECT,
    STATUS_NORMAL,
    STATUS_NO_FACE,
)

# 配色 (R, G, B)
COLOR_CLOSED = (255, 59, 48)     # 红
COLOR_OPEN = (52, 199, 89)       # 绿
COLOR_UNCERTAIN = (255, 159, 10) # 橙
COLOR_EYE = (10, 132, 255)       # 蓝
COLOR_NO_FACE = (142, 142, 147)  # 灰

STATE_COLORS = {
    STATE_CLOSED: COLOR_CLOSED,
    STATE_OPEN: COLOR_OPEN,
    STATE_UNCERTAIN: COLOR_UNCERTAIN,
}
STATUS_COLORS = {
    STATUS_SURE: (200, 0, 0),     # 深红
    STATUS_SUSPECT: COLOR_CLOSED,
    STATUS_NORMAL: COLOR_OPEN,
    STATUS_NO_FACE: COLOR_NO_FACE,
}

# 无中文字体时的英文兜底标签
EN_LABELS = {
    STATE_CLOSED: "CLOSED",
    STATE_OPEN: "OPEN",
    STATE_UNCERTAIN: "UNSURE",
    STATUS_SURE: "CLOSED (SURE)",
    STATUS_SUSPECT: "SUSPECT: EYES CLOSED",
    STATUS_NORMAL: "OK",
    STATUS_NO_FACE: "NO FACE",
    "关键点检测失败": "no landmarks",
    "人脸过小": "face too small",
    "眼部模糊": "blurry",
    "侧脸过大": "profile view",
    "未检出睁眼特征": "no open-eye found",
}

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]


@lru_cache(maxsize=1)
def _find_cjk_font() -> str | None:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


@lru_cache(maxsize=32)
def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = _find_cjk_font()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _label(text: str) -> str:
    """无中文字体时把中文标签映射为英文。"""
    if _find_cjk_font():
        return text
    out = text
    for cn, en in EN_LABELS.items():
        out = out.replace(cn, en)
    return out


def _text_with_bg(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
                  font, fg=(255, 255, 255), bg=(0, 0, 0), pad: int = 3):
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    draw.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], fill=bg)
    draw.text((x, y), text, font=font, fill=fg)


def annotate(bgr: np.ndarray, result: PhotoResult, scale: float = 1.0) -> np.ndarray:
    """在图片上画出人脸框、眼框、逐人结论与整图状态，返回新的 BGR 图。

    scale: 传入的 bgr 相对检测原图的缩放比例。在缩小图上画（坐标按比例换算）
    比在原图上画完再缩小快得多。
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    h, w = bgr.shape[:2]
    base = max(h, w)
    line_w = max(2, base // 500)

    def sbox(box) -> list[float]:
        return [c * scale for c in box]

    for i, face in enumerate(result.faces, start=1):
        color = STATE_COLORS.get(face.state, COLOR_UNCERTAIN)
        x1, y1, x2, y2 = sbox(face.box)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        # 左右眼框
        for eye in (face.left_eye, face.right_eye):
            if eye is None:
                continue
            ecolor = COLOR_CLOSED if eye.closed else COLOR_EYE
            draw.rectangle(sbox(eye.box), outline=ecolor, width=max(1, line_w - 1))

        # 逐人标签：序号 + 状态 + 说明(EAR 或门控原因)
        text = f"#{i} {face.state}"
        if face.reason:
            text += f" {face.reason}"
        fsize = int(min(max((x2 - x1) * 0.13, 12), base / 30))
        font = _load_font(fsize)
        ty = y1 - fsize - 2 * line_w - 4
        if ty < 0:
            ty = y1 + line_w + 2
        _text_with_bg(draw, (x1, ty), _label(text), font, bg=color)

    # 整图状态横幅（左上角）
    status_color = STATUS_COLORS.get(result.status, COLOR_UNCERTAIN)
    banner_size = int(min(max(base / 28, 18), 64))
    banner_font = _load_font(banner_size)
    summary = result.status
    if result.faces:
        summary += f"  人脸:{len(result.faces)}"
        if result.n_closed:
            summary += f"  闭眼:{result.n_closed}"
        if result.n_uncertain:
            summary += f"  不确定:{result.n_uncertain}"
    if not _find_cjk_font():
        summary = _label(result.status) + (
            f"  faces:{len(result.faces)} closed:{result.n_closed} unsure:{result.n_uncertain}"
            if result.faces else ""
        )
    _text_with_bg(draw, (banner_size // 2, banner_size // 2), summary,
                  banner_font, bg=status_color, pad=banner_size // 4)

    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
