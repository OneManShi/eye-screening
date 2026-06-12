"""闭眼检测核心：人脸检测 -> 眼部定位 -> EAR + 眨眼系数 闭眼判定

主引擎 MediaPipeEngine（mediapipe Tasks API, >=0.10）:
  1. FaceDetector(BlazeFace short-range) 在整图 + 重叠分块上分别检测后 NMS 合并
     —— 短距模型对远景小脸不敏感，分块放大后可补检合照中的小脸；
  2. 每张脸外扩 35% 裁剪后单独跑 FaceLandmarker(478 关键点)，小脸更稳定；
  3. 闭眼双信号（任一命中即判闭眼，初筛宁可多报）:
     - EAR = (|p2-p6| + |p3-p5|) / (2*|p1-p4|) 低于阈值；
     - FaceLandmarker 输出的 eyeBlink 形变系数高于 0.55；
  4. 质量门控：人脸过小 / 眼部模糊 / 侧脸过大 -> 标"不确定"，不硬判。

兜底引擎 HaarEngine（mediapipe 不可用/模型缺失且无网时自动启用）:
  纯 OpenCV Haar 级联，眼睛级联只对睁开的眼睛有响应，
  "检不出睁眼特征 -> 疑似闭眼"，高召回但误报偏多。
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .utils import clamp_box

# ---- 状态常量 ----
STATE_CLOSED = "闭眼"
STATE_OPEN = "睁眼"
STATE_UNCERTAIN = "不确定"

STATUS_SURE = "确定闭眼"      # 闭得毫无悬念，可不复核直接排除
STATUS_SUSPECT = "疑似闭眼"   # 边缘情况（轻度眯眼等），需人工复核
STATUS_NORMAL = "正常"
STATUS_NO_FACE = "未检测到人脸"

DEFAULT_EAR_THRESHOLD = 0.19
HARD_CLOSED_EAR = 0.12     # EAR 低于此值视为"确定闭眼"（完全闭合通常 < 0.10）
HARD_BLINK = 0.80          # eyeBlink 系数高于此值视为"确定闭眼"

# FaceMesh 眼部关键点索引（p1 外眼角, p2/p3 上眼睑, p4 内眼角, p5/p6 下眼睑）
LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)
NOSE_TIP_IDX = 1

# 质量门控阈值
MIN_EYE_WIDTH_PX = 9       # 眼宽小于此值视为人脸过小
MIN_EYE_SHARPNESS = 10.0   # 眼部区域拉普拉斯方差低于此值视为模糊
PROFILE_RATIO_RANGE = (0.22, 0.78)  # 鼻尖在两眼间的水平比例超出此范围视为侧脸

BLINK_THRESHOLD = 0.55     # eyeBlink 形变系数高于此值判闭眼

LANDMARK_MIN_CROP = 256    # 人脸裁剪图长边小于此值时先放大再跑关键点（小脸检出率显著提升）

# 模型文件（缺失时自动下载）
MODEL_DIR = Path(__file__).parent / "models"
MODELS = {
    "blaze_face_short_range.tflite":
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task",
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx",
}

YUNET_MAX_SIDE = 1600  # YuNet 检测时长边上限（大图先缩小，框再映射回原图）


def _ensure_model(name: str) -> Path:
    path = MODEL_DIR / name
    if not path.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(MODELS[name], tmp)
        tmp.replace(path)
    return path


@dataclass
class EyeInfo:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    ear: float | None = None
    blink: float | None = None      # eyeBlink 形变系数 0~1
    closed: bool | None = None
    definite: bool = False          # 确定闭合（EAR 极低或 blink 极高）


@dataclass
class FaceResult:
    box: tuple[int, int, int, int]
    state: str = STATE_UNCERTAIN
    reason: str = ""
    definite: bool = False          # 任一眼确定闭合
    left_eye: EyeInfo | None = None
    right_eye: EyeInfo | None = None

    @property
    def ear_text(self) -> str:
        ears = [e.ear for e in (self.left_eye, self.right_eye) if e and e.ear is not None]
        if not ears:
            return ""
        return "EAR=" + "/".join(f"{e:.2f}" for e in ears)


@dataclass
class PhotoResult:
    status: str
    faces: list[FaceResult] = field(default_factory=list)
    engine: str = ""

    @property
    def n_closed(self) -> int:
        return sum(1 for f in self.faces if f.state == STATE_CLOSED)

    @property
    def n_uncertain(self) -> int:
        return sum(1 for f in self.faces if f.state == STATE_UNCERTAIN)


def _aggregate(faces: list[FaceResult], strict: bool) -> str:
    """照片级结论。

    任意一人"确定闭眼" -> 确定闭眼（可不复核直接排除）；
    任意一人边缘闭眼   -> 疑似闭眼（需人工复核）；
    strict 模式下"不确定"也进复核队列。
    """
    if not faces:
        return STATUS_NO_FACE
    if any(f.state == STATE_CLOSED and f.definite for f in faces):
        return STATUS_SURE
    suspect = any(f.state == STATE_CLOSED for f in faces)
    if strict:
        suspect = suspect or any(f.state == STATE_UNCERTAIN for f in faces)
    return STATUS_SUSPECT if suspect else STATUS_NORMAL


def _nms(boxes: list[tuple[float, float, float, float, float]], iou_thr: float = 0.4):
    """简单 NMS。boxes: (x1, y1, x2, y2, score)"""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    keep = []
    for b in boxes:
        ok = True
        for k in keep:
            ix1, iy1 = max(b[0], k[0]), max(b[1], k[1])
            ix2, iy2 = min(b[2], k[2]), min(b[3], k[3])
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            area_k = (k[2] - k[0]) * (k[3] - k[1])
            union = area_b + area_k - inter
            if union > 0 and inter / union > iou_thr:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


class MediaPipeEngine:
    name = "mediapipe"

    def __init__(self, det_conf: float = 0.4, mesh_conf: float = 0.3):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        self._mp = mp
        det_model = _ensure_model("blaze_face_short_range.tflite")
        lm_model = _ensure_model("face_landmarker.task")
        yunet_model = _ensure_model("face_detection_yunet_2023mar.onnx")
        # YuNet：多尺度 CNN 检测器，合照远景小脸的主力
        self._yunet = cv2.FaceDetectorYN_create(
            str(yunet_model), "", (320, 320), score_threshold=0.5
        )
        # BlazeFace short-range：近景大脸补充
        self._detector = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(det_model)),
                min_detection_confidence=det_conf,
            )
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(lm_model)),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=mesh_conf,
                min_face_presence_confidence=mesh_conf,
                output_face_blendshapes=True,
            )
        )

    def close(self):
        for g in (self._detector, self._landmarker):
            try:
                g.close()
            except Exception:
                pass

    def _detect_once(self, rgb: np.ndarray, ox: int = 0, oy: int = 0) -> list:
        """在一块图像上跑一次人脸检测，返回 (x1,y1,x2,y2,score)（加偏移还原到原图坐标）。"""
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        res = self._detector.detect(image)
        out = []
        for det in res.detections:
            bb = det.bounding_box
            score = det.categories[0].score if det.categories else 0.5
            if bb.width < 4 or bb.height < 4:
                continue
            out.append((
                bb.origin_x + ox, bb.origin_y + oy,
                bb.origin_x + bb.width + ox, bb.origin_y + bb.height + oy,
                float(score),
            ))
        return out

    def _detect_yunet(self, small_bgr: np.ndarray) -> list:
        sh, sw = small_bgr.shape[:2]
        self._yunet.setInputSize((sw, sh))
        _, dets = self._yunet.detect(small_bgr)
        out = []
        if dets is not None:
            for d in dets:
                x, y, bw, bh, score = d[0], d[1], d[2], d[3], d[14]
                if bw < 4 or bh < 4:
                    continue
                out.append((x, y, x + bw, y + bh, float(score)))
        return out

    # ---- 人脸检测 ----
    def _detect_faces(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        """YuNet(多尺度小脸) + BlazeFace(近景大脸) 双检测，NMS 合并。

        两个检测器都跑长边 <= YUNET_MAX_SIDE 的缩小图（检测对分辨率不敏感，
        大图直接跑反而又慢又差），框再映射回原图坐标。
        颜色转换只做缩小图，避免全图级转换开销。
        """
        h, w = bgr.shape[:2]
        scale = min(1.0, YUNET_MAX_SIDE / max(h, w))
        if scale < 1.0:
            small = cv2.resize(bgr, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        raw = self._detect_yunet(small) + self._detect_once(small_rgb)
        if scale < 1.0:
            raw = [(x1 / scale, y1 / scale, x2 / scale, y2 / scale, s)
                   for x1, y1, x2, y2, s in raw]
        merged = _nms(raw, iou_thr=0.4)
        return [clamp_box(b[0], b[1], b[2], b[3], w, h) for b in merged]

    # ---- 单张脸分析 ----
    def _analyze_face(
        self, bgr: np.ndarray, box: tuple[int, int, int, int],
        threshold: float,
    ) -> FaceResult:
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = box
        fw, fh = x2 - x1, y2 - y1
        # 外扩 35% 裁剪，FaceMesh 在带上下文的裁剪图上更稳
        mx, my = fw * 0.35, fh * 0.35
        cx1, cy1, cx2, cy2 = clamp_box(x1 - mx, y1 - my, x2 + mx, y2 + my, w, h)
        crop = cv2.cvtColor(bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
        ch, cw = crop.shape[:2]  # 原始裁剪尺寸，关键点归一化坐标用它映射回原图
        # 小脸裁剪图放大后 FaceLandmarker 检出率显著提升（实测"关键点检测失败"大幅下降）
        if max(ch, cw) < LANDMARK_MIN_CROP:
            up = LANDMARK_MIN_CROP / max(ch, cw)
            crop = cv2.resize(crop, (int(cw * up), int(ch * up)),
                              interpolation=cv2.INTER_CUBIC)

        face = FaceResult(box=box)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=crop)
        res = self._landmarker.detect(image)
        if not res.face_landmarks:
            face.state = STATE_UNCERTAIN
            face.reason = "关键点检测失败"
            return face

        lm = res.face_landmarks[0]
        # eyeBlink 形变系数（0~1，越大越闭）。注意 mediapipe 的 Left/Right 指
        # 被拍者自身的左右，与图像左右相反。
        blinks = {"left": None, "right": None}
        if res.face_blendshapes:
            for cat in res.face_blendshapes[0]:
                if cat.category_name == "eyeBlinkRight":
                    blinks["left"] = float(cat.score)   # 图像左侧 = 被拍者右眼
                elif cat.category_name == "eyeBlinkLeft":
                    blinks["right"] = float(cat.score)

        def pt(i: int) -> np.ndarray:
            return np.array([lm[i].x * cw + cx1, lm[i].y * ch + cy1])

        eyes: dict[str, EyeInfo] = {}
        gates: list[str] = []
        for side, idx in (("left", LEFT_EYE_IDX), ("right", RIGHT_EYE_IDX)):
            pts = np.array([pt(i) for i in idx])
            eye_w = float(np.linalg.norm(pts[0] - pts[3]))
            v1 = float(np.linalg.norm(pts[1] - pts[5]))
            v2 = float(np.linalg.norm(pts[2] - pts[4]))
            ear = (v1 + v2) / (2.0 * eye_w) if eye_w > 1e-6 else None
            pad = max(2.0, eye_w * 0.25)
            ex1, ey1 = pts[:, 0].min() - pad, pts[:, 1].min() - pad
            ex2, ey2 = pts[:, 0].max() + pad, pts[:, 1].max() + pad
            ebox = clamp_box(ex1, ey1, ex2, ey2, w, h)
            info = EyeInfo(box=ebox, ear=ear)

            # 质量门控：眼太小
            if eye_w < MIN_EYE_WIDTH_PX:
                gates.append("人脸过小")
            else:
                # 质量门控：眼部模糊（拉普拉斯方差，只转换眼部小块为灰度）
                patch = bgr[ebox[1]:ebox[3], ebox[0]:ebox[2]]
                if patch.size > 0:
                    patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                    sharp = float(cv2.Laplacian(patch_gray, cv2.CV_64F).var())
                    if sharp < MIN_EYE_SHARPNESS:
                        gates.append("眼部模糊")
            # 双信号：EAR 低于阈值 或 眨眼系数高，任一命中即判该眼闭眼
            blink = blinks[side]
            info.blink = blink
            if ear is not None:
                info.closed = ear < threshold or (blink is not None and blink > BLINK_THRESHOLD)
            elif blink is not None:
                info.closed = blink > BLINK_THRESHOLD
            if info.closed:
                # 信号远超阈值 -> 确定闭合，照片可不复核直接排除
                info.definite = (ear is not None and ear < HARD_CLOSED_EAR) or \
                                (blink is not None and blink > HARD_BLINK)
            eyes[side] = info

        face.left_eye = eyes["left"]
        face.right_eye = eyes["right"]

        # 质量门控：侧脸（鼻尖在两外眼角间的水平位置比例）
        nose = pt(NOSE_TIP_IDX)
        lo = pt(LEFT_EYE_IDX[0])   # 33 外眼角
        ro = pt(RIGHT_EYE_IDX[3])  # 263 外眼角
        span = ro[0] - lo[0]
        if abs(span) > 1e-6:
            ratio = (nose[0] - lo[0]) / span
            if not (PROFILE_RATIO_RANGE[0] <= ratio <= PROFILE_RATIO_RANGE[1]):
                gates.append("侧脸过大")

        if gates:
            face.state = STATE_UNCERTAIN
            face.reason = "/".join(dict.fromkeys(gates))
            return face

        closed_any = any(e.closed for e in eyes.values() if e.closed is not None)
        face.state = STATE_CLOSED if closed_any else STATE_OPEN
        face.definite = any(e.definite for e in eyes.values())
        face.reason = face.ear_text
        return face

    def analyze(
        self, bgr: np.ndarray,
        threshold: float = DEFAULT_EAR_THRESHOLD,
        strict: bool = False,
    ) -> PhotoResult:
        boxes = self._detect_faces(bgr)
        faces = [self._analyze_face(bgr, b, threshold) for b in boxes]
        return PhotoResult(status=_aggregate(faces, strict), faces=faces, engine=self.name)


class HaarEngine:
    """纯 OpenCV 兜底引擎：眼睛级联只认睁眼，检不到睁眼特征 -> 疑似闭眼。"""

    name = "haar"

    def __init__(self):
        base = cv2.data.haarcascades
        self._face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self._eye = cv2.CascadeClassifier(base + "haarcascade_eye_tree_eyeglasses.xml")
        if self._face.empty() or self._eye.empty():
            raise RuntimeError("OpenCV Haar 级联模型加载失败")

    def close(self):
        pass

    def analyze(
        self, bgr: np.ndarray,
        threshold: float = DEFAULT_EAR_THRESHOLD,  # noqa: ARG002 兼容接口，Haar 不用 EAR
        strict: bool = False,
    ) -> PhotoResult:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        h, w = gray.shape[:2]
        rects = self._face.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        faces: list[FaceResult] = []
        for (x, y, fw, fh) in rects:
            box = clamp_box(x, y, x + fw, y + fh, w, h)
            face = FaceResult(box=box)
            # 只在脸上半 60% 区域找眼睛
            roi = gray[box[1]:box[1] + int(fh * 0.6), box[0]:box[2]]
            eyes = self._eye.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=4,
                                              minSize=(max(8, fw // 10), max(8, fh // 12)))
            eye_infos = []
            for (ex, ey, ew, eh) in eyes[:2]:
                ebox = clamp_box(box[0] + ex, box[1] + ey, box[0] + ex + ew, box[1] + ey + eh, w, h)
                eye_infos.append(EyeInfo(box=ebox, closed=False))
            if eye_infos:
                face.left_eye = eye_infos[0]
                face.right_eye = eye_infos[1] if len(eye_infos) > 1 else None
                face.state = STATE_OPEN
                face.reason = f"检出 {len(eye_infos)} 只睁眼"
            else:
                face.state = STATE_CLOSED
                face.reason = "未检出睁眼特征"
            faces.append(face)
        return PhotoResult(status=_aggregate(faces, strict), faces=faces, engine=self.name)


def get_engine(prefer: str = "auto"):
    """获取检测引擎。prefer: auto / mediapipe / haar"""
    if prefer in ("auto", "mediapipe"):
        try:
            return MediaPipeEngine()
        except Exception:
            if prefer == "mediapipe":
                raise
    return HaarEngine()
