"""批量检测流程：遍历文件夹 -> 并行逐张分析 -> 标注图 + CSV 报告 + 原图分拣

提速手段:
  - workers > 1 时用多进程并行，每个子进程持有独立检测引擎；
  - 标注图长边压到 ANN_MAX_SIDE 再存（JPEG 质量 85），大图编码省一大截；
  - 检测引擎内部统一在缩小图上跑人脸检测（见 detector.py）。
"""
from __future__ import annotations

import csv
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2

from .annotate import annotate
from .detector import (
    DEFAULT_EAR_THRESHOLD,
    PhotoResult,
    STATE_CLOSED,
    STATUS_NO_FACE,
    STATUS_NORMAL,
    STATUS_SURE,
    STATUS_SUSPECT,
    get_engine,
)
from .utils import imread, iter_images

# 状态 -> 排序优先级（确定闭眼最前，其次待复核的疑似）
STATUS_ORDER = {STATUS_SURE: 0, STATUS_SUSPECT: 1, STATUS_NO_FACE: 2,
                STATUS_NORMAL: 3, "读取失败": 4}

SORT_COPY = "复制"
SORT_MOVE = "移动"
SORT_NONE = "不分拣"

# 标注图生成范围
ANN_CLOSED = "仅闭眼照片"   # 只给 确定闭眼/疑似闭眼 画（复核时看谁闭眼），正常照片不画
ANN_ALL = "全部"
ANN_NONE = "不生成"

ANN_MAX_SIDE = 2000   # 标注图长边上限
ANN_JPEG_QUALITY = 85


@dataclass
class BatchItem:
    path: Path
    status: str
    n_faces: int = 0
    n_closed: int = 0
    n_uncertain: int = 0
    detail: str = ""
    min_ear: float | None = None  # 闭眼者中最低的 EAR，越小闭得越彻底
    annotated_path: Path | None = None
    sorted_path: Path | None = None  # 分拣后的原图位置


@dataclass
class BatchSummary:
    out_dir: Path
    csv_path: Path | None = None
    items: list[BatchItem] = field(default_factory=list)
    engine: str = ""
    elapsed: float = 0.0

    def count(self, status: str) -> int:
        return sum(1 for it in self.items if it.status == status)

    @property
    def sorted_items(self) -> list[BatchItem]:
        """疑似排最前，疑似内部按"闭得最彻底"（最低 EAR）升序，便于优先复核。"""
        return sorted(self.items, key=lambda it: (
            STATUS_ORDER.get(it.status, 9),
            it.min_ear if it.min_ear is not None else 9.0,
            str(it.path),
        ))


def default_workers() -> int:
    """默认并行进程数：引擎内部已多线程，进程太多反而互相抢核。"""
    return min(4, max(1, (os.cpu_count() or 4) // 2))


def _min_closed_ear(result: PhotoResult) -> float | None:
    """闭眼者中最低的 EAR（用于按严重程度排序）。"""
    ears = [
        e.ear
        for f in result.faces if f.state == STATE_CLOSED
        for e in (f.left_eye, f.right_eye)
        if e is not None and e.closed and e.ear is not None
    ]
    return min(ears) if ears else None


def _face_detail(result: PhotoResult) -> str:
    parts = []
    for i, f in enumerate(result.faces, start=1):
        s = f"#{i}{f.state}"
        if f.reason:
            s += f"({f.reason})"
        parts.append(s)
    return " ".join(parts)


def _process_one(
    engine, path: Path, folder: Path, ann_dir: Path | None,
    threshold: float, strict: bool, ann_scope: str = ANN_CLOSED,
) -> BatchItem:
    """处理单张照片：读取 -> 分析 -> 写标注图。在主进程或子进程中调用。"""
    bgr = imread(path)
    if bgr is None:
        return BatchItem(path=path, status="读取失败")
    result = engine.analyze(bgr, threshold=threshold, strict=strict)
    item = BatchItem(
        path=path,
        status=result.status,
        n_faces=len(result.faces),
        n_closed=result.n_closed,
        n_uncertain=result.n_uncertain,
        detail=_face_detail(result),
        min_ear=_min_closed_ear(result),
    )
    need_ann = ann_dir is not None and (
        ann_scope == ANN_ALL
        or (ann_scope == ANN_CLOSED and result.status in (STATUS_SURE, STATUS_SUSPECT))
    )
    if need_ann:
        # 先缩到输出尺寸再画标注（在 20MP 原图上画完再缩，白白多花几倍时间）
        h, w = bgr.shape[:2]
        s = min(1.0, ANN_MAX_SIDE / max(h, w))
        if s < 1.0:
            small = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        else:
            small = bgr
        ann = annotate(small, result, scale=s)
        # 用相对路径拼名，避免子目录同名文件互相覆盖
        rel = path.relative_to(folder)
        ann_name = "_".join(rel.parts)
        ann_path = ann_dir / f"{Path(ann_name).stem}_标注.jpg"
        ok, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, ANN_JPEG_QUALITY])
        if ok:
            buf.tofile(str(ann_path))
            item.annotated_path = ann_path
    return item


# ---- 多进程 worker（每个子进程一份引擎，spawn 安全） ----
_W_ENGINE = None
_W_CFG: dict = {}


def _worker_init(folder: str, ann_dir: str | None, threshold: float, strict: bool,
                 ann_scope: str):
    global _W_ENGINE, _W_CFG
    os.environ.setdefault("GLOG_minloglevel", "2")  # 压掉 mediapipe 的启动日志
    _W_ENGINE = get_engine()
    _W_CFG = dict(
        folder=Path(folder),
        ann_dir=Path(ann_dir) if ann_dir else None,
        threshold=threshold,
        strict=strict,
        ann_scope=ann_scope,
    )


def _worker_run(path_str: str) -> BatchItem:
    return _process_one(_W_ENGINE, Path(path_str), **_W_CFG)


def _sort_original(item: BatchItem, out_dir: Path, mode: str) -> None:
    """把原图按结果复制/移动到分类子文件夹，重名自动加序号。"""
    dst_dir = out_dir / item.status
    dst_dir.mkdir(exist_ok=True)
    dst = dst_dir / item.path.name
    n = 1
    while dst.exists():
        dst = dst_dir / f"{item.path.stem}_{n}{item.path.suffix}"
        n += 1
    try:
        if mode == SORT_MOVE:
            shutil.move(str(item.path), str(dst))
        else:
            shutil.copy2(item.path, dst)
        item.sorted_path = dst
    except Exception:
        pass


def run_batch(
    folder: str | Path,
    out_dir: str | Path | None = None,
    threshold: float = DEFAULT_EAR_THRESHOLD,
    strict: bool = False,
    recursive: bool = True,
    ann_scope: str = ANN_CLOSED,
    sort_mode: str = SORT_COPY,
    workers: int = 0,
    engine=None,
    progress: Callable[[int, int, str], None] | None = None,
) -> BatchSummary:
    """批量检测一个文件夹。

    ann_scope: 仅闭眼照片 / 全部 / 不生成 —— 标注图的生成范围。
    sort_mode: 复制 / 移动 / 不分拣 —— 把原图按结果放进 out_dir 下的分类子文件夹。
    workers:   并行进程数，0 = 自动（CPU 核数一半，上限 4），1 = 单进程。
    progress(done, total, filename) 用于上报进度。
    """
    import time
    t0 = time.time()

    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"不是有效文件夹: {folder}")
    out_dir = Path(out_dir) if out_dir else folder / "筛查结果"
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = None
    if ann_scope != ANN_NONE:
        ann_dir = out_dir / "标注图"
        ann_dir.mkdir(exist_ok=True)

    files = list(iter_images(folder, recursive=recursive))
    # 跳过输出目录（含历史运行留下的）里的图，避免重复检测标注图/分拣副本
    skip_names = {"标注图", STATUS_SURE, STATUS_SUSPECT, STATUS_NORMAL, STATUS_NO_FACE}
    _dir_is_output: dict[Path, bool] = {}

    def _in_output(p: Path) -> bool:
        """文件的任一上级目录（到 folder 为止）是输出目录则跳过。"""
        for d in p.parents:
            if d == folder:
                break
            cached = _dir_is_output.get(d)
            if cached is None:
                cached = d.name in skip_names or (d / "检测报告.csv").exists()
                _dir_is_output[d] = cached
            if cached:
                return True
        return False

    files = [p for p in files if out_dir not in p.parents and not _in_output(p)]
    total = len(files)
    if workers <= 0:
        workers = default_workers()
    workers = min(workers, max(1, total))

    items: list[BatchItem | None] = [None] * total
    engine_name = ""

    if workers > 1:
        # 多进程：子进程各自建引擎；首张图前有几秒进程启动开销，量大时划算
        engine_name = f"mediapipe x{workers}进程"
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(str(folder), str(ann_dir) if ann_dir else None, threshold, strict,
                      ann_scope),
        ) as ex:
            futures = {ex.submit(_worker_run, str(p)): i for i, p in enumerate(files)}
            done = 0
            for fut in as_completed(futures):
                i = futures[fut]
                items[i] = fut.result()
                done += 1
                if progress:
                    progress(done, total, files[i].name)
    else:
        own_engine = engine is None
        if own_engine:
            engine = get_engine()
        engine_name = engine.name
        try:
            for i, path in enumerate(files):
                if progress:
                    progress(i, total, path.name)
                items[i] = _process_one(engine, path, folder, ann_dir, threshold, strict,
                                        ann_scope)
            if progress:
                progress(total, total, "完成")
        finally:
            if own_engine:
                engine.close()

    summary = BatchSummary(out_dir=out_dir, engine=engine_name)
    summary.items = [it for it in items if it is not None]

    # 分拣原图（主进程串行做，避免并发移动出问题）
    if sort_mode in (SORT_COPY, SORT_MOVE):
        for it in summary.items:
            _sort_original(it, out_dir, sort_mode)

    # CSV 报告（utf-8-sig 让 Excel 正常显示中文）
    csv_path = out_dir / "检测报告.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["文件名", "路径", "状态", "人脸数", "闭眼数", "不确定数",
                         "最低EAR", "详情", "标注图", "分拣位置"])
        for it in summary.sorted_items:
            writer.writerow([
                it.path.name, str(it.path), it.status, it.n_faces,
                it.n_closed, it.n_uncertain,
                f"{it.min_ear:.3f}" if it.min_ear is not None else "",
                it.detail,
                str(it.annotated_path) if it.annotated_path else "",
                str(it.sorted_path) if it.sorted_path else "",
            ])
    summary.csv_path = csv_path
    summary.elapsed = time.time() - t0
    return summary
