"""夏令营照片闭眼批量初筛系统 - 核心包"""
from .detector import (
    EyeInfo,
    FaceResult,
    PhotoResult,
    STATE_CLOSED,
    STATE_OPEN,
    STATE_UNCERTAIN,
    STATUS_SURE,
    STATUS_SUSPECT,
    STATUS_NORMAL,
    STATUS_NO_FACE,
    get_engine,
)
from .annotate import annotate
from .batch import run_batch, BatchItem, BatchSummary

__all__ = [
    "EyeInfo",
    "FaceResult",
    "PhotoResult",
    "STATE_CLOSED",
    "STATE_OPEN",
    "STATE_UNCERTAIN",
    "STATUS_SURE",
    "STATUS_SUSPECT",
    "STATUS_NORMAL",
    "STATUS_NO_FACE",
    "get_engine",
    "annotate",
    "run_batch",
    "BatchItem",
    "BatchSummary",
]
