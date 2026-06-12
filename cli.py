"""命令行批量检测工具

用法:
    python cli.py D:\\photos\\夏令营第一天
    python cli.py D:\\photos --out D:\\结果 --threshold 0.2 --strict --move --workers 4
"""
from __future__ import annotations

import argparse
import sys

from eyescreen import run_batch
from eyescreen.batch import ANN_ALL, ANN_CLOSED, ANN_NONE, SORT_COPY, SORT_MOVE, SORT_NONE
from eyescreen.detector import (
    DEFAULT_EAR_THRESHOLD,
    STATUS_NO_FACE,
    STATUS_NORMAL,
    STATUS_SURE,
    STATUS_SUSPECT,
)


def main():
    ap = argparse.ArgumentParser(description="夏令营照片闭眼批量初筛")
    ap.add_argument("folder", help="照片文件夹路径")
    ap.add_argument("--out", default=None, help="结果输出目录（默认在照片文件夹下建\"筛查结果\"）")
    ap.add_argument("--threshold", type=float, default=DEFAULT_EAR_THRESHOLD,
                    help=f"EAR 闭眼阈值，默认 {DEFAULT_EAR_THRESHOLD}")
    ap.add_argument("--strict", action="store_true",
                    help="严格模式：侧脸/模糊/过小等\"不确定\"也算疑似")
    ap.add_argument("--no-recursive", action="store_true", help="不遍历子文件夹")
    ap.add_argument("--annotate", choices=["closed", "all", "none"], default="closed",
                    help="标注图范围：closed=仅闭眼相关照片（默认），all=全部，none=不生成")
    ap.add_argument("--no-sort", action="store_true", help="不按结果分拣原图（默认复制分拣）")
    ap.add_argument("--move", action="store_true",
                    help="分拣时移动原图而不是复制（会改动原文件夹，谨慎使用）")
    ap.add_argument("--workers", type=int, default=0,
                    help="并行进程数，0=自动（CPU 核数一半，上限 4），1=单进程")
    args = ap.parse_args()

    if args.no_sort:
        sort_mode = SORT_NONE
    elif args.move:
        sort_mode = SORT_MOVE
    else:
        sort_mode = SORT_COPY
    ann_scope = {"closed": ANN_CLOSED, "all": ANN_ALL, "none": ANN_NONE}[args.annotate]

    def on_progress(done, total, name):
        bar = f"[{done}/{total}] {name}"
        print(f"\r{bar:<70}", end="", flush=True)

    try:
        summary = run_batch(
            args.folder, out_dir=args.out, threshold=args.threshold,
            strict=args.strict, recursive=not args.no_recursive,
            ann_scope=ann_scope, sort_mode=sort_mode,
            workers=args.workers, progress=on_progress,
        )
    except NotADirectoryError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 60)
    print(f"共 {len(summary.items)} 张照片，用时 {summary.elapsed:.1f} 秒"
          f"（{len(summary.items) / summary.elapsed:.1f} 张/秒，引擎: {summary.engine}）"
          if summary.elapsed > 0 else f"共 {len(summary.items)} 张照片")
    n_sure = summary.count(STATUS_SURE)
    n_sus = summary.count(STATUS_SUSPECT)
    print(f"  确定闭眼     : {n_sure}  (可直接排除，无需复核)")
    print(f"  疑似闭眼     : {n_sus}  (需人工复核)")
    print(f"  正常         : {summary.count(STATUS_NORMAL)}")
    print(f"  未检测到人脸 : {summary.count(STATUS_NO_FACE)}")
    print(f"  读取失败     : {summary.count('读取失败')}")
    if summary.items:
        print(f"  >> 只需人工看 {n_sus} 张（占 {n_sus / len(summary.items) * 100:.0f}%）")
    print("-" * 60)
    suspects = [it for it in summary.sorted_items if it.status == STATUS_SUSPECT]
    if suspects:
        print("需复核的疑似闭眼照片:")
        for it in suspects:
            print(f"  {it.path}  ({it.detail})")
    print("-" * 60)
    print(f"报告: {summary.csv_path}")
    print(f"结果目录: {summary.out_dir}")


if __name__ == "__main__":
    main()
