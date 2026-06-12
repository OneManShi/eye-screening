"""夏令营照片闭眼批量初筛系统 - Gradio 网页界面

运行: python app.py
"""
from __future__ import annotations

import os
from pathlib import Path

# 本机配置了系统代理时，gradio 对 localhost 的自检请求会被代理拦截导致启动失败
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,0.0.0.0")

import cv2
import gradio as gr

from eyescreen import annotate, get_engine, run_batch
from eyescreen.batch import (
    ANN_ALL,
    ANN_CLOSED,
    ANN_NONE,
    SORT_COPY,
    SORT_MOVE,
    SORT_NONE,
    default_workers,
)
from eyescreen.detector import (
    DEFAULT_EAR_THRESHOLD,
    STATUS_NO_FACE,
    STATUS_NORMAL,
    STATUS_SURE,
    STATUS_SUSPECT,
)

ENGINE = get_engine()

STATUS_BADGE = {
    STATUS_SURE: "🔴",
    STATUS_SUSPECT: "🟠",
    STATUS_NORMAL: "🟢",
    STATUS_NO_FACE: "⚪",
    "读取失败": "⚠️",
}


# ---------- 单张检测 ----------
def detect_single(img_rgb, threshold: float, strict: bool):
    if img_rgb is None:
        return None, "请先上传一张照片", []
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    result = ENGINE.analyze(bgr, threshold=threshold, strict=strict)
    ann = annotate(bgr, result)
    ann_rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)

    badge = STATUS_BADGE.get(result.status, "")
    md = f"## {badge} {result.status}\n\n"
    md += f"检测到 **{len(result.faces)}** 张人脸"
    if result.faces:
        md += f"，闭眼 **{result.n_closed}**，不确定 **{result.n_uncertain}**"
    md += f"（引擎: {result.engine}）"

    rows = []
    for i, f in enumerate(result.faces, start=1):
        ears = []
        for eye in (f.left_eye, f.right_eye):
            ears.append(f"{eye.ear:.3f}" if eye and eye.ear is not None else "-")
        rows.append([i, f.state, ears[0], ears[1], f.reason])
    return ann_rgb, md, rows


# ---------- 批量检测 ----------
def detect_batch(folder: str, out_dir: str, threshold: float, strict: bool,
                 recursive: bool, sort_mode: str, ann_scope: str, workers: int,
                 progress=gr.Progress()):
    folder = (folder or "").strip().strip('"')
    if not folder or not Path(folder).is_dir():
        raise gr.Error("请填写有效的照片文件夹路径")
    out_dir = (out_dir or "").strip().strip('"') or None

    def on_progress(done, total, name):
        if total:
            progress(done / total, desc=f"[{done}/{total}] {name}")

    summary = run_batch(
        folder, out_dir=out_dir, threshold=threshold, strict=strict,
        recursive=recursive, sort_mode=sort_mode, ann_scope=ann_scope,
        workers=int(workers), engine=ENGINE, progress=on_progress,
    )

    n = len(summary.items)
    speed = f"{n / summary.elapsed:.1f} 张/秒" if summary.elapsed > 0 else ""
    sorted_note = {
        SORT_COPY: "，原图副本已按结果分拣",
        SORT_MOVE: "，原图已按结果移动分拣",
    }.get(sort_mode, "")
    n_sure = summary.count(STATUS_SURE)
    n_sus = summary.count(STATUS_SUSPECT)
    md = (
        f"## 检测完成：共 {n} 张照片，用时 {summary.elapsed:.1f} 秒 {speed}\n\n"
        f"- 🔴 确定闭眼：**{n_sure}** 张（可直接排除，无需复核）\n"
        f"- 🟠 疑似闭眼：**{n_sus}** 张（边缘情况，需人工复核）\n"
        f"- 🟢 正常：**{summary.count(STATUS_NORMAL)}** 张\n"
        f"- ⚪ 未检测到人脸：**{summary.count(STATUS_NO_FACE)}** 张\n"
        f"- ⚠️ 读取失败：**{summary.count('读取失败')}** 张\n\n"
        f"**你只需要人工看 {n_sus} 张**（占 {n_sus / n * 100:.0f}%）。\n\n"
        f"结果目录：`{summary.out_dir}`（标注图 + 检测报告.csv{sorted_note}）"
        if n else "未找到照片"
    )

    gallery = []
    for it in summary.sorted_items:
        if it.annotated_path is None:
            continue
        badge = STATUS_BADGE.get(it.status, "")
        caption = f"{badge}{it.status} | {it.path.name}"
        if it.detail:
            caption += f" | {it.detail}"
        gallery.append((str(it.annotated_path), caption))
        if len(gallery) >= 200:  # 防止超大相册卡页面
            break

    table = [[STATUS_BADGE.get(it.status, "") + it.status, it.path.name,
              it.n_faces, it.n_closed, it.n_uncertain,
              f"{it.min_ear:.3f}" if it.min_ear is not None else "",
              it.detail]
             for it in summary.sorted_items]

    return md, gallery, table, str(summary.csv_path)


def build_ui():
    with gr.Blocks(title="闭眼照片批量初筛") as demo:
        gr.Markdown(
            "# 📷 夏令营照片闭眼批量初筛\n"
            "自动找出**疑似有人闭眼**的照片，供摄影师人工复核。"
            "宁可多报、不可漏报，最终去留由你决定。"
        )
        with gr.Tab("单张检测"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_img = gr.Image(type="numpy", label="上传照片")
                    s_threshold = gr.Slider(0.10, 0.30, value=DEFAULT_EAR_THRESHOLD, step=0.01,
                                            label="EAR 闭眼阈值（越大越容易判闭眼）")
                    s_strict = gr.Checkbox(label="严格模式：侧脸/模糊/过小等\"不确定\"也算疑似", value=False)
                    s_btn = gr.Button("开始检测", variant="primary")
                with gr.Column(scale=2):
                    out_img = gr.Image(label="标注结果")
                    out_md = gr.Markdown()
                    out_table = gr.Dataframe(
                        headers=["人脸#", "状态", "左眼EAR", "右眼EAR", "说明"],
                        label="逐人结果", interactive=False)
            s_btn.click(detect_single, [in_img, s_threshold, s_strict],
                        [out_img, out_md, out_table])

        with gr.Tab("批量检测（文件夹）"):
            with gr.Row():
                with gr.Column(scale=1):
                    in_folder = gr.Textbox(label="照片文件夹路径",
                                           placeholder=r"例如 D:\photos\夏令营第一天")
                    in_outdir = gr.Textbox(label="结果输出目录（留空则在照片文件夹下建\"筛查结果\"）")
                    b_threshold = gr.Slider(0.10, 0.30, value=DEFAULT_EAR_THRESHOLD, step=0.01,
                                            label="EAR 闭眼阈值")
                    b_strict = gr.Checkbox(label="严格模式", value=False)
                    b_recursive = gr.Checkbox(label="包含子文件夹", value=True)
                    b_sort = gr.Radio(
                        [SORT_COPY, SORT_MOVE, SORT_NONE], value=SORT_COPY,
                        label="原图分拣方式",
                        info="按结果放入 确定闭眼/疑似闭眼/正常/未检测到人脸 子文件夹；\"移动\"会改动原文件夹，请谨慎",
                    )
                    b_ann = gr.Radio(
                        [ANN_CLOSED, ANN_ALL, ANN_NONE], value=ANN_CLOSED,
                        label="标注图（画人脸框/眼框，复核时看谁闭眼）",
                        info="默认只给闭眼相关照片画，正常照片不画，更快",
                    )
                    b_workers = gr.Slider(
                        1, max(1, os.cpu_count() or 4), value=default_workers(), step=1,
                        label="并行进程数",
                        info="照片多时开多进程更快；首次启动每个进程有几秒加载开销",
                    )
                    b_btn = gr.Button("开始批量检测", variant="primary")
                with gr.Column(scale=2):
                    b_md = gr.Markdown()
                    b_csv = gr.File(label="检测报告 CSV")
            b_gallery = gr.Gallery(label="闭眼照片标注（确定闭眼在前，需复核的疑似在后）",
                                   columns=4, height=600)
            b_table = gr.Dataframe(
                headers=["状态", "文件名", "人脸数", "闭眼数", "不确定数", "最低EAR", "详情"],
                label="全部结果", interactive=False)
            b_btn.click(detect_batch,
                        [in_folder, in_outdir, b_threshold, b_strict, b_recursive,
                         b_sort, b_ann, b_workers],
                        [b_md, b_gallery, b_table, b_csv])

        with gr.Accordion("📖 什么算\"闭眼\"？（判定标准与阈值调法）", open=False):
            gr.Markdown(
                "**程序直接给结论，只把拿不准的留给人：**\n\n"
                "- 🔴 **确定闭眼**：有人 EAR < 0.12 或眨眼系数 > 0.80，闭得毫无悬念 → "
                "**直接排除，不用看**；\n"
                "- 🟠 **疑似闭眼**：有人介于\"确定闭\"和阈值之间（轻度眯眼、眨眼边缘） → "
                "只有这部分需要人工复核；\n"
                "- 🟢 **正常**：所有人睁眼。\n\n"
                "**判定链**：单只眼睛 EAR < 阈值（默认 0.19）或眨眼系数 > 0.55 即算闭；"
                "一个人任意一只眼闭即算闭眼；一张照片任意一人闭眼即标记。\n\n"
                "**EAR（眼睛纵横比）**= 眼睛开合高度 ÷ 眼睛宽度，与人脸大小无关："
                "正常睁眼约 0.25~0.35，完全闭眼 < 0.10。\n\n"
                "**标\"不确定\"而不硬判的情况**：后脑勺/低头只见头顶、侧脸太大、"
                "人脸太小（眼宽<9px）、眼部模糊/被手帽遮挡——这些看不到眼睛，"
                "默认不拉黑整张照片，开\"严格模式\"后进复核队列。\n\n"
                "**阈值调法**：漏报（闭眼没筛出）→ 调大如 0.21；复核量太大 → 调小如 0.16。"
                "对照标注图上每张脸的 EAR 数值找手感。"
            )
        gr.Markdown(f"当前引擎：**{ENGINE.name}**")
    return demo


if __name__ == "__main__":
    build_ui().launch(inbrowser=True, allowed_paths=["C:\\", "D:\\", "E:\\", "F:\\"])
