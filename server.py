"""夏令营照片闭眼批量初筛系统 - FastAPI 后端

运行: python server.py        （服务 Vue 前端构建产物 + REST API）
开发: uvicorn server:app --reload --port 8000
"""
from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path

# 本机配置了系统代理时，对 localhost 的请求会被代理拦截
os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,0.0.0.0")
os.environ.setdefault("no_proxy", "localhost,127.0.0.1,0.0.0.0")

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from eyescreen import annotate, get_engine, run_batch
from eyescreen.batch import (
    ANN_ALL,
    ANN_CLOSED,
    ANN_NONE,
    SORT_COPY,
    SORT_MOVE,
    SORT_NONE,
    BatchSummary,
    default_workers,
)
from eyescreen.detector import (
    DEFAULT_EAR_THRESHOLD,
    STATUS_NO_FACE,
    STATUS_NORMAL,
    STATUS_SURE,
    STATUS_SUSPECT,
)

app = FastAPI(title="闭眼照片批量初筛")

ENGINE = get_engine()
ENGINE_LOCK = threading.Lock()  # 单张检测共用引擎，串行化保护

# ---- 批量任务状态（内存级，单机单用户够用） ----
TASKS: dict[str, dict] = {}


class BatchRequest(BaseModel):
    folder: str
    out_dir: str = ""
    threshold: float = DEFAULT_EAR_THRESHOLD
    strict: bool = False
    recursive: bool = True
    sort_mode: str = SORT_COPY
    ann_scope: str = ANN_CLOSED
    workers: int = 0


def _summary_json(summary: BatchSummary) -> dict:
    return {
        "engine": summary.engine,
        "elapsed": round(summary.elapsed, 1),
        "total": len(summary.items),
        "counts": {
            "sure": summary.count(STATUS_SURE),
            "suspect": summary.count(STATUS_SUSPECT),
            "normal": summary.count(STATUS_NORMAL),
            "noFace": summary.count(STATUS_NO_FACE),
            "failed": summary.count("读取失败"),
        },
        "outDir": str(summary.out_dir),
        "csvPath": str(summary.csv_path) if summary.csv_path else "",
        "items": [
            {
                "name": it.path.name,
                "path": str(it.path),
                "status": it.status,
                "nFaces": it.n_faces,
                "nClosed": it.n_closed,
                "nUncertain": it.n_uncertain,
                "minEar": it.min_ear,
                "detail": it.detail,
                "annotatedPath": str(it.annotated_path) if it.annotated_path else "",
            }
            for it in summary.sorted_items
        ],
    }


def _run_batch_task(task_id: str, req: BatchRequest):
    task = TASKS[task_id]

    def on_progress(done: int, total: int, name: str):
        task.update(done=done, total=total, current=name)

    try:
        summary = run_batch(
            req.folder,
            out_dir=req.out_dir or None,
            threshold=req.threshold,
            strict=req.strict,
            recursive=req.recursive,
            sort_mode=req.sort_mode,
            ann_scope=req.ann_scope,
            workers=req.workers,
            progress=on_progress,
        )
        task.update(state="done", result=_summary_json(summary))
    except Exception as e:  # noqa: BLE001 把错误展示给前端
        task.update(state="error", error=str(e))


# ---------- API ----------
@app.get("/api/config")
def api_config():
    return {
        "engine": ENGINE.name,
        "defaultThreshold": DEFAULT_EAR_THRESHOLD,
        "defaultWorkers": default_workers(),
        "maxWorkers": max(1, os.cpu_count() or 4),
        "sortModes": [SORT_COPY, SORT_MOVE, SORT_NONE],
        "annScopes": [ANN_CLOSED, ANN_ALL, ANN_NONE],
    }


@app.post("/api/detect-single")
async def api_detect_single(
    file: UploadFile = File(...),
    threshold: float = Form(DEFAULT_EAR_THRESHOLD),
    strict: bool = Form(False),
):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "无法解码图片")
    with ENGINE_LOCK:
        result = ENGINE.analyze(img, threshold=threshold, strict=strict)
    ann = annotate(img, result)
    h, w = ann.shape[:2]
    if max(h, w) > 2000:
        s = 2000 / max(h, w)
        ann = cv2.resize(ann, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 88])
    import base64

    faces = []
    for i, f in enumerate(result.faces, start=1):
        eyes = []
        for eye in (f.left_eye, f.right_eye):
            eyes.append({
                "ear": eye.ear if eye else None,
                "blink": eye.blink if eye else None,
                "closed": eye.closed if eye else None,
            })
        faces.append({
            "index": i,
            "state": f.state,
            "definite": f.definite,
            "reason": f.reason,
            "leftEye": eyes[0],
            "rightEye": eyes[1],
        })
    return {
        "status": result.status,
        "engine": result.engine,
        "nFaces": len(result.faces),
        "nClosed": result.n_closed,
        "nUncertain": result.n_uncertain,
        "faces": faces,
        "annotated": "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
    }


@app.post("/api/batch/start")
def api_batch_start(req: BatchRequest):
    folder = req.folder.strip().strip('"')
    if not folder or not Path(folder).is_dir():
        raise HTTPException(400, "请填写有效的照片文件夹路径")
    req.folder = folder
    req.out_dir = req.out_dir.strip().strip('"')
    task_id = uuid.uuid4().hex[:12]
    TASKS[task_id] = {"state": "running", "done": 0, "total": 0, "current": ""}
    threading.Thread(target=_run_batch_task, args=(task_id, req), daemon=True).start()
    return {"taskId": task_id}


@app.get("/api/batch/status/{task_id}")
def api_batch_status(task_id: str):
    task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(404, "任务不存在")
    return task


@app.get("/api/image")
def api_image(path: str):
    """读取标注图/原图。只允许图片扩展名，防任意文件读取。"""
    p = Path(path)
    if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        raise HTTPException(403, "仅允许读取图片文件")
    if not p.is_file():
        raise HTTPException(404, "文件不存在")
    # 大图按需缩到 1600 再回传，缩略列表加载更快
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return FileResponse(str(p))
    h, w = img.shape[:2]
    if max(h, w) > 1600:
        s = 1600 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/csv")
def api_csv(path: str):
    p = Path(path)
    if p.name != "检测报告.csv" or not p.is_file():
        raise HTTPException(404, "报告不存在")
    return FileResponse(str(p), filename="检测报告.csv", media_type="text/csv")


# ---------- 前端静态文件（Vue 构建产物） ----------
DIST = Path(__file__).parent / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(DIST), html=True), name="frontend")
else:
    @app.get("/")
    def no_frontend():
        return JSONResponse({
            "message": "前端未构建。先执行: cd frontend && npm install && npm run build",
            "api": "API 本身可用，文档见 /docs",
        })


if __name__ == "__main__":
    import webbrowser

    import uvicorn

    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
