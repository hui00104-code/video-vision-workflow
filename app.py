from __future__ import annotations

import math
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import re
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi import Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


APP_DIR = Path(__file__).parent
MAX_VIDEO_BYTES = 2 * 1024 * 1024 * 1024
DATA_DIR = APP_DIR / "data"
RUNS_DIR = DATA_DIR / "runs"
HISTORY_FILE = DATA_DIR / "history.json"

RUNS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Video Quality Inspector")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")
app.mount("/runs", StaticFiles(directory=RUNS_DIR), name="runs")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((APP_DIR / "templates" / "index.html").read_text(encoding="utf-8"), media_type="text/html; charset=utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/history")
def get_history() -> dict[str, Any]:
    return {"items": load_history()}


@app.post("/api/inspect_videos")
async def inspect_videos(videos: list[UploadFile] = File(...)) -> JSONResponse:
    if not videos:
        raise HTTPException(status_code=400, detail="请至少上传一个视频。")

    results: list[dict[str, Any]] = []
    for video in videos:
        if not video.content_type or not video.content_type.startswith("video/"):
            results.append(make_error_result(video.filename or "unknown", "不是 video/* 类型文件。"))
            continue

        suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
        total_size = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = Path(tmp.name)
            try:
                while chunk := await video.read(1024 * 1024):
                    total_size += len(chunk)
                    if total_size > MAX_VIDEO_BYTES:
                        raise HTTPException(status_code=413, detail="单个视频不能超过 2GB。")
                    tmp.write(chunk)
            finally:
                await video.close()

        try:
            results.append(inspect_one_video(temp_path, video.filename or temp_path.name, total_size))
        except Exception as exc:
            results.append(make_error_result(video.filename or temp_path.name, str(exc), total_size))
        finally:
            temp_path.unlink(missing_ok=True)

    summary = summarize_results(results)
    return JSONResponse({"summary": summary, "items": results})


@app.post("/api/analyze_compare")
async def analyze_video_compare(
    video: UploadFile = File(...),
    api_url: str = Form("https://aihubmix.com/v1"),
    api_key: str = Form(""),
    prompt: str = Form("请对该视频进行视觉理解分析，输出摘要、关键场景、对象、行为与风险点。"),
    model_a: str = Form("doubao-seed-2-0-pro-260215"),
    model_b: str = Form("gemini-3.5-flash"),
    model_c: str = Form("qwen3-vl-30b-a3b-instruct"),
) -> JSONResponse:
    return await analyze_with_models(
        video=video,
        api_url=api_url,
        api_key=api_key,
        prompt=prompt,
        models=[
            ("Doubao Seed 2.0 Pro", model_a),
            ("Gemini 3.5 Flash", model_b),
            ("Qwen VL", model_c),
        ],
    )


@app.post("/api/analyze_single")
async def analyze_video_single(
    video: UploadFile = File(...),
    api_url: str = Form("https://aihubmix.com/v1"),
    api_key: str = Form(""),
    prompt: str = Form("请对该视频进行视觉理解分析，输出摘要、关键场景、对象、行为与风险点。"),
    model_label: str = Form("自定义模型"),
    model: str = Form("qwen3-vl-30b-a3b-instruct"),
) -> JSONResponse:
    return await analyze_with_models(
        video=video,
        api_url=api_url,
        api_key=api_key,
        prompt=prompt,
        models=[(model_label.strip() or "自定义模型", model)],
    )


async def analyze_with_models(
    *,
    video: UploadFile,
    api_url: str,
    api_key: str,
    prompt: str,
    models: list[tuple[str, str]],
) -> JSONResponse:
    started_at = time.perf_counter()
    resolved_api_url = api_url.strip() or "https://aihubmix.com/v1"
    resolved_api_key = api_key.strip()

    if not resolved_api_key:
        raise HTTPException(status_code=400, detail="请填写 AIHubMix API Key。")

    if not video.content_type or not video.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="请上传 video/* 类型的视频文件。")

    suffix = Path(video.filename or "upload.mp4").suffix or ".mp4"
    total_size = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_path = Path(tmp.name)
        try:
            while chunk := await video.read(1024 * 1024):
                total_size += len(chunk)
                if total_size > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="单个视频不能超过 2GB。")
                tmp.write(chunk)
        finally:
            await video.close()

    try:
        run_id = make_run_id()
        frames = extract_video_frames(temp_path)
        frame_images = save_frame_images(run_id, frames)
        results = run_model_comparison(
            api_url=resolved_api_url,
            api_key=resolved_api_key,
            prompt=prompt,
            frames=frames,
            models=models,
        )
    finally:
        temp_path.unlink(missing_ok=True)

    elapsed_ms = round((time.perf_counter() - started_at) * 1000)
    workflow = {
        "uploaded": True,
        "frames_extracted": True,
        "models_called": len(results),
        "elapsed_ms": elapsed_ms,
    }
    video_info = {
        "filename": video.filename,
        "content_type": video.content_type,
        "size_bytes": total_size,
    }
    record = save_run_record(
        run_id=run_id,
        prompt=prompt,
        video=video_info,
        workflow=workflow,
        frame_images=frame_images,
        results=results,
    )
    return JSONResponse(
        {
            "run_id": run_id,
            "workflow": workflow,
            "video": video_info,
            "frame_count": len(frames),
            "frame_images": frame_images,
            "results": results,
            "history_record": record,
        }
    )


def inspect_one_video(path: Path, filename: str, size_bytes: int) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("无法解码视频，请确认格式或编码。")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()

    if width <= 0 or height <= 0:
        raise ValueError("无法读取视频分辨率。")

    duration_seconds = frame_count / fps if fps > 0 and frame_count > 0 else 0
    aspect = aspect_ratio(width, height)
    megapixels = round(width * height / 1_000_000, 2)
    quality = score_quality(width, height, fps, duration_seconds)

    return {
        "filename": filename,
        "status": "ok",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1024 / 1024, 2),
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "megapixels": megapixels,
        "aspect_ratio": aspect,
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_seconds": round(duration_seconds, 2),
        "duration_display": format_duration(duration_seconds),
        "quality_score": quality["score"],
        "quality_label": quality["label"],
        "quality_reasons": quality["reasons"],
        "keep_recommendation": quality["keep"],
    }


def make_error_result(filename: str, error: str, size_bytes: int = 0) -> dict[str, Any]:
    return {
        "filename": filename,
        "status": "error",
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1024 / 1024, 2),
        "error": error,
        "quality_score": 0,
        "quality_label": "无法评估",
        "keep_recommendation": "剔除",
    }


def aspect_ratio(width: int, height: int) -> str:
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}" if divisor else "--"


def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    minutes, sec = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{sec:02d}"
    return f"{minutes}:{sec:02d}"


def score_quality(width: int, height: int, fps: float, duration_seconds: float) -> dict[str, Any]:
    score = 100
    reasons: list[str] = []

    short_side = min(width, height)
    long_side = max(width, height)

    if short_side < 720:
        score -= 35
        reasons.append("短边低于 720px")
    elif short_side < 1080:
        score -= 12
        reasons.append("短边低于 1080px")
    else:
        reasons.append("分辨率达到高清标准")

    if fps and fps < 24:
        score -= 20
        reasons.append("帧率低于 24fps")
    elif fps >= 24:
        reasons.append("帧率可用")

    if duration_seconds <= 0:
        score -= 20
        reasons.append("无法读取时长")
    elif duration_seconds < 2:
        score -= 15
        reasons.append("时长短于 2 秒")
    elif duration_seconds > 600:
        score -= 5
        reasons.append("时长超过 10 分钟")
    else:
        reasons.append("时长正常")

    if long_side / max(short_side, 1) > 2.4:
        score -= 8
        reasons.append("画幅过宽或过窄")

    score = max(0, min(100, score))
    if score >= 85:
        label = "优质"
        keep = "保留"
    elif score >= 65:
        label = "可用"
        keep = "复核"
    else:
        label = "低质"
        keep = "剔除"

    return {"score": score, "label": label, "reasons": reasons, "keep": keep}


def summarize_results(items: list[dict[str, Any]]) -> dict[str, Any]:
    ok_items = [item for item in items if item.get("status") == "ok"]
    return {
        "total": len(items),
        "ok": len(ok_items),
        "errors": len(items) - len(ok_items),
        "keep": sum(1 for item in ok_items if item.get("keep_recommendation") == "保留"),
        "review": sum(1 for item in ok_items if item.get("keep_recommendation") == "复核"),
        "drop": sum(1 for item in items if item.get("keep_recommendation") == "剔除"),
    }


def extract_video_frames(video_path: Path) -> list[str]:
    frame_count = int(os.getenv("VIDEO_FRAME_COUNT", "6")) if "os" in globals() else 6
    max_width = int(os.getenv("VIDEO_FRAME_MAX_WIDTH", "960")) if "os" in globals() else 960

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise HTTPException(status_code=400, detail="无法读取视频文件，请确认文件格式可解码。")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        capture.release()
        raise HTTPException(status_code=400, detail="无法从视频中读取帧，请尝试换用 MP4/H.264 等常见格式。")

    indices = [round(i * (total_frames - 1) / max(frame_count - 1, 1)) for i in range(frame_count)]
    frames: list[str] = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok or frame is None:
            continue

        height, width = frame.shape[:2]
        if width > max_width:
            ratio = max_width / width
            frame = cv2.resize(frame, (max_width, max(1, int(height * ratio))), interpolation=cv2.INTER_AREA)

        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            frames.append(base64.b64encode(buffer.tobytes()).decode("ascii"))

    capture.release()
    if not frames:
        raise HTTPException(status_code=400, detail="视频抽帧失败，无法生成视觉理解输入。")
    return frames


def run_model_comparison(
    *,
    api_url: str,
    api_key: str,
    prompt: str,
    frames: list[str],
    models: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    indexed_results: dict[int, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(3, len(models))) as executor:
        future_map = {
            executor.submit(compare_one_model, index, label, model, api_url, api_key, prompt, frames): index
            for index, (label, model) in enumerate(models)
        }
        for future in as_completed(future_map):
            index = future_map[future]
            indexed_results[index] = future.result()
    return [indexed_results[index] for index in sorted(indexed_results)]


def compare_one_model(
    index: int,
    label: str,
    model: str,
    api_url: str,
    api_key: str,
    prompt: str,
    frames: list[str],
) -> dict[str, Any]:
    normalized_model = normalize_model_id(model)
    started = datetime.now().astimezone()
    started_perf = time.perf_counter()
    result: dict[str, Any] = {
        "index": index,
        "label": label,
        "model": normalized_model,
        "started_at": started.isoformat(timespec="seconds"),
        "started_display": started.strftime("%m/%d %H:%M:%S"),
        "frames_sent": len(frames),
    }
    try:
        api_result = call_aihubmix_openai_with_frames(
            api_url=api_url,
            api_key=api_key,
            model=normalized_model,
            prompt=prompt,
            frames=frames,
        )
        result["status"] = "success"
        result["text"] = markdown_to_plain_text(extract_result_text(api_result))
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)

    ended = datetime.now().astimezone()
    result["completed_at"] = ended.isoformat(timespec="seconds")
    result["completed_display"] = ended.strftime("%m/%d %H:%M:%S")
    result["elapsed_ms"] = round((time.perf_counter() - started_perf) * 1000)
    result["elapsed_seconds"] = round(result["elapsed_ms"] / 1000, 1)
    return result


def call_aihubmix_openai_with_frames(
    *,
    api_url: str,
    api_key: str,
    model: str,
    prompt: str,
    frames: list[str],
) -> dict[str, Any]:
    endpoint = build_aihubmix_openai_endpoint(api_url)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for frame in frames:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame}"}})

    response = requests.post(
        endpoint,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model.strip() or "qwen3-vl-30b-a3b-instruct", "messages": [{"role": "user", "content": content}]},
        timeout=180,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"AIHubMix API 调用失败：{summarize_api_error(response)}")

    data = response.json()
    text = extract_openai_text(data)
    return {"text": text, "raw": data, "frames_sent": len(frames)}


def build_aihubmix_openai_endpoint(api_url: str) -> str:
    base = (api_url or "https://aihubmix.com/v1").strip()
    if base.rstrip("/").endswith("/chat/completions"):
        return base
    return f"{base.rstrip('/')}/chat/completions"


def extract_openai_text(data: Any) -> str:
    if not isinstance(data, dict):
        return ""
    texts: list[str] = []
    for choice in data.get("choices", []):
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
    return "\n".join(texts)


def extract_result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return ""
    for key in ("text", "summary", "result"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raw = result.get("raw")
    return extract_openai_text(raw) if isinstance(raw, dict) else ""


def normalize_model_id(model: str) -> str:
    value = model.strip()
    if not value:
        return "qwen3-vl-30b-a3b-instruct"
    key = value.lower().replace(" ", "").replace("_", "-")
    aliases = {
        "qwen3.627b": "qwen3.6-27b",
        "qwen3vl30b": "qwen3-vl-30b-a3b-instruct",
        "qwen3-vl-30b": "qwen3-vl-30b-a3b-instruct",
        "qwen-vl": "qwen3-vl-30b-a3b-instruct",
        "doubaoseed2.0pro": "doubao-seed-2-0-pro-260215",
        "doubao-seed-2.0-pro": "doubao-seed-2-0-pro-260215",
        "doubao-seed-2-0-pro": "doubao-seed-2-0-pro-260215",
        "gemini3.5flash": "gemini-3.5-flash",
        "gemini35flash": "gemini-3.5-flash",
    }
    return aliases.get(key, value)


def markdown_to_plain_text(text: str) -> str:
    value = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"```[a-zA-Z0-9_-]*\n([\s\S]*?)```", r"\1", value)
    value = re.sub(r"`([^`]+)`", r"\1", value)
    value = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"^\s{0,3}#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*[-*+]\s+", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*\d+\.\s+", "", value, flags=re.MULTILINE)
    value = re.sub(r"(\*\*|__)(.*?)\1", r"\2", value)
    value = re.sub(r"(\*|_)(.*?)\1", r"\2", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def make_run_id() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")


def save_frame_images(run_id: str, frames: list[str]) -> list[dict[str, Any]]:
    frames_dir = RUNS_DIR / run_id / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    for index, frame_b64 in enumerate(frames, start=1):
        filename = f"frame_{index:02d}.jpg"
        path = frames_dir / filename
        path.write_bytes(base64.b64decode(frame_b64))
        saved.append({"index": index, "filename": filename, "url": f"/runs/{run_id}/frames/{filename}"})
    return saved


def save_run_record(
    *,
    run_id: str,
    prompt: str,
    video: dict[str, Any],
    workflow: dict[str, Any],
    frame_images: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    created = datetime.now().astimezone()
    record = {
        "run_id": run_id,
        "created_at": created.isoformat(timespec="seconds"),
        "created_display": created.strftime("%m/%d %H:%M:%S"),
        "prompt": prompt,
        "video": video,
        "workflow": workflow,
        "frame_count": len(frame_images),
        "frame_images": frame_images,
        "results": results,
    }
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    history = load_history()
    history.insert(0, compact_history_record(record))
    history = history[:50]
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return record


def compact_history_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": record["run_id"],
        "created_at": record["created_at"],
        "created_display": record["created_display"],
        "prompt": record["prompt"],
        "video": record["video"],
        "workflow": record["workflow"],
        "frame_count": record["frame_count"],
        "frame_images": record["frame_images"],
        "results": record["results"],
    }


def load_history() -> list[dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def summarize_api_error(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:1200]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        return str(payload.get("message") or payload.get("detail") or payload)
    return str(payload)
