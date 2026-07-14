# 视频质检与视觉理解

一个 FastAPI Web 应用，包含两个功能：

- 批量质检：批量上传视频，读取分辨率、时长、宽高比、FPS、文件大小，并给出保留/复核/剔除建议。
- 视觉理解：抽帧后调用 AIHubMix OpenAI 兼容接口，支持三模型并行、单模型运行、历史记录和抽帧图片保存。

## 本地运行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

打开：

```text
http://127.0.0.1:8000
```

## 部署说明

这个项目是 Python 后端应用，不能直接用 GitHub Pages 托管。推荐流程：

1. 推送到 GitHub 仓库。
2. 在 Render、Railway、Fly.io 等支持 Docker/Python Web 服务的平台导入该仓库。
3. 使用 `Dockerfile` 或 `render.yaml` 部署。

Render 会使用：

```text
uvicorn app:app --host 0.0.0.0 --port $PORT
```

## 数据保存

视觉理解的历史数据默认保存在本地容器文件系统：

```text
data/runs/<run_id>/frames/
data/runs/<run_id>/record.json
data/history.json
```

注意：免费云平台的本地文件系统可能会在重启后丢失。如需长期保存，需要接入对象存储或数据库。

