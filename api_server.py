import os
import secrets
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ROOT / "ckpts"))).resolve()
API_TOKEN = os.getenv("HUNYUAN_API_TOKEN", "")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

app = FastAPI(title="HunyuanVideo-1.5 GPU API", version="1.0.0")


def verify_token(x_api_key: Optional[str]):
    if not API_TOKEN:
        raise HTTPException(status_code=500, detail="HUNYUAN_API_TOKEN is not configured on the GPU server.")
    if not x_api_key or not secrets.compare_digest(x_api_key, API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid API key.")


@app.get("/health")
def health(x_api_key: Optional[str] = Header(default=None)):
    verify_token(x_api_key)
    return {
        "status": "ok",
        "model_path_exists": MODEL_PATH.exists(),
        "model_path": str(MODEL_PATH),
    }


@app.post("/generate")
def generate(
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    resolution: str = Form("480p"),
    aspect_ratio: str = Form("16:9"),
    video_length: int = Form(81),
    seed: int = Form(123),
    image: Optional[UploadFile] = File(default=None),
    x_api_key: Optional[str] = Header(default=None),
):
    verify_token(x_api_key)

    if not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt is required.")
    if resolution not in {"480p", "720p"}:
        raise HTTPException(status_code=400, detail="Resolution must be 480p or 720p.")
    if aspect_ratio not in {"16:9", "9:16", "1:1", "4:3", "3:4"}:
        raise HTTPException(status_code=400, detail="Unsupported aspect ratio.")
    if video_length not in {49, 81, 97, 121}:
        raise HTTPException(status_code=400, detail="Unsupported frame count.")
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Model checkpoint directory not found: {MODEL_PATH}")

    with tempfile.TemporaryDirectory(prefix="hunyuan_job_") as temp_dir:
        temp = Path(temp_dir)
        output_path = temp / "generated.mp4"
        command = [
            "torchrun", "--nproc_per_node=1", "generate.py",
            "--prompt", prompt.strip(),
            "--negative_prompt", negative_prompt.strip(),
            "--resolution", resolution,
            "--model_path", str(MODEL_PATH),
            "--aspect_ratio", aspect_ratio,
            "--video_length", str(video_length),
            "--seed", str(seed),
            "--output_path", str(output_path),
            "--rewrite", "false",
            "--sr", "false",
            "--offloading", "true",
            "--group_offloading", "true",
            "--overlap_group_offloading", "false",
        ]

        if image is not None:
            if image.content_type not in ALLOWED_TYPES:
                raise HTTPException(status_code=400, detail="Image must be JPG, PNG, or WEBP.")
            image_bytes = image.file.read(MAX_UPLOAD_BYTES + 1)
            if len(image_bytes) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Image exceeds 15 MB.")
            image_path = temp / "input_image"
            image_path.write_bytes(image_bytes)
            command.extend(["--image_path", str(image_path)])
        else:
            command.extend(["--image_path", "none"])

        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=7200,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise HTTPException(status_code=504, detail="Generation exceeded the 2-hour server limit.")
        except FileNotFoundError:
            raise HTTPException(status_code=500, detail="torchrun was not found. Install the GPU requirements and PyTorch.")

        if completed.returncode != 0 or not output_path.exists():
            log = (completed.stderr or completed.stdout or "No generation log returned")[-5000:]
            raise HTTPException(status_code=500, detail=f"HunyuanVideo generation failed. Server log tail: {log}")

        # Return bytes before the temporary directory is cleaned up.
        video_bytes = output_path.read_bytes()

    # Use a temporary persistent response file so FastAPI can stream it after this function exits.
    response_dir = Path(tempfile.mkdtemp(prefix="hunyuan_response_"))
    response_file = response_dir / "generated.mp4"
    response_file.write_bytes(video_bytes)

    def cleanup():
        try:
            response_file.unlink(missing_ok=True)
            response_dir.rmdir()
        except OSError:
            pass

    return FileResponse(
        response_file,
        media_type="video/mp4",
        filename="hunyuanvideo_output.mp4",
        background=BackgroundTask(cleanup),
    )
