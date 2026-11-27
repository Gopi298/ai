import io
import os
import requests
import streamlit as st
from PIL import Image

st.set_page_config(page_title="HunyuanVideo 1.5 Studio", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#172554,#312e81); color:white; margin-bottom:1rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#dbeafe; margin:.35rem 0 0 0;}
.small-note {color: #777; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🎬 HunyuanVideo 1.5 Studio</h1><p>Image-to-video and text-to-video generation powered by your separate HunyuanVideo GPU server.</p></div>', unsafe_allow_html=True)

def get_setting(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)

api_url = str(get_setting("GPU_API_URL", "")).rstrip("/")
api_token = str(get_setting("GPU_API_TOKEN", ""))

with st.sidebar:
    st.header("GPU connection")
    if api_url and api_token:
        st.success("GPU server settings found")
    else:
        st.warning("Add GPU_API_URL and GPU_API_TOKEN in Streamlit → App settings → Secrets.")
    st.caption("The Streamlit website does not run the 8.3B model itself. It sends jobs to your GPU server.")
    if st.button("Test GPU connection", use_container_width=True):
        if not api_url or not api_token:
            st.error("GPU_API_URL or GPU_API_TOKEN is missing.")
        else:
            try:
                r = requests.get(
                    f"{api_url}/health",
                    headers={"X-API-Key": api_token},
                    timeout=20
                )
                if r.ok:
                    st.success(f"GPU server connected: {r.json()}")
                else:
                    st.error(f"Health check failed ({r.status_code}): {r.text[:500]}")
            except requests.RequestException as exc:
                st.error(f"Cannot reach GPU server: {exc}")

left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("1. Input")
    mode = st.radio("Generation mode", ["Image to Video", "Text to Video"], horizontal=True)
    uploaded = None
    if mode == "Image to Video":
        uploaded = st.file_uploader("Upload starting image", type=["png", "jpg", "jpeg", "webp"])
        if uploaded:
            try:
                image = Image.open(uploaded)
                st.image(image, caption="Starting frame", use_container_width=True)
            except Exception:
                st.error("The selected file is not a valid image.")
                uploaded = None
    prompt = st.text_area(
        "Prompt",
        height=150,
        placeholder="Describe the scene, subject movement, camera movement, lighting and visual style..."
    )
    negative_prompt = st.text_area(
        "Negative prompt (optional)",
        height=75,
        placeholder="Blur, flicker, distorted anatomy, low quality..."
    )

with right:
    st.subheader("2. Generation settings")
    resolution = st.selectbox("Resolution", ["480p", "720p"], index=0)
    aspect_ratio = st.selectbox("Aspect ratio", ["16:9", "9:16", "1:1", "4:3", "3:4"], index=0)
    frames = st.select_slider("Video frames", options=[49, 81, 97, 121], value=81)
    seed = st.number_input("Seed", min_value=0, max_value=2_147_483_647, value=123, step=1)
    st.info("Longer videos, 720p resolution and more inference steps require more GPU memory and generation time.")
    st.caption("This starter interface uses the source repository's standard inference settings. Advanced acceleration options can be added after the first successful GPU test.")

st.divider()
generate = st.button("✨ Generate video", type="primary", use_container_width=True)

if generate:
    if not api_url or not api_token:
        st.error("Configure GPU_API_URL and GPU_API_TOKEN in Streamlit Cloud Secrets first.")
    elif not prompt.strip():
        st.error("Enter a video prompt.")
    elif mode == "Image to Video" and uploaded is None:
        st.error("Upload an image for Image-to-Video mode.")
    else:
        files = None
        if uploaded is not None:
            uploaded.seek(0)
            files = {"image": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")}
        data = {
            "prompt": prompt.strip(),
            "negative_prompt": negative_prompt.strip(),
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "video_length": str(frames),
            "seed": str(int(seed)),
        }
        headers = {"X-API-Key": api_token}
        status = st.status("Sending your job to the HunyuanVideo GPU server...", expanded=True)
        try:
            status.write("Waiting for the model to generate the video. Keep this browser tab open.")
            response = requests.post(
                f"{api_url}/generate",
                headers=headers,
                data=data,
                files=files,
                timeout=(30, 7200),
            )
            if response.ok and response.headers.get("content-type", "").startswith("video/"):
                st.session_state["generated_video"] = response.content
                st.session_state["generated_name"] = "hunyuanvideo_output.mp4"
                status.update(label="Video generation completed", state="complete", expanded=False)
            else:
                try:
                    detail = response.json().get("detail", response.text[:1500])
                except Exception:
                    detail = response.text[:1500]
                status.update(label="Video generation failed", state="error", expanded=True)
                st.error(f"GPU server returned {response.status_code}: {detail}")
        except requests.Timeout:
            status.update(label="Request timed out", state="error")
            st.error("The request timed out. Check GPU server logs; increase the hosting/API timeout if your provider supports it.")
        except requests.RequestException as exc:
            status.update(label="Connection failed", state="error")
            st.error(f"Could not connect to the GPU server: {exc}")

if st.session_state.get("generated_video"):
    st.divider()
    st.subheader("3. Generated video")
    video_bytes = st.session_state["generated_video"]
    st.video(video_bytes)
    st.download_button(
        "⬇️ Download MP4",
        data=video_bytes,
        file_name=st.session_state.get("generated_name", "hunyuanvideo_output.mp4"),
        mime="video/mp4",
        use_container_width=True,
    )

st.caption("Model source: Tencent HunyuanVideo-1.5. You must download its checkpoints separately and run the GPU API service on a compatible Linux/NVIDIA CUDA machine.")
