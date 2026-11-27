# HunyuanVideo 1.5 — Streamlit deployment

## Important architecture

- `streamlit_app.py` is the public web UI. Deploy this file to Streamlit Community Cloud.
- `api_server.py` is the private GPU worker API. Run it on a compatible Linux machine with an NVIDIA CUDA GPU.
- `generate.py`, `hyvideo/`, and the original Tencent source remain the generation engine.
- The pretrained checkpoints are NOT included in the ZIP. Download them as described in `checkpoints-download.md`.

The repository README specifies Linux, Python 3.10+, NVIDIA CUDA, and a minimum 14 GB GPU memory with model offloading. Streamlit Community Cloud is not the GPU inference host.

## A. Deploy the Streamlit UI to GitHub / Streamlit Cloud

1. Upload the contents of this repository to a GitHub repository.
2. On Streamlit Community Cloud choose **Create app**.
3. Select your repository and branch.
4. Set **Main file path** to `streamlit_app.py`.
5. Deploy.
6. In the app's Settings → Secrets, add:

```toml
GPU_API_URL = "https://YOUR-GPU-SERVER-DOMAIN"
GPU_API_TOKEN = "use-a-long-random-secret"
```

Do not commit real secrets to GitHub.

The root `requirements.txt` intentionally contains only the lightweight Streamlit client dependencies. Do NOT replace it with `requirements_gpu.txt` on Streamlit Cloud.

## B. Set up the GPU worker on Linux

Use a Linux NVIDIA GPU machine that meets the HunyuanVideo repository requirements. Upload/clone this same repository onto that machine.

1. Create a Python 3.10+ environment.
2. Install a PyTorch build compatible with the machine's CUDA driver.
3. Install the model dependencies:

```bash
pip install -r requirements_gpu.txt
pip install -r requirements_gpu_api.txt
```

4. Download the required pretrained checkpoints following `checkpoints-download.md`. The default checkpoint directory expected by this wrapper is `./ckpts`. Ensure all required transformer, VAE, text encoder, and vision encoder files are present.
5. Set a strong API token and model path:

```bash
export HUNYUAN_API_TOKEN="replace-with-a-long-random-secret"
export MODEL_PATH="./ckpts"
```

6. Start the API:

```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

Expose the service only through HTTPS (reverse proxy or a secure GPU provider endpoint). Do not publish an unauthenticated GPU API.

7. Copy the HTTPS base URL and same token into Streamlit Cloud Secrets.

## C. Test sequence

1. Open the Streamlit app.
2. In the sidebar click **Test GPU connection**. The health response should show `status: ok` and `model_path_exists: true`.
3. Select Text to Video or Image to Video.
4. Enter a prompt. For Image to Video upload a JPG, PNG, or WEBP image.
5. Start with 480p and 81 frames to reduce the first test's resource demand.
6. Click **Generate video** and wait. On success the MP4 preview and download button appear.

## Notes / limits

- The first generation can take a long time because model loading and inference are expensive.
- Streamlit Cloud and some proxy services impose request duration and response-size limits. If a generation takes longer than the hosting proxy allows, this synchronous starter API must be upgraded to a job queue (submit job → poll status → download result).
- This wrapper does not download checkpoints automatically.
- `api_server.py` invokes the original `generate.py` using `torchrun --nproc_per_node=1` and the CLI arguments documented by Tencent.
- The API key is checked on `/health` and `/generate`.
- Review Tencent's LICENSE and NOTICE before use or redistribution.
