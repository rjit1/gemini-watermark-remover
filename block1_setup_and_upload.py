# ==========================================
# 🚀 STEP 1: Environment Setup & Upload Video
# ==========================================
# Run this block first. It sets up the GPU environment and prompts you to upload your video.

import os
import subprocess
import sys

print("⏳ Setting up AI Environment on Google Colab GPU...")

# 1. Check GPU acceleration
try:
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"✅ GPU Detected: {gpu_name} (CUDA Acceleration Enabled)")
    else:
        print("⚠️ WARNING: GPU not enabled! Please go to Menu -> Runtime -> Change runtime type -> Select 'T4 GPU' -> Save.")
except Exception:
    pass

# 2. Install required packages (Fast silent install)
print("📦 Installing dependencies (timm, einops, scipy)...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "einops", "scipy", "scikit-image", "imageio", "imageio-ffmpeg"], check=True)

# 3. Clone ProPainter & Download Pretrained Weights with Live Progress
if not os.path.exists("/content/ProPainter"):
    print("📥 Cloning ProPainter AI repository...")
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/sczhou/ProPainter.git", "/content/ProPainter"], check=True)

weights_dir = "/content/ProPainter/weights"
os.makedirs(weights_dir, exist_ok=True)

weights = [
    ("ProPainter.pth (150 MB)", "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth", os.path.join(weights_dir, "ProPainter.pth")),
    ("recurrent_flow_completion.pth (19 MB)", "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth", os.path.join(weights_dir, "recurrent_flow_completion.pth")),
    ("raft-things.pth (20 MB)", "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth", os.path.join(weights_dir, "raft-things.pth"))
]

for name, url, path in weights:
    if not os.path.exists(path) or os.path.getsize(path) < 1000000:
        print(f"⬇️ Downloading {name}...")
        subprocess.run(["wget", "-c", "--show-progress", "-q", url, "-O", path], check=True)
    else:
        print(f"✅ {name} already downloaded.")

print("\n🎉 AI Environment Ready!")
print("👇 Click 'Choose Files' below to upload your Google Veo / Gemini video:\n")

try:
    from google.colab import files
    uploaded = files.upload()

    if not uploaded:
        print("❌ No file uploaded. Please re-run this cell and choose a video file.")
    else:
        input_video_name = list(uploaded.keys())[0]
        os.rename(input_video_name, "/content/input_video.mp4")
        print(f"\n🎉 Successfully uploaded: {input_video_name}")
        print("👉 Now click RUN on STEP 2 to remove the watermark!")
except ImportError:
    print("ℹ️ Note: google.colab module is loaded when running inside Google Colab.")
