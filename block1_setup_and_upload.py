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

# 2. Install required packages
print("📦 Installing dependencies...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "einops", "scipy", "scikit-image", "imageio", "imageio-ffmpeg"], check=True)

# 3. Clone ProPainter & Download Pretrained Weights
if not os.path.exists("/content/ProPainter"):
    print("📥 Downloading AI Neural Network Weights (ProPainter, Flow Completion, RAFT)...")
    subprocess.run(["git", "clone", "https://github.com/sczhou/ProPainter.git", "/content/ProPainter"], check=True)
    os.makedirs("/content/ProPainter/weights", exist_ok=True)
    subprocess.run(["wget", "-q", "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth", "-P", "/content/ProPainter/weights/"], check=True)
    subprocess.run(["wget", "-q", "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth", "-P", "/content/ProPainter/weights/"], check=True)
    subprocess.run(["wget", "-q", "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth", "-P", "/content/ProPainter/weights/"], check=True)

print("✅ AI Environment Setup Complete!")
print("\n👇 Click 'Choose Files' below to upload your Google Veo / Gemini video:")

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
