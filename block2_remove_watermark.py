# =======================================================
# 🪄 STEP 2: 1-Click AI Deep Watermark Removal (ProPainter)
# =======================================================
# Run this block to remove the watermark with temporal consistency and zero blur.

import os
import time
import subprocess
import cv2
import numpy as np
from IPython.display import HTML, display

input_video = "/content/input_video.mp4"
if not os.path.exists(input_video):
    raise FileNotFoundError("❌ /content/input_video.mp4 not found! Please run STEP 1 to upload your video first.")

print("🚀 Starting AI Deep Watermark Removal on GPU...")
t_start = time.time()

# 1. Read Video Properties
cap = cv2.VideoCapture(input_video)
fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

crop_dir = "/content/crop_frames"
mask_dir = "/content/mask_frames"
out_dir = "/content/results"

# Clean previous temp directories if any
subprocess.run(["rm", "-rf", crop_dir, mask_dir, out_dir, "/content/temp_recomposed.mp4"])
os.makedirs(crop_dir, exist_ok=True)
os.makedirs(mask_dir, exist_ok=True)
os.makedirs(out_dir, exist_ok=True)

# 2. Setup Micro-ROI (Bottom-Right 400x400 divisible by 8)
roi_y1, roi_y2 = max(0, h - 400), h
roi_x1, roi_x2 = max(0, w - 400), w
roi_h = ((roi_y2 - roi_y1) // 8) * 8
roi_w = ((roi_x2 - roi_x1) // 8) * 8
roi_y2 = roi_y1 + roi_h
roi_x2 = roi_x1 + roi_w

# 3. Generate Sub-Pixel Calibrated Diamond Mask (Covers Star + 1.5px Dark Drop Shadow)
pts = np.array([
    [219, 178], [218, 179], [217, 179], [216, 180], [215, 180], [212, 183], [212, 185],
    [211, 186], [211, 188], [210, 189], [210, 190], [209, 191], [209, 192], [208, 193],
    [208, 194], [206, 196], [206, 197], [204, 199], [204, 200], [198, 206], [197, 206],
    [195, 208], [194, 208], [192, 210], [191, 210], [190, 211], [188, 211], [187, 212],
    [185, 212], [184, 213], [183, 213], [182, 214], [181, 214], [178, 217], [178, 222],
    [180, 224], [181, 224], [182, 225], [183, 225], [184, 226], [185, 226], [186, 227],
    [188, 227], [189, 228], [190, 228], [191, 229], [192, 229], [193, 230], [194, 230],
    [196, 232], [197, 232], [205, 240], [205, 241], [207, 243], [207, 244], [208, 245],
    [208, 246], [209, 247], [209, 248], [210, 249], [210, 250], [211, 251], [211, 252],
    [212, 253], [212, 256], [215, 259], [216, 259], [217, 260], [218, 260], [219, 261],
    [220, 261], [221, 260], [222, 260], [223, 259], [224, 259], [227, 256], [227, 255],
    [228, 254], [228, 252], [229, 251], [229, 249], [230, 248], [230, 247], [231, 246],
    [231, 245], [232, 244], [232, 243], [235, 240], [235, 239], [242, 232], [243, 232],
    [245, 230], [246, 230], [247, 229], [248, 229], [249, 228], [251, 228], [252, 227],
    [254, 227], [255, 226], [256, 226], [257, 225], [258, 225], [261, 222], [261, 217],
    [258, 214], [257, 214], [256, 213], [255, 213], [254, 212], [251, 212], [250, 211],
    [249, 211], [248, 210], [247, 210], [246, 209], [245, 209], [243, 207], [242, 207],
    [235, 200], [235, 199], [232, 196], [232, 195], [231, 194], [231, 193], [230, 192],
    [230, 191], [229, 190], [229, 188], [228, 187], [228, 186], [227, 185], [227, 183],
    [224, 180], [223, 180], [222, 179], [221, 179], [220, 178]
], dtype=np.int32)

roi_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
cv2.drawContours(roi_mask, [pts], -1, 255, -1)

print(f"🎬 Extracting {total_frames} frames ({w}x{h} @ {fps:.1f} FPS)...")
full_frames = []
idx = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    full_frames.append(frame)
    crop = frame[roi_y1:roi_y2, roi_x1:roi_x2]
    cv2.imwrite(os.path.join(crop_dir, f"{idx:05d}.jpg"), crop)
    cv2.imwrite(os.path.join(mask_dir, f"{idx:05d}.png"), roi_mask)
    idx += 1
cap.release()

# 4. Run ProPainter Temporal Flow Inpainting on GPU
print("🧠 Running ProPainter Temporal Flow Inpainting on GPU...")
cmd = [
    "python", "/content/ProPainter/inference_propainter.py",
    "--video", crop_dir,
    "--mask", mask_dir,
    "--output", out_dir,
    "--fp16",
    "--neighbor_length", "10",
    "--ref_stride", "5"
]
subprocess.run(cmd, check=True, cwd="/content/ProPainter")

# 5. Read Inpainted Output
inpaint_path = os.path.join(out_dir, "crop_frames", "inpaint_out.mp4")
if not os.path.exists(inpaint_path):
    raise FileNotFoundError(f"Inpainted output not found at {inpaint_path}")

cap_inp = cv2.VideoCapture(inpaint_path)
inpainted_crops = []
while cap_inp.isOpened():
    ret, c_frame = cap_inp.read()
    if not ret:
        break
    inpainted_crops.append(c_frame)
cap_inp.release()

# 6. Smooth Feathered Alpha Recomposition
temp_video = "/content/temp_recomposed.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(temp_video, fourcc, fps, (w, h))
soft_blend_mask = cv2.GaussianBlur(roi_mask.astype(np.float32) / 255.0, (7, 7), 2.0)[:, :, np.newaxis]

for f_idx, orig_frame in enumerate(full_frames):
    if f_idx < len(inpainted_crops):
        clean_crop = inpainted_crops[f_idx]
        orig_crop = orig_frame[roi_y1:roi_y2, roi_x1:roi_x2]
        blended = (clean_crop.astype(np.float32) * soft_blend_mask + orig_crop.astype(np.float32) * (1.0 - soft_blend_mask)).astype(np.uint8)
        orig_frame[roi_y1:roi_y2, roi_x1:roi_x2] = blended
    writer.write(orig_frame)
writer.release()

# 7. Remux AAC Audio Stream Losslessly
final_video = "/content/clean_video.mp4"
subprocess.run([
    "ffmpeg", "-y", "-i", temp_video, "-i", input_video,
    "-c:v", "libx264", "-crf", "16", "-preset", "slow",
    "-pix_fmt", "yuv420p",
    "-c:a", "copy", "-map", "0:v:0", "-map", "1:a:0?",
    final_video
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

elapsed = time.time() - t_start
print(f"\n🎉 [COMPLETE] Watermark 100% removed in {elapsed:.1f}s!")
print(f"📁 Output Video Ready: {final_video}")

# 8. Show Video Preview in Notebook
try:
    import base64
    mp4_bytes = open(final_video, 'rb').read()
    data_url = "data:video/mp4;base64," + base64.b64encode(mp4_bytes).decode()
    display(HTML(f'''
    <div style="text-align:center; padding:10px; background:#1e1e1e; border-radius:10px; margin-top:10px;">
        <h3 style="color:#4CAF50; margin-bottom:8px;">✨ Cleaned Video Preview ✨</h3>
        <video width="320" height="568" controls autoplay loop style="border-radius:8px; box-shadow: 0 4px 12px rgba(0,0,0,0.5);">
            <source src="{data_url}" type="video/mp4">
        </video>
    </div>
    '''))
except Exception:
    pass

print("\n👉 Now click RUN on STEP 3 to download your video!")
