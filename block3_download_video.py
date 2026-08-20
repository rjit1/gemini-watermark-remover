# ==========================================
# 📥 STEP 3: Download Cleaned Video
# ==========================================
# Run this block to download the final cleaned video directly to your computer.

import os

final_video = "/content/clean_video.mp4"
if os.path.exists(final_video):
    print("⏳ Downloading your cleaned video to your computer...")
    try:
        from google.colab import files
        files.download(final_video)
        print("✅ Download started! Please check your browser's Downloads folder.")
    except ImportError:
        print(f"✅ Video ready at: {final_video}")
else:
    print("❌ Cleaned video not found. Please make sure STEP 2 finished successfully before running this step.")
