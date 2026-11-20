"""
Downloads YuNet, the face FINDER camera.py uses (one time, 230 KB).

From the official OpenCV model zoo: github.com/opencv/opencv_zoo
(models/face_detection_yunet, MIT licence). It only finds WHERE faces are;
recognizing WHO it is stays LBPH, trained here on photos taken here.
Without this file, camera.py uses OpenCV's older Haar cascade instead.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
       "face_detection_yunet_2023mar.onnx")

if config.FACE_DETECTOR_FILE.exists():
    print(f"Already there: {config.FACE_DETECTOR_FILE}")
else:
    config.FACE_DETECTOR_FILE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet (230 KB) from the OpenCV model zoo...")
    urllib.request.urlretrieve(URL, config.FACE_DETECTOR_FILE)
    print(f"Saved: {config.FACE_DETECTOR_FILE} ({config.FACE_DETECTOR_FILE.stat().st_size:,} bytes)")
