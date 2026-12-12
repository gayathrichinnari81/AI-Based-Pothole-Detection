"""Image and video inference."""
import subprocess
from pathlib import Path
import cv2
from ultralytics import YOLO

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/best.pt"

def load_model(path=WEIGHTS):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Train the model first.")
    return YOLO(path)

def detect_image(model, image, conf=0.25):
    """image: PIL image or path. Returns annotated RGB array and detections."""
    res = model.predict(image, conf=conf, verbose=False)[0]
    rows = [{"confidence": round(float(b.conf), 3),
             **dict(zip(("x1", "y1", "x2", "y2"), map(int, b.xyxy[0])))} for b in res.boxes]
    return res.plot()[:, :, ::-1], rows

def detect_video(model, src, dst, conf=0.25, progress=None):
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    size = (int(cap.get(3)), int(cap.get(4)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tmp = str(dst) + ".tmp.mp4"
    out = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    frames = peak = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.predict(frame, conf=conf, verbose=False)[0]
        out.write(res.plot())
        frames += 1
        peak = max(peak, len(res.boxes))
        if progress and total > 0:
            progress(min(frames / total, 1.0))
    cap.release()
    out.release()
    import imageio_ffmpeg  # H.264 so that browsers can play the video
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", tmp,
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p", str(dst)], check=True)
    Path(tmp).unlink()
    return {"frames": frames, "max_potholes_in_one_frame": peak}
