"""python predict.py road.jpg  (or road.mp4)"""
import argparse
from pathlib import Path
from PIL import Image
from src.detection import load_model, detect_image, detect_video

p = argparse.ArgumentParser()
p.add_argument("source")
p.add_argument("--conf", type=float, default=0.25)
a = p.parse_args()
src, model = Path(a.source), load_model()
out = Path("sample_outputs")
out.mkdir(exist_ok=True)
if src.suffix.lower() in {".mp4", ".avi", ".mov"}:
    print(detect_video(model, src, out / f"{src.stem}_detected.mp4", a.conf))
else:
    img, rows = detect_image(model, Image.open(src).convert("RGB"), a.conf)
    Image.fromarray(img).save(out / f"{src.stem}_detected.jpg")
    print(f"{len(rows)} pothole(s)", rows)
