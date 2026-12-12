"""Train YOLOv8n. Use --resume to continue an interrupted run."""
import argparse, shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--project", default=str(ROOT / "runs"))
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run = Path(a.project).resolve() / "pothole"
    if a.resume:
        model = YOLO(run / "weights/last.pt")
        model.train(resume=True)
    else:
        model = YOLO("yolov8n.pt")
        model.train(data=str(ROOT / "config/data.yaml"), epochs=a.epochs, batch=a.batch,
                    imgsz=a.imgsz, project=str(run.parent), name="pothole", exist_ok=True)
    for name in ("best.pt", "last.pt"):
        shutil.copy(run / "weights" / name, ROOT / "weights" / name)
    for name in ("results.png", "results.csv"):
        if (run / name).exists():
            shutil.copy(run / name, ROOT / "results" / name)

if __name__ == "__main__":
    main()
