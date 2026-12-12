"""Evaluate best.pt on the test split."""
import json
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

def evaluate():
    m = YOLO(ROOT / "weights/best.pt").val(
        data=str(ROOT / "config/data.yaml"), split="test", plots=True,
        project=str(ROOT / "results"), name="evaluation", exist_ok=True)
    p, r = float(m.box.mp), float(m.box.mr)
    out = {"precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0,
           "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
    (ROOT / "results/metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    evaluate()
