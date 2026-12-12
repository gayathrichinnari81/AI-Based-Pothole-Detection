"""Download, validate, convert (Pascal VOC -> YOLO) and split the dataset."""
import argparse, random, shutil, xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

def parse_xml(xml_path, width, height):
    """Return valid YOLO lines and the number of rejected boxes."""
    lines, bad = [], 0
    for obj in ET.parse(xml_path).getroot().findall("object"):
        try:
            if obj.findtext("name").strip().lower() != "pothole":
                raise ValueError("unknown class")
            b = obj.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, x2 = max(0, x1), min(width, x2)
            y1, y2 = max(0, y1), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                raise ValueError("empty box")
        except (ValueError, TypeError, AttributeError):
            bad += 1
            continue
        lines.append(f"0 {(x1+x2)/2/width:.6f} {(y1+y2)/2/height:.6f} "
                     f"{(x2-x1)/width:.6f} {(y2-y1)/height:.6f}")
    return lines, bad

def prepare(source, out=ROOT / "datasets/pothole", seed=42):
    source, out = Path(source), Path(out)
    images = {p.stem: p for p in source.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    samples, rejected, skipped = [], 0, 0
    for xml in sorted(source.rglob("*.xml")):
        img = images.get(xml.stem)
        try:
            with Image.open(img) as im:
                im.verify()
            with Image.open(img) as im:
                w, h = im.size
            lines, bad = parse_xml(xml, w, h)
        except Exception:
            skipped += 1
            continue
        rejected += bad
        if lines:
            samples.append((img, lines))
        else:
            skipped += 1
    if len(samples) < 10:
        raise SystemExit(f"Only {len(samples)} valid samples found in {source}")
    random.Random(seed).shuffle(samples)
    n = len(samples)
    a, b = int(n * 0.7), int(n * 0.9)
    splits = {"train": samples[:a], "val": samples[a:b], "test": samples[b:]}
    shutil.rmtree(out, ignore_errors=True)
    stats = []
    for split, items in splits.items():
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True)
        for img, lines in items:
            shutil.copy(img, out / "images" / split / img.name)
            (out / "labels" / split / f"{img.stem}.txt").write_text("\n".join(lines))
        stats.append({"split": split, "images": len(items), "boxes": sum(len(l) for _, l in items)})
    cfg = {"path": str(out.resolve()), "train": "images/train", "val": "images/val",
           "test": "images/test", "names": {0: "pothole"}}
    (ROOT / "config/data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    table = pd.DataFrame(stats)
    table.to_csv(ROOT / "results/dataset_stats.csv", index=False)
    print(table.to_string(index=False), f"\nRejected boxes: {rejected}, skipped files: {skipped}")
    show_samples(splits["train"][:6])

def show_samples(items):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (path, lines) in zip(axes.flat, items):
        im = Image.open(path).convert("RGB")
        d, (W, H) = ImageDraw.Draw(im), im.size
        for line in lines:
            _, x, y, w, h = map(float, line.split())
            d.rectangle([(x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H], outline="red", width=3)
        ax.imshow(im)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(ROOT / "results/sample_annotations.png", dpi=100)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", help="folder with images and XML files (default: download)")
    src = p.parse_args().source
    if not src:
        import kagglehub
        src = kagglehub.dataset_download("andrewmvd/pothole-detection")
    prepare(src)
