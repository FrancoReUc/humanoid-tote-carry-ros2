"""Turn the label masks into YOLO polygons, train YOLO11n-seg and score it on the real scene.

Run with the environment that has Ultralytics (AGPL-3.0), after make_yolo_data.py.
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
YOLO_DIR = ROOT / "outputs" / "yolo"
DATA = YOLO_DIR / "data"
NAMES = ("agv", "pallet_load")
MIN_AREA = 40       # pixels; smaller pieces are not labelled


def write_labels():
    for split in ("train", "val", "test"):
        folder = DATA / "labels" / split
        folder.mkdir(parents=True, exist_ok=True)
        for path in sorted((DATA / "masks" / split).glob("*.png")):
            mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            height, width = mask.shape
            lines = []
            for index in range(len(NAMES)):
                pieces, _ = cv2.findContours((mask == index + 1).astype(np.uint8), cv2.RETR_EXTERNAL,
                                             cv2.CHAIN_APPROX_SIMPLE)
                pieces = [p for p in pieces if cv2.contourArea(p) >= MIN_AREA]
                if not pieces:
                    continue
                # One object per class in the scene: join the pieces an occluder cut apart.
                polygon = np.vstack([np.vstack([p, p[:1]]) for p in pieces]).reshape(-1, 2) / (width, height)
                lines.append(f"{index} " + " ".join(f"{v:.5f}" for v in polygon.ravel()))
            (folder / f"{path.stem}.txt").write_text("\n".join(lines))
    (DATA / "data.yaml").write_text(
        f"path: {DATA}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {list(NAMES)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    write_labels()
    model = YOLO(str(YOLO_DIR / "yolo11n-seg.pt"))
    model.train(data=str(DATA / "data.yaml"), epochs=args.epochs, imgsz=640, batch=32, workers=8,
                project=str(YOLO_DIR / "runs"), name="agv_pallet", exist_ok=True, seed=0, plots=True)
    best = YOLO_DIR / "runs" / "agv_pallet" / "weights" / "best.pt"
    trained = YOLO(str(best))
    for split in ("val", "test"):
        m = trained.val(data=str(DATA / "data.yaml"), split=split, project=str(YOLO_DIR / "runs"),
                        name=f"score_{split}", exist_ok=True)
        for i, name in enumerate(NAMES):
            precision, recall, ap50, ap = m.seg.class_result(i)
            print(f"SCORE {split:4s} {name:11s} mask precision={precision:.3f} recall={recall:.3f} "
                  f"mAP50={ap50:.3f} mAP50-95={ap:.3f}", flush=True)
    onnx = trained.export(format="onnx", imgsz=640, simplify=True)
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(onnx, ROOT / "models" / "agv_pallet_seg.onnx")


if __name__ == "__main__":
    main()
