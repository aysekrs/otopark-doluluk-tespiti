"""
ROI çizme aracı — yeni bir kamera/video için park yerlerini fareyle işaretle.

Kullanım:
    python roi_ciz.py kare.jpg --isim yeni_kamera          (fotoğraf)
    python roi_ciz.py video.mp4 --isim yeni_kamera         (videonun ilk karesi)

Tuşlar:
    Sol tık   : köşe ekle (her park yeri 4 köşe; 4. tıkta park yeri tamamlanır)
    Z         : son köşeyi / son park yerini geri al
    S         : kaydet → rois/rois_<isim>.json
    Q / ESC   : çık (kaydetmeden)

Not: Bilgisayarında ekran olmalı (Colab'da çalışmaz). `pip install opencv-python` gerekir.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi")
    ap.add_argument("--isim", required=True)
    ap.add_argument("--cikti", default=str(Path(__file__).resolve().parent / "rois"))
    a = ap.parse_args()

    if Path(a.girdi).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        ok, img = cv2.VideoCapture(a.girdi).read()
        assert ok, "Video okunamadı"
    else:
        img = cv2.imread(a.girdi)
        assert img is not None, "Fotoğraf okunamadı"

    slots, cur = [], []

    def tik(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            cur.append([int(x), int(y)])
            if len(cur) == 4:
                slots.append({"id": len(slots) + 1, "points": cur.copy()}); cur.clear()

    win = "ROI ciz  |  tik: kose  Z: geri  S: kaydet  Q: cik"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.setMouseCallback(win, tik)
    while True:
        vis = img.copy()
        for s in slots:
            pts = np.array(s["points"], np.int32)
            cv2.polylines(vis, [pts], True, (0, 220, 255), 2)
            cx, cy = pts.mean(0).astype(int)
            cv2.putText(vis, str(s["id"]), (cx - 6, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for p in cur:
            cv2.circle(vis, tuple(p), 4, (0, 0, 255), -1)
        if len(cur) > 1:
            cv2.polylines(vis, [np.array(cur, np.int32)], False, (0, 0, 255), 1)
        cv2.putText(vis, f"Park yeri: {len(slots)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("z"), ord("Z")):
            if cur:
                cur.pop()
            elif slots:
                slots.pop()
        elif k in (ord("s"), ord("S")):
            out = Path(a.cikti) / f"rois_{a.isim}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(slots))
            print(f"✅ {len(slots)} park yeri kaydedildi → {out}")
            break
        elif k in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
