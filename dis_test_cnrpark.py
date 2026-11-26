"""
Dış veri testi: PKLot'ta eğitilen modeli HİÇ YENİDEN EĞİTMEDEN başka bir otopark veri setinde (CNRPark+EXT) dener.

Veri: YOLO biçiminde klasör (images/*.jpg + labels/*.txt; her satır: sınıf xc yc w h, 0=boş 1=dolu).
      ParkVision deposundaki CNRPark_YOLO/test klasörü bu biçimde: https://github.com/dhyeyshah28801/ParkVision

Kullanım:
    python dis_test_cnrpark.py CNRPark_YOLO/test --cikti dis_test_cnrpark
Çıktı: tahminler.csv (her park yeri), sonuc.json ve kamera_bazinda.csv (metrikler)
"""
import argparse
import csv
import json
import logging
from pathlib import Path

import cv2
import numpy as np

import config
from otopark import OtoparkAnalizci, kes

log = logging.getLogger("otopark.distest")


def yolo_kutulari(etiket: Path, w: int, h: int):
    for satir in etiket.read_text().split("\n"):
        if satir.strip():
            c, xc, yc, bw, bh = map(float, satir.split())
            x1, y1, x2, y2 = (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h
            yield int(c), [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def metrikler(y, p, esik):
    y, p = np.asarray(y), np.asarray(p)
    yh = (p >= esik).astype(int)
    tp, tn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 0)).sum())
    fp, fn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    out = dict(park_yeri=len(y), Accuracy=round((tp + tn) / len(y), 4), Precision=round(pr, 4), Recall=round(rc, 4),
               F1=round(2 * pr * rc / max(pr + rc, 1e-9), 4), TP=tp, TN=tn, FP=fp, FN=fn)
    if len(set(y.tolist())) < 2:                      # tek sınıf varsa AUC tanımsız
        return out
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        out.update(ROC_AUC=round(roc_auc_score(y, p), 4), PR_AP=round(average_precision_score(y, p), 4))
    except Exception:                                     # sklearn yoksa AUC atlanır
        pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("klasor", help="images/ ve labels/ içeren YOLO klasörü")
    ap.add_argument("--cikti", default="dis_test_cnrpark")
    a = ap.parse_args()
    config.log_kur()
    analizci, kok, cikti = OtoparkAnalizci(), Path(a.klasor), Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    resimler = sorted((kok / "images").glob("*.jpg"))
    satirlar = []
    for i, yol in enumerate(resimler):
        img = cv2.imread(str(yol))
        kutular = list(yolo_kutulari(kok / "labels" / f"{yol.stem}.txt", img.shape[1], img.shape[0]))
        if not kutular:
            continue
        olas = analizci.model(np.stack([kes(img, k, analizci.cfg["patch"]) for _, k in kutular]))
        kamera = yol.stem.split("_")[0]
        satirlar += [(yol.name, kamera, j, c, float(p)) for j, ((c, _), p) in enumerate(zip(kutular, olas))]
        if i % 50 == 0:
            log.info("%d / %d fotoğraf", i, len(resimler))
    with open(cikti / "tahminler.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["goruntu", "kamera", "yer", "gercek", "olasilik"])
        w.writerows(satirlar)
    y, p, kam = [r[3] for r in satirlar], [r[4] for r in satirlar], [r[1] for r in satirlar]
    genel = metrikler(y, p, analizci.esik)
    kamera_bazinda = {k: metrikler([a for a, b in zip(y, kam) if b == k], [a for a, b in zip(p, kam) if b == k],
                                   analizci.esik) for k in sorted(set(kam))}
    (cikti / "sonuc.json").write_text(json.dumps(dict(esik=analizci.esik, genel=genel, kamera_bazinda=kamera_bazinda),
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    with open(cikti / "kamera_bazinda.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kamera", *genel.keys()])
        w.writeheader()
        for k, v in {**kamera_bazinda, "TOPLAM": genel}.items():
            w.writerow({"kamera": k, **{x: v.get(x) for x in genel}})
    log.info("Genel sonuç: %s", genel)


if __name__ == "__main__":
    main()
