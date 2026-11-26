"""
Otopark Doluluk Tespiti — Kişi 1 çıktısı
=========================================
Kamera görüntüsü + park yeri haritası (ROI)  →  her park yeri için boş/dolu  →  JSON + boyanmış kare

Yöntem: Her park yeri görüntüden kesilir, ince ayarlı ResNet18 (CNN) "boş / dolu" der.
PKLot test verisinde doğruluk %99.93 (118 bin park yeri).

Python'dan kullanım:
    from otopark import OtoparkAnalizci
    analizci = OtoparkAnalizci()                       # model/ ve rois/ klasörlerini kullanır
    sonuc, kare = analizci.analiz_et_dosya("ornek/UFPR04_1.jpg", otopark="UFPR04")
    print(sonuc["summary"])                            # {'total': 28, 'occupied': 19, ...}

Komut satırından:
    python otopark.py ornek/UFPR04_1.jpg --otopark UFPR04
    python otopark.py ornek/ --otopark PUCPR --cikti sonuclar
    python otopark.py video.mp4 --otopark UFPR05 --her 25
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import cv2
import numpy as np

import config
from config import PAKET_DIR

log = logging.getLogger("otopark.model")
RENK = {0: (0, 200, 0), 1: (0, 0, 230), None: (160, 160, 160)}       # BGR: boş yeşil, dolu kırmızı


# ----------------------------------------------------------------------------- görüntü işlemleri
def _order_quad(pts):
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def kes(img, polygon, size=72):
    """Park yeri poligonunu düzleştirip size×size kare olarak keser (eğitimdekiyle birebir aynı)."""
    pts = np.asarray(polygon, np.float32)
    quad = _order_quad(pts if len(pts) == 4 else cv2.boxPoints(cv2.minAreaRect(pts)))
    if len({tuple(p) for p in quad.tolist()}) < 4:
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        parca = img[max(y, 0):y + h, max(x, 0):x + w]
        if parca.size == 0:                       # park yeri fotoğrafın dışında kalıyor (fotoğraf küçük/farklı)
            return np.zeros((size, size, 3), img.dtype)
        return cv2.resize(parca, (size, size))
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (size, size))


def ciz(img, slots, alpha=0.35, show_ids=True):
    """slots: [{'id', 'polygon', 'status'}] → boş yeşil / dolu kırmızı boyanmış kare."""
    st = lambda s: {"occupied": 1, "empty": 0}.get(s.get("status"))
    over = img.copy()
    for s in slots:
        cv2.fillPoly(over, [np.array(s["polygon"], np.int32)], RENK[st(s)])
    out = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    for s in slots:
        pts = np.array(s["polygon"], np.int32)
        cv2.polylines(out, [pts], True, RENK[st(s)], 2)
        if show_ids:
            cx, cy = pts.mean(axis=0).astype(int)
            cv2.putText(out, str(s["id"]), (cx - 8, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    dolu = sum(st(s) == 1 for s in slots)
    cv2.rectangle(out, (0, 0), (330, 34), (0, 0, 0), -1)
    cv2.putText(out, f"Dolu: {dolu}  Bos: {len(slots) - dolu}  Toplam: {len(slots)}", (8, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def roi_dogrula(rois, ad: str = "ROI") -> list[dict]:
    """ROI listesinin düzgün olduğunu kontrol eder: her yerin benzersiz id'si ve en az 3 köşesi olmalı."""
    if not isinstance(rois, list):
        raise ValueError(f"{ad}: liste bekleniyordu")
    gorulen = set()
    for i, r in enumerate(rois):
        if not isinstance(r, dict) or "id" not in r or "points" not in r:
            raise ValueError(f"{ad}: {i}. kayıtta 'id' ve 'points' olmalı")
        if r["id"] in gorulen:
            raise ValueError(f"{ad}: id {r['id']} iki kez kullanılmış")
        gorulen.add(r["id"])
        pts = np.asarray(r["points"], dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            raise ValueError(f"{ad}: id {r['id']} için en az 3 köşe (x, y) gerekli")
        if (pts < 0).any():
            raise ValueError(f"{ad}: id {r['id']} negatif koordinat içeriyor")
    return rois


# ----------------------------------------------------------------------------- model
class _CNN:
    """ResNet18 sınıflandırıcı: park yeri kesitleri → dolu olma olasılığı."""

    def __init__(self, agirlik: Path, cfg: dict, device: str | None = None):
        import torch
        import torch.nn as nn
        from torchvision.models import resnet18
        self.torch, self.F = torch, torch.nn.functional
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = resnet18(weights=None)
        net.fc = nn.Linear(512, 2)
        net.load_state_dict(torch.load(agirlik, map_location=self.device))
        self.net = net.to(self.device).eval()
        self.cfg = cfg
        log.info("Model yüklendi: %s (cihaz: %s)", Path(agirlik).name, self.device)
        self.mean = torch.tensor(cfg["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=self.device).view(1, 3, 1, 1)

    def __call__(self, patches: np.ndarray) -> np.ndarray:
        torch, F, c = self.torch, self.F, self.cfg
        o = (c["patch"] - c["crop"]) // 2
        out = []
        with torch.no_grad():
            X = torch.from_numpy(np.ascontiguousarray(patches)).to(self.device)
            for k in range(0, len(X), config.BATCH):
                x = X[k:k + config.BATCH].permute(0, 3, 1, 2).float().div(255)[:, [2, 1, 0]]       # BGR → RGB
                x = x[:, :, o:o + c["crop"], o:o + c["crop"]]
                x = F.interpolate(x, size=c["in_size"], mode="bilinear", align_corners=False)
                out.append(self.net((x - self.mean) / self.std).float().softmax(1)[:, 1])
        return torch.cat(out).cpu().numpy() if out else np.zeros(0, np.float32)


class OtoparkAnalizci:
    """Asıl sınıf. Bir kez oluştur, her kare için analiz_et() çağır."""

    def __init__(self, model_dir: str | Path | None = None, rois_dir: str | Path | None = None,
                 device: str | None = None, esik: float | None = None, _model=None):
        model_dir = Path(model_dir or config.MODEL_DIR)
        self.rois_dir = Path(rois_dir or config.ROIS_DIR)
        cfg_yolu = model_dir / "config.json"
        if not cfg_yolu.exists():
            raise FileNotFoundError(f"Model ayarı bulunamadı: {cfg_yolu}")
        self.cfg = json.loads(cfg_yolu.read_text(encoding="utf-8"))
        esik = esik if esik is not None else config.ESIK
        self.esik = float(esik if esik is not None else self.cfg["esik"])
        if not 0 < self.esik < 1:
            raise ValueError(f"Eşik 0 ile 1 arasında olmalı, verilen: {self.esik}")
        self.model = _model or _CNN(model_dir / self.cfg["agirlik"], self.cfg, device or config.CIHAZ)
        log.info("Analizci hazır: eşik %.4f, ROI klasörü %s, otoparklar %s",
                 self.esik, self.rois_dir, self.otoparklar())
        self._rois_cache: dict[str, list] = {}
        self._frame_id = 0

    # --- ROI
    def otoparklar(self) -> dict[str, int]:
        """Tanımlı otoparklar ve park yeri sayıları."""
        return {p.stem.removeprefix("rois_"): len(json.loads(p.read_text())) for p in sorted(self.rois_dir.glob("rois_*.json"))}

    def rois(self, otopark: str) -> list[dict]:
        if otopark not in self._rois_cache:
            p = self.rois_dir / f"rois_{otopark}.json"
            if not p.exists():
                log.warning("Bilinmeyen otopark istendi: %s", otopark)
                raise ValueError(f"'{otopark}' için ROI yok. Tanımlı otoparklar: {list(self.otoparklar())}")
            self._rois_cache[otopark] = roi_dogrula(json.loads(p.read_text()), p.name)
            log.debug("%s ROI yüklendi: %d park yeri", otopark, len(self._rois_cache[otopark]))
        return self._rois_cache[otopark]

    # --- analiz
    def _guven(self, p: float) -> float:
        t = self.esik
        g = (p - t) / max(1 - t, 1e-6) if p >= t else (t - p) / max(t, 1e-6)
        return round(0.5 + 0.5 * min(1.0, g), 3)

    def analiz_et(self, img: np.ndarray, otopark: str | None = None, rois: list | None = None,
                  frame_id: int | None = None, timestamp: str | None = None, source: str | None = None,
                  kare_yolu: str | None = None):
        """BGR görüntü → (sonuç sözlüğü, boyanmış kare). `otopark` ya da `rois` verilmeli."""
        if img is None or getattr(img, "ndim", 0) != 3:
            raise ValueError("Görüntü okunamadı (renkli bir fotoğraf bekleniyordu).")
        rois = rois if rois is not None else self.rois(otopark)
        if frame_id is None:
            frame_id = self._frame_id
        self._frame_id = frame_id + 1
        t0 = time.time()
        if rois:
            enb = max(max(p[0] for p in r["points"]) for r in rois)
            boy = max(max(p[1] for p in r["points"]) for r in rois)
            if enb >= img.shape[1] or boy >= img.shape[0]:
                log.warning("Fotoğraf (%dx%d) park yeri haritasından küçük; bazı yerler fotoğrafın dışında kalıyor. "
                            "Doğru otopark seçildi mi?", img.shape[1], img.shape[0])
        probs = self.model(np.stack([kes(img, r["points"], self.cfg["patch"]) for r in rois])) if rois else []
        slots = [dict(id=r["id"], status="occupied" if p >= self.esik else "empty",
                      confidence=self._guven(float(p)), polygon=r["points"]) for r, p in zip(rois, probs)]
        dolu = sum(s["status"] == "occupied" for s in slots)
        h, w = img.shape[:2]
        sonuc = dict(
            source=source or otopark or "kamera", frame_id=frame_id,
            timestamp=timestamp or time.strftime("%Y-%m-%dT%H:%M:%S"),
            image_size=dict(width=w, height=h), method="cnn_roi",
            summary=dict(total=len(slots), occupied=dolu, empty=len(slots) - dolu,
                         occupancy_rate=round(dolu / max(len(slots), 1), 3)),
            slots=slots, annotated_frame=kare_yolu or f"frames/{frame_id:06d}.jpg",
            processing_ms=round((time.time() - t0) * 1000, 1))
        emin_degil = sum(s["confidence"] < config.GUVEN_UYARI for s in slots)
        log.info("%s kare %d: %d yer, %d dolu, %d boş, %.0f ms", sonuc["source"], frame_id, len(slots), dolu,
                 len(slots) - dolu, sonuc["processing_ms"])
        if emin_degil:
            log.warning("%s kare %d: %d park yerinde model emin değil (güven < %.2f)", sonuc["source"], frame_id,
                        emin_degil, config.GUVEN_UYARI)
        return sonuc, ciz(img, slots)

    def analiz_et_dosya(self, yol: str | Path, otopark: str, **kw):
        """Dosyadan oku. PKLot dosya adından zaman damgasını da çıkarır."""
        yol = Path(yol)
        m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2})_(\d{2})_(\d{2})", yol.stem)
        if m and "timestamp" not in kw:
            kw["timestamp"] = f"{m.group(1)}T{m.group(2)}:{m.group(3)}:{m.group(4)}"
        img = cv2.imread(str(yol))
        if img is None:
            raise ValueError(f"Fotoğraf okunamadı: {yol}")
        return self.analiz_et(img, otopark=otopark, **kw)


# ----------------------------------------------------------------------------- komut satırı
def _kaydet(sonuc, kare, cikti: Path):
    (cikti / "frames").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cikti / sonuc["annotated_frame"]), kare)
    (cikti / f"{sonuc['frame_id']:06d}.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Otopark doluluk tespiti (CNN + ROI)")
    ap.add_argument("girdi", help="Fotoğraf, fotoğraf klasörü ya da video dosyası")
    ap.add_argument("--otopark", required=True, help="ROI adı: rois/rois_<AD>.json (örn. UFPR04, UFPR05, PUCPR)")
    ap.add_argument("--cikti", default="sonuclar", help="Çıktı klasörü (varsayılan: sonuclar)")
    ap.add_argument("--her", type=int, default=config.VIDEO_HER, help=f"Videoda her N karede bir analiz (varsayılan {config.VIDEO_HER})")
    ap.add_argument("--rois", default=str(config.ROIS_DIR), help="ROI klasörü")
    ap.add_argument("--log", default=None, help="Kayıt seviyesi: DEBUG / INFO / WARNING")
    a = ap.parse_args()
    config.log_kur(a.log)

    analizci, cikti, girdi = OtoparkAnalizci(rois_dir=a.rois), Path(a.cikti), Path(a.girdi)
    VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
    if girdi.is_dir():
        dosyalar = sorted(p for p in girdi.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for p in dosyalar:
            s, k = analizci.analiz_et_dosya(p, a.otopark, source=p.name); _kaydet(s, k, cikti)
    elif girdi.suffix.lower() in VIDEO:
        cap, i, n = cv2.VideoCapture(str(girdi)), 0, 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % a.her == 0:
                s, k = analizci.analiz_et(frame, otopark=a.otopark, frame_id=n, source=girdi.name,
                                          timestamp=f"t+{i / fps:.1f}s")
                _kaydet(s, k, cikti); n += 1
            i += 1
        cap.release()
    else:
        s, k = analizci.analiz_et_dosya(girdi, a.otopark); _kaydet(s, k, cikti)
        print(json.dumps(s["summary"], ensure_ascii=False))
    print(f"✅ Çıktılar: {cikti.resolve()}")


if __name__ == "__main__":
    main()
