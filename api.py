"""
FastAPI sunucusu — web arayüzü bunu çağırır.

Çalıştır:   python api.py                       (port ve adres config.py'den gelir)
       ya da uvicorn api:app --port 8000
Belgeler:   http://localhost:8000/docs   (tarayıcıdan deneyebilirsin)

Uçlar:
  GET  /saglik                 → sunucu ayakta mı
  GET  /otoparklar             → tanımlı otoparklar, park yeri sayıları ve açıklamaları
  POST /analiz?otopark=UFPR04  → fotoğraf yükle (form alanı: dosya) → sonuç JSON'u
       &goruntu=true           → boyanmış kareyi base64 olarak da döndür
  GET  /kareler/{ad}.jpg       → boyanmış kareyi görüntü olarak ver (JSON'daki annotated_frame yolu)
  GET  /ornekler               → paketteki örnek fotoğrafların listesi
  POST /analiz/ornek/{ad}      → örnek fotoğrafı analiz et (dosya yüklemeden demo)
  GET  /                       → web arayüzü (web/index.html)
  GET  /ornek/{ad}.jpg         → örnek fotoğrafın kendisi (arayüzdeki küçük resimler için)
  GET  /rois/{otopark}         → park yeri haritası (arayüz analizden önce fotoğrafın üstüne çizer)

Tüm ayarlar config.py'de; her istek loglar/otopark.log dosyasına kaydedilir.
"""
import base64
import itertools
import logging
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config
from otopark import OtoparkAnalizci

config.log_kur()
log = logging.getLogger("otopark.api")

KARE_DIR, ORNEK_DIR, WEB_DIR = config.KARE_DIR, config.ORNEK_DIR, config.WEB_DIR
for _d in (KARE_DIR, ORNEK_DIR, WEB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Otopark Doluluk API", version="1.1",
              description="Kamera görüntüsünden boş/dolu park yeri tespiti (ResNet18 + ROI).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/kareler", StaticFiles(directory=KARE_DIR), name="kareler")
app.mount("/ornek", StaticFiles(directory=ORNEK_DIR), name="ornek")
app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")

analizci = OtoparkAnalizci()
_sayac = itertools.count()


@app.middleware("http")
async def istek_kaydi(request: Request, call_next):
    """Her isteği süresiyle birlikte kaydeder (statik dosyalar hariç, kalabalık olmasın)."""
    t0 = time.time()
    yanit = await call_next(request)
    yol = request.url.path
    if not yol.startswith(("/kareler", "/ornek/", "/web")):
        seviye = logging.WARNING if yanit.status_code >= 400 else logging.INFO
        log.log(seviye, "%s %s → %d (%.0f ms)", request.method, yol, yanit.status_code, (time.time() - t0) * 1000)
    return yanit


def _eski_kareleri_sil():
    """api_kareler klasörü sonsuza kadar büyümesin: en yeni KARE_SAKLA kadarını tut."""
    kareler = sorted(KARE_DIR.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
    for p in kareler[:max(0, len(kareler) - config.KARE_SAKLA)]:
        p.unlink(missing_ok=True)


def _isle(img, otopark, goruntu, timestamp=None, source=None):
    if otopark not in analizci.otoparklar():
        raise HTTPException(404, f"Bilinmeyen otopark '{otopark}'. Tanımlılar: {list(analizci.otoparklar())}")
    fid = next(_sayac)
    sonuc, kare = analizci.analiz_et(img, otopark=otopark, frame_id=fid, timestamp=timestamp,
                                     source=source, kare_yolu=f"/kareler/{fid:06d}.jpg")
    cv2.imwrite(str(KARE_DIR / f"{fid:06d}.jpg"), kare)
    _eski_kareleri_sil()
    if goruntu:
        sonuc["annotated_frame_base64"] = base64.b64encode(cv2.imencode(".jpg", kare)[1]).decode()
    return sonuc


@app.get("/saglik")
def saglik():
    return {"durum": "ok", "cihaz": getattr(analizci.model, "device", "?"), "esik": analizci.esik}


@app.get("/otoparklar")
def otoparklar():
    sirali = sorted(analizci.otoparklar().items(), key=lambda kv: (kv[0] in config.DIS_TEST_OTOPARKLARI, kv[0]))
    return [{"id": k, "park_yeri_sayisi": v, "aciklama": config.OTOPARK_BILGI.get(k, ""),
             "dis_test": k in config.DIS_TEST_OTOPARKLARI} for k, v in sirali]   # dış test otoparkı en sonda


@app.post("/analiz")
async def analiz(dosya: UploadFile = File(...), otopark: str = Query(..., examples=["UFPR04"]),
                 goruntu: bool = Query(False, description="Boyanmış kareyi base64 olarak da döndür")):
    veri = await dosya.read()
    if len(veri) > config.MAX_DOSYA_MB * 1024 * 1024:
        raise HTTPException(413, f"Dosya çok büyük (en fazla {config.MAX_DOSYA_MB} MB).")
    img = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR) if veri else None
    if img is None:
        log.warning("Okunamayan dosya yüklendi: %s", dosya.filename)
        raise HTTPException(400, "Görüntü okunamadı (jpg/png gönder).")
    return _isle(img, otopark, goruntu, source=dosya.filename)


@app.get("/rois/{otopark}")
def rois(otopark: str):
    """Seçilen otoparkın park yeri haritası (arayüz analizden önce fotoğrafın üstüne çizer)."""
    if otopark not in analizci.otoparklar():
        raise HTTPException(404, f"Bilinmeyen otopark '{otopark}'.")
    return analizci.rois(otopark)


@app.get("/ornekler")
def ornekler():
    return sorted(p.name for p in ORNEK_DIR.glob("*.jpg"))


@app.post("/analiz/ornek/{ad}")
def analiz_ornek(ad: str, goruntu: bool = False):
    p = ORNEK_DIR / ad
    if "/" in ad or "\\" in ad or ".." in ad or not p.is_file():
        raise HTTPException(404, f"Örnek yok: {ad}")
    otopark = ad.split("_")[0]                     # örnek adları: <OTOPARK>_<n>_<tarih>.jpg
    return _isle(cv2.imread(str(p)), otopark, goruntu, source=ad)


@app.get("/", include_in_schema=False)
def ana_sayfa():
    sayfa = WEB_DIR / "index.html"
    if not sayfa.exists():
        raise HTTPException(404, "web/index.html bulunamadı.")
    return FileResponse(sayfa)


if __name__ == "__main__":
    import uvicorn
    log.info("Sunucu başlıyor: http://%s:%d", config.HOST, config.PORT)
    uvicorn.run(app, host=config.HOST, port=config.PORT)
