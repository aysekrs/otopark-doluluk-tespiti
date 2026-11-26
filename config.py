"""
Ayar dosyası — projedeki bütün ayarlar burada, tek yerde.

Bir şeyi değiştirmek istersen kodun içinde aramak yerine buraya bak.
Her ayar ortam değişkeniyle de ezilebilir (kodu değiştirmeden), örneğin Windows'ta:
    set OTOPARK_PORT=8080
    python api.py
"""
from __future__ import annotations

import logging
import logging.handlers
import os
from pathlib import Path

PAKET_DIR = Path(__file__).resolve().parent


def _yol(ad: str, varsayilan: Path) -> Path:
    return Path(os.environ.get(ad, varsayilan))


# ----------------------------------------------------------------------------- klasörler
MODEL_DIR = _yol("OTOPARK_MODEL_DIR", PAKET_DIR / "model")      # resnet18_en_iyi.pt + config.json
ROIS_DIR = _yol("OTOPARK_ROIS_DIR", PAKET_DIR / "rois")         # rois_<OTOPARK>.json park yeri haritaları
ORNEK_DIR = _yol("OTOPARK_ORNEK_DIR", PAKET_DIR / "ornek")      # arayüzdeki örnek fotoğraflar
WEB_DIR = _yol("OTOPARK_WEB_DIR", PAKET_DIR / "web")            # index.html ve fontlar
KARE_DIR = _yol("OTOPARK_KARE_DIR", PAKET_DIR / "api_kareler")  # API'nin kaydettiği boyanmış kareler
LOG_DIR = _yol("OTOPARK_LOG_DIR", PAKET_DIR / "loglar")         # kayıt (log) dosyaları

# ----------------------------------------------------------------------------- otoparklar
# Arayüzde otopark düğmesinin altında görünen kısa açıklama. Yeni otopark = rois/rois_<AD>.json + buraya bir satır.
OTOPARK_BILGI = {
    "PUCPR": "PKLot · Brezilya",
    "UFPR04": "PKLot · Brezilya",
    "UFPR05": "PKLot · Brezilya",
    "CNRPark8": "İtalya · model hiç görmedi",
}
DIS_TEST_OTOPARKLARI = {"CNRPark8"}                             # eğitimde hiç kullanılmamış otoparklar

# ----------------------------------------------------------------------------- model
# Boş/dolu eşiği. None ise model/config.json'daki eşik kullanılır (val setinde F1'e göre seçilen 0.2308).
ESIK: float | None = float(os.environ["OTOPARK_ESIK"]) if os.environ.get("OTOPARK_ESIK") else None
CIHAZ: str | None = os.environ.get("OTOPARK_CIHAZ") or None      # None → GPU varsa cuda, yoksa cpu
BATCH = 512                                                      # modelin tek seferde baktığı park yeri sayısı
GUVEN_UYARI = 0.75                                               # güveni bunun altındaki yerler için uyarı yazılır
                                                                 # (arayüzdeki "emin değil" işaretiyle aynı sınır)

# ----------------------------------------------------------------------------- sunucu (api.py)
HOST = os.environ.get("OTOPARK_HOST", "127.0.0.1")
PORT = int(os.environ.get("OTOPARK_PORT", "8000"))
KARE_SAKLA = int(os.environ.get("OTOPARK_KARE_SAKLA", "200"))   # api_kareler'de en fazla bu kadar kare tutulur
MAX_DOSYA_MB = 15                                                # bundan büyük yüklemeler reddedilir

# ----------------------------------------------------------------------------- komut satırı (otopark.py)
VIDEO_HER = 25                                                   # videoda her N karede bir analiz

# ----------------------------------------------------------------------------- kayıt tutma (logging)
LOG_SEVIYE = os.environ.get("OTOPARK_LOG", "INFO")               # DEBUG / INFO / WARNING / ERROR
LOG_DOSYAYA = os.environ.get("OTOPARK_LOG_DOSYA", "1") != "0"    # loglar/otopark.log dosyasına da yaz
_LOG_BICIM = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def log_kur(seviye: str | None = None) -> None:
    """Kayıt tutmayı bir kez ayarlar: hem konsola hem loglar/otopark.log dosyasına yazar.
    Dosya 1 MB'ı geçince yenisine geçer, en fazla 3 eski dosya saklanır."""
    kok = logging.getLogger("otopark")
    if getattr(kok, "_kuruldu", False):
        return
    kok.setLevel(seviye or LOG_SEVIYE)
    bicim = logging.Formatter(_LOG_BICIM, "%Y-%m-%d %H:%M:%S")
    konsol = logging.StreamHandler()
    konsol.setFormatter(bicim)
    kok.addHandler(konsol)
    if LOG_DOSYAYA:
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            dosya = logging.handlers.RotatingFileHandler(LOG_DIR / "otopark.log", maxBytes=1_000_000,
                                                         backupCount=3, encoding="utf-8")
            dosya.setFormatter(bicim)
            kok.addHandler(dosya)
        except OSError as e:                                     # klasör yazılamıyorsa sadece konsol
            kok.warning("Log dosyası açılamadı (%s), sadece konsola yazılacak.", e)
    kok.propagate = False
    kok._kuruldu = True
