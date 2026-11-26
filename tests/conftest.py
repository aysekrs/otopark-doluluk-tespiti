"""
Testlerin ortak hazırlığı.

Gerçek ResNet18 modeli (torch, 45 MB ağırlık) testlerde KULLANILMAZ. Onun yerine "sahte model" var:
park yeri kesiti parlaksa (ortalama > 127) "dolu", karanlıksa "boş" der. Böylece testler
saniyeler içinde, GPU'suz ve torch kurmadan çalışır; GitHub Actions'ta da aynısı olur.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

PAKET = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAKET))

# API'nin kare ve log klasörlerini geçici bir yere yönlendir (proje klasörü kirlenmesin).
_GECICI = Path(tempfile.mkdtemp(prefix="otopark_test_"))
os.environ.setdefault("OTOPARK_KARE_DIR", str(_GECICI / "kareler"))
os.environ.setdefault("OTOPARK_LOG_DIR", str(_GECICI / "loglar"))
os.environ.setdefault("OTOPARK_LOG", "WARNING")


class SahteModel:
    """otopark._CNN ile aynı arayüz: (N,72,72,3) BGR kesitler → dolu olma olasılığı."""
    device = "sahte"

    def __init__(self, *args, **kwargs):
        self.cagri_sayisi = 0

    def __call__(self, patches):
        self.cagri_sayisi += 1
        return (patches.reshape(len(patches), -1).mean(1) > 127).astype(np.float32) * 0.98 + 0.01


# otopark._CNN'yi sahtesiyle değiştir: api.py içe aktarılınca gerçek model yüklenmeye çalışılmasın.
import otopark  # noqa: E402

otopark._CNN = SahteModel

KARE_KOSELERI = [[[100, 100], [200, 100], [200, 200], [100, 200]],
                 [[300, 100], [400, 100], [400, 200], [300, 200]],
                 [[500, 100], [600, 110], [590, 210], [495, 200]]]     # hafif eğik dörtgen


@pytest.fixture
def ornek_rois():
    return [{"id": i + 1, "points": p} for i, p in enumerate(KARE_KOSELERI)]


@pytest.fixture
def ornek_goruntu():
    """Siyah fotoğraf; sadece 2 numaralı park yeri beyaz (yani sahte modele göre dolu)."""
    img = np.zeros((300, 700, 3), np.uint8)
    import cv2
    cv2.fillPoly(img, [np.array(KARE_KOSELERI[1], np.int32)], (255, 255, 255))
    return img


@pytest.fixture
def analizci():
    return otopark.OtoparkAnalizci(_model=SahteModel())
