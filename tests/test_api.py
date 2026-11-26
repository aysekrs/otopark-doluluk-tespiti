"""api.py (Kişi 2: web sunucusu) için testler. Sunucuyu gerçekten açmadan, FastAPI'nin test istemcisiyle."""
import base64

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402

istemci = TestClient(api.app)


def _jpg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture
def fotograf():
    img = np.zeros((720, 1280, 3), np.uint8)
    return _jpg(img)


def test_saglik():
    r = istemci.get("/saglik")
    assert r.status_code == 200 and r.json()["durum"] == "ok"


def test_otoparklar():
    r = istemci.get("/otoparklar")
    assert r.status_code == 200
    assert {o["id"] for o in r.json()} == {"PUCPR", "UFPR04", "UFPR05", "CNRPark8"}
    italya = next(o for o in r.json() if o["id"] == "CNRPark8")
    assert italya["dis_test"] is True and italya["park_yeri_sayisi"] == 54
    assert r.json()[-1]["id"] == "CNRPark8"                                  # dış test otoparkı en sonda


def test_rois():
    r = istemci.get("/rois/UFPR04")
    assert r.status_code == 200 and len(r.json()) == 28


def test_bilinmeyen_otopark_rois_404():
    assert istemci.get("/rois/YOK").status_code == 404


def test_analiz_fotograf_yukleme(fotograf):
    r = istemci.post("/analiz", params={"otopark": "UFPR04"}, files={"dosya": ("a.jpg", fotograf, "image/jpeg")})
    assert r.status_code == 200
    j = r.json()
    assert j["summary"]["total"] == 28 and j["summary"]["occupied"] == 0     # siyah fotoğraf → hepsi boş
    assert j["source"] == "a.jpg"
    assert istemci.get(j["annotated_frame"]).status_code == 200            # boyanmış kare indirilebilmeli


def test_analiz_base64_goruntu(fotograf):
    r = istemci.post("/analiz", params={"otopark": "UFPR05", "goruntu": "true"},
                     files={"dosya": ("a.jpg", fotograf, "image/jpeg")})
    resim = cv2.imdecode(np.frombuffer(base64.b64decode(r.json()["annotated_frame_base64"]), np.uint8), 1)
    assert resim.shape == (720, 1280, 3)


def test_analiz_bozuk_dosya_400():
    r = istemci.post("/analiz", params={"otopark": "UFPR04"}, files={"dosya": ("a.jpg", b"resim degil", "image/jpeg")})
    assert r.status_code == 400


def test_analiz_bilinmeyen_otopark_404(fotograf):
    r = istemci.post("/analiz", params={"otopark": "YOK"}, files={"dosya": ("a.jpg", fotograf, "image/jpeg")})
    assert r.status_code == 404


def test_analiz_otopark_verilmezse_422(fotograf):
    assert istemci.post("/analiz", files={"dosya": ("a.jpg", fotograf, "image/jpeg")}).status_code == 422


def test_ornekler_ve_ornek_analizi():
    adlar = istemci.get("/ornekler").json()
    if not adlar:
        pytest.skip("ornek/ klasöründe fotoğraf yok")
    r = istemci.post(f"/analiz/ornek/{adlar[0]}")
    assert r.status_code == 200 and r.json()["summary"]["total"] > 0


def test_olmayan_ornek_404():
    assert istemci.post("/analiz/ornek/yok.jpg").status_code == 404


def test_klasor_disina_cikilamaz():
    assert istemci.post("/analiz/ornek/..%5Cconfig.py").status_code == 404


def test_eski_kareler_silinir(fotograf, monkeypatch):
    monkeypatch.setattr(api.config, "KARE_SAKLA", 2)
    for _ in range(4):
        istemci.post("/analiz", params={"otopark": "UFPR04"}, files={"dosya": ("a.jpg", fotograf, "image/jpeg")})
    assert len(list(api.KARE_DIR.glob("*.jpg"))) <= 2


def test_ana_sayfa():
    r = istemci.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()
