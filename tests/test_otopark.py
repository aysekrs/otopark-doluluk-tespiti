"""otopark.py (Kişi 1: model + ROI + JSON çıktısı) için birim testleri."""
import json

import cv2
import numpy as np
import pytest

import config
import otopark
from otopark import OtoparkAnalizci, _order_quad, ciz, kes, roi_dogrula

ZORUNLU_ALANLAR = {"source", "frame_id", "timestamp", "image_size", "method", "summary", "slots",
                   "annotated_frame", "processing_ms"}


# ----------------------------------------------------------------------------- görüntü işlemleri
def test_kose_siralama_saat_yonunde():
    karisik = [[10, 10], [0, 10], [10, 0], [0, 0]]
    assert _order_quad(karisik).tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]


@pytest.mark.parametrize("poligon", [
    [[10, 10], [60, 10], [60, 50], [10, 50]],                 # düz dikdörtgen
    [[10, 10], [60, 20], [55, 70], [5, 55]],                  # eğik dörtgen
    [[10, 10], [60, 10], [70, 40], [35, 70], [5, 40]],        # 5 köşeli
    [[10, 10], [10, 10], [40, 40], [40, 40]],                 # bozuk (tekrar eden köşe)
])
def test_kes_her_zaman_72x72_dondurur(poligon):
    img = np.random.default_rng(0).integers(0, 255, (100, 100, 3), np.uint8)
    k = kes(img, poligon, 72)
    assert k.shape == (72, 72, 3) and k.dtype == np.uint8


def test_kes_dogru_bolgeyi_alir():
    img = np.zeros((100, 100, 3), np.uint8)
    img[20:60, 20:60] = 200
    assert kes(img, [[20, 20], [59, 20], [59, 59], [20, 59]]).mean() > 190
    assert kes(img, [[70, 70], [95, 70], [95, 95], [70, 95]]).mean() == 0


def test_ciz_ayni_boyutta_kare_doner(ornek_goruntu, ornek_rois):
    slots = [dict(id=r["id"], polygon=r["points"], status=s) for r, s in zip(ornek_rois, ["empty", "occupied", None])]
    out = ciz(ornek_goruntu, slots)
    assert out.shape == ornek_goruntu.shape
    assert not np.array_equal(out, ornek_goruntu)


# ----------------------------------------------------------------------------- güven puanı
@pytest.mark.parametrize("p,beklenen", [(0.0, 1.0), (1.0, 1.0)])
def test_guven_uclarda_bir(analizci, p, beklenen):
    assert analizci._guven(p) == beklenen


def test_guven_esikte_yarim(analizci):
    assert analizci._guven(analizci.esik) == 0.5


def test_guven_hep_0_5_ile_1_arasinda(analizci):
    for p in np.linspace(0, 1, 101):
        assert 0.5 <= analizci._guven(float(p)) <= 1.0


# ----------------------------------------------------------------------------- analiz
def test_analiz_boş_dolu_dogru(analizci, ornek_goruntu, ornek_rois):
    sonuc, kare = analizci.analiz_et(ornek_goruntu, rois=ornek_rois)
    assert [s["status"] for s in sonuc["slots"]] == ["empty", "occupied", "empty"]
    assert sonuc["summary"] == {"total": 3, "occupied": 1, "empty": 2, "occupancy_rate": 0.333}
    assert kare.shape == ornek_goruntu.shape


def test_analiz_json_semasi(analizci, ornek_goruntu, ornek_rois):
    sonuc, _ = analizci.analiz_et(ornek_goruntu, rois=ornek_rois, source="test")
    assert ZORUNLU_ALANLAR <= sonuc.keys()
    assert sonuc["method"] == "cnn_roi"
    assert sonuc["image_size"] == {"width": 700, "height": 300}
    for s in sonuc["slots"]:
        assert {"id", "status", "confidence", "polygon"} <= s.keys()
        assert s["status"] in {"empty", "occupied"}
        assert 0.5 <= s["confidence"] <= 1.0
    json.dumps(sonuc)                                            # JSON'a çevrilebilmeli


def test_kare_numarasi_artar(analizci, ornek_goruntu, ornek_rois):
    ids = [analizci.analiz_et(ornek_goruntu, rois=ornek_rois)[0]["frame_id"] for _ in range(3)]
    assert ids == [0, 1, 2]


def test_park_yeri_yoksa_cokmez(analizci, ornek_goruntu):
    sonuc, _ = analizci.analiz_et(ornek_goruntu, rois=[])
    assert sonuc["summary"] == {"total": 0, "occupied": 0, "empty": 0, "occupancy_rate": 0.0}


def test_bos_goruntu_hata_verir(analizci, ornek_rois):
    with pytest.raises(ValueError):
        analizci.analiz_et(None, rois=ornek_rois)


def test_esik_disaridan_verilebilir(ornek_goruntu, ornek_rois):
    a = OtoparkAnalizci(_model=lambda p: np.full(len(p), 0.6, np.float32), esik=0.7)
    assert all(s["status"] == "empty" for s in a.analiz_et(ornek_goruntu, rois=ornek_rois)[0]["slots"])


def test_gecersiz_esik_reddedilir():
    with pytest.raises(ValueError):
        OtoparkAnalizci(_model=lambda p: p, esik=1.5)


def test_dosyadan_analiz_ve_zaman_damgasi(analizci, tmp_path):
    yol = tmp_path / "UFPR04_2013-01-22_21_00_16.jpg"
    cv2.imwrite(str(yol), np.zeros((720, 1280, 3), np.uint8))   # PKLot boyutu
    sonuc, _ = analizci.analiz_et_dosya(yol, otopark="UFPR04")
    assert sonuc["timestamp"] == "2013-01-22T21:00:16"
    assert sonuc["summary"]["total"] == len(analizci.rois("UFPR04"))


def test_okunamayan_dosya_hata_verir(analizci, tmp_path):
    bozuk = tmp_path / "bozuk.jpg"
    bozuk.write_bytes(b"bu bir resim degil")
    with pytest.raises(ValueError):
        analizci.analiz_et_dosya(bozuk, otopark="UFPR04")


# ----------------------------------------------------------------------------- ROI dosyaları
def test_uc_otopark_tanimli(analizci):
    assert analizci.otoparklar() == {"PUCPR": 100, "UFPR04": 28, "UFPR05": 40, "CNRPark8": 54}


def test_bilinmeyen_otopark_hata_verir(analizci, ornek_goruntu):
    with pytest.raises(ValueError):
        analizci.analiz_et(ornek_goruntu, otopark="YOK")


FOTO_BOYUTU = {"PUCPR": (1280, 720), "UFPR04": (1280, 720), "UFPR05": (1280, 720), "CNRPark8": (1000, 750)}


@pytest.mark.parametrize("otopark_adi", sorted(FOTO_BOYUTU))
def test_roi_dosyalari_gecerli(analizci, otopark_adi):
    rois = analizci.rois(otopark_adi)                         # içeride roi_dogrula çalışır
    pts = np.concatenate([np.asarray(r["points"]) for r in rois])
    w, h = FOTO_BOYUTU[otopark_adi]                           # PKLot 1280x720, CNRPark 1000x750
    assert pts[:, 0].max() <= w and pts[:, 1].max() <= h


def test_her_otoparkin_aciklamasi_var(analizci):
    assert set(analizci.otoparklar()) <= set(config.OTOPARK_BILGI)
    assert config.DIS_TEST_OTOPARKLARI <= set(config.OTOPARK_BILGI)


def test_her_otoparkin_ornek_fotografi_var(analizci):
    ornekler = [p.name for p in config.ORNEK_DIR.glob("*.jpg")]
    for ad in analizci.otoparklar():
        assert any(o.startswith(ad + "_") for o in ornekler), f"{ad} için ornek/ klasöründe fotoğraf yok"



@pytest.mark.parametrize("bozuk", [
    "liste degil",
    [{"id": 1}],                                              # points yok
    [{"id": 1, "points": [[0, 0], [1, 1]]}],                  # 2 köşe yetmez
    [{"id": 1, "points": [[0, 0], [5, 0], [5, 5]]}, {"id": 1, "points": [[0, 0], [5, 0], [5, 5]]}],  # aynı id
    [{"id": 1, "points": [[-3, 0], [5, 0], [5, 5]]}],         # negatif koordinat
])
def test_bozuk_roi_reddedilir(bozuk):
    with pytest.raises(ValueError):
        roi_dogrula(bozuk)


# ----------------------------------------------------------------------------- model ayarları
def test_model_config_dosyasi_duzgun():
    cfg = json.loads((config.MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    assert {"agirlik", "esik", "patch", "crop", "in_size", "mean", "std"} <= cfg.keys()
    assert 0 < cfg["esik"] < 1
    assert cfg["patch"] >= cfg["crop"]


def test_analizci_config_esigini_kullanir(analizci):
    cfg = json.loads((config.MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    assert analizci.esik == pytest.approx(cfg["esik"])


# ----------------------------------------------------------------------------- kayıt tutma
def test_analiz_log_yazar(analizci, ornek_goruntu, ornek_rois, caplog):
    with caplog.at_level("INFO", logger="otopark.model"):
        analizci.analiz_et(ornek_goruntu, rois=ornek_rois, source="logtest")
    assert any("logtest" in r.message and "1 dolu" in r.message for r in caplog.records)


def test_emin_olunmayan_yer_uyari_yazar(ornek_goruntu, ornek_rois, caplog):
    a = OtoparkAnalizci(_model=lambda p: np.full(len(p), 0.25, np.float32))   # eşiğe çok yakın
    with caplog.at_level("WARNING", logger="otopark.model"):
        a.analiz_et(ornek_goruntu, rois=ornek_rois)
    assert any("emin değil" in r.message for r in caplog.records)


def test_kucuk_fotograf_cokmez_ve_uyarir(analizci, caplog):
    """Küçültülmüş bir fotoğraf yüklenirse park yerleri dışarıda kalır: çökmemeli, uyarı yazmalı."""
    kucuk = np.zeros((200, 300, 3), np.uint8)
    with caplog.at_level("WARNING", logger="otopark.model"):
        sonuc, _ = analizci.analiz_et(kucuk, otopark="UFPR04")
    assert sonuc["summary"]["total"] == 28
    assert any("küçük" in r.message for r in caplog.records)


# ----------------------------------------------------------------------------- dış veri testi betiği
def test_yolo_etiketi_poligona_cevrilir(tmp_path):
    from dis_test_cnrpark import yolo_kutulari
    e = tmp_path / "a.txt"
    e.write_text("1 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.1 0.1\n")
    kutular = list(yolo_kutulari(e, 1000, 750))
    assert [c for c, _ in kutular] == [1, 0]
    assert np.allclose(kutular[0][1], [[400, 225], [600, 225], [600, 525], [400, 525]])


def test_metrikler_dogru_hesaplanir():
    from dis_test_cnrpark import metrikler
    m = metrikler([1, 1, 0, 0], [0.9, 0.1, 0.8, 0.05], esik=0.5)
    assert (m["TP"], m["FN"], m["FP"], m["TN"]) == (1, 1, 1, 1)
    assert m["Accuracy"] == 0.5 and m["F1"] == 0.5
