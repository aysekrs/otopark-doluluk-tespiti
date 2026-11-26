# Otopark Doluluk Tespiti

Otopark kamerasından gelen fotoğrafta her park yerinin **boş mu dolu mu** olduğunu bulan sistem.
Park yerleri önceden çizilmiş haritaya (ROI) göre fotoğraftan kesilir, ince ayarlı bir **ResNet18** modeli her birine
"boş" ya da "dolu" der. Sonuç bir JSON ve park yerleri boyanmış bir kare olarak döner; tarayıcıdan kullanılan bir
web arayüzü de var.

![Testler](../../actions/workflows/testler.yml/badge.svg)

## Sonuçlar

| Test | Yöntem | Park yeri | Doğruluk | F1 |
|---|---|---|---|---|
| PKLot test seti (ana sonuç) | **ResNet18 + ROI** | 118.235 | **%99,93** | 0,9992 |
| PKLot test seti | HOG + LBP + SVM | 118.235 | %98,41 | 0,982 |
| PKLot test seti | YOLO11m + ROI eşleştirme | 118.235 | %96,53 | 0,960 |
| Hiç görülmemiş kamera (çapraz test) | ResNet18 | — | %97,7 – %99,8 | 0,984 – 0,997 |
| Başka ülke: CNRPark+EXT, İtalya, ek eğitim yok | ResNet18 | 31.825 | %95,11 | 0,956 |

- Veri günlere göre bölündü: aynı günün fotoğrafları hem eğitimde hem testte yok.
- ResNet18 ile HOG+SVM arasındaki fark McNemar testine göre anlamlı (p < 0,001).
- Dış veri testinin ayrıntıları: [`dis_test_cnrpark/OKU.md`](dis_test_cnrpark/OKU.md)

## Klasörler

```
├─ otopark.py              model + park yeri kesme + JSON çıktısı (OtoparkAnalizci)
├─ api.py                  FastAPI sunucusu, web arayüzü bunu çağırır
├─ config.py               bütün ayarlar (eşik, port, klasörler, log)
├─ web/                    web arayüzü (index.html + fontlar)
├─ model/                  config.json (+ resnet18_en_iyi.pt, aşağıya bak)
├─ rois/                   park yeri haritaları: PUCPR (100), UFPR04 (28), UFPR05 (40), CNRPark8 (54, İtalya)
├─ ornek/                  arayüzdeki örnek fotoğraflar
├─ roi_ciz.py              yeni kamera için park yerlerini fareyle çizme aracı
├─ notebooklar/            eğitim ve değerlendirme defterleri (Gün 1–6, Colab/Kaggle)
├─ dis_test_cnrpark/       İtalya veri setindeki dış test sonuçları
├─ dis_test_cnrpark.py     dış testi tekrar üreten betik
├─ tests/                  pytest birim testleri (sahte modelle, torch gerekmez)
└─ .github/workflows/      GitHub Actions: her gönderimde testleri çalıştırır
```

## Kurulum (Windows)

1. **Modeli indir:** [Releases](../../releases) sayfasından `resnet18_en_iyi.pt` dosyasını indirip `model/` klasörüne koy
   (43 MB olduğu için kodun içinde değil).
2. Proje klasöründe komut penceresi aç ve şunları çalıştır:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. `baslat.bat` dosyasına çift tıkla. Birkaç saniye sonra tarayıcıda http://localhost:8000 açılır.

GPU gerekmez, işlemcide de çalışır. API belgeleri: http://localhost:8000/docs

## Kullanım

**Web arayüzü:** otoparkı seç, fotoğraf yükle ya da örneklerden birine tıkla, "Analiz et".
`CNRPark8` İtalya'daki CNRPark+EXT veri setinden, modelin eğitimde hiç görmediği bir kamera; genelleşmeyi canlı göstermek için eklendi.

**Komut satırı:**
```
python otopark.py ornek/UFPR04_1_2012-12-20_13_20_08.jpg --otopark UFPR04
python otopark.py video.mp4 --otopark UFPR05 --her 25
```

**Python'dan:**
```python
from otopark import OtoparkAnalizci
analizci = OtoparkAnalizci()
sonuc, kare = analizci.analiz_et_dosya("ornek/UFPR04_1_2012-12-20_13_20_08.jpg", otopark="UFPR04")
print(sonuc["summary"])    # {'total': 28, 'occupied': ..., 'empty': ..., 'occupancy_rate': ...}
```

**API uçları:** `GET /saglik`, `GET /otoparklar`, `GET /rois/{otopark}`, `POST /analiz?otopark=UFPR04` (form alanı `dosya`),
`GET /ornekler`, `POST /analiz/ornek/{ad}`, `GET /kareler/{ad}.jpg`

## Testler

```
pip install -r requirements-dev.txt
python -m pytest -v
```
54 test: model tarafı (`otopark.py`) ve sunucu tarafı (`api.py`). Ayrıntılar: [`YAZILIM_DUZENI.md`](YAZILIM_DUZENI.md)

## Veri

[PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/) (UFPR, Brezilya) ile eğitildi ve test edildi.
Dış test için [CNRPark+EXT](http://cnrpark.it/) (Pisa, İtalya) kullanıldı.
