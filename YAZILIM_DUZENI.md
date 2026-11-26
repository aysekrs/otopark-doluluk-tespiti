# Yazılım düzeni: ayarlar, kayıt tutma, testler

Bu dosya projeye sonradan eklenen dört şeyi anlatır. Modelin ve arayüzün çalışma şekli değişmedi;
aynı fotoğrafa yine aynı sonucu verir.

## 1. Ayar dosyası — `config.py`

Eskiden eşik, port, klasör yolları gibi değerler kodun farklı yerlerine dağılmıştı. Şimdi hepsi tek dosyada:

| Ayar | Varsayılan | Ne işe yarar |
|---|---|---|
| `MODEL_DIR`, `ROIS_DIR`, `ORNEK_DIR`, `WEB_DIR` | paket içindeki klasörler | model, park yeri haritaları, örnekler, arayüz |
| `KARE_DIR` | `api_kareler/` | API'nin kaydettiği boyanmış kareler |
| `LOG_DIR` | `loglar/` | kayıt dosyaları |
| `ESIK` | `None` (→ `model/config.json`'daki 0.2308) | boş/dolu eşiği |
| `CIHAZ` | `None` (GPU varsa GPU) | `cpu` / `cuda` |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | `python api.py` ile açılan sunucu |
| `KARE_SAKLA` | 200 | `api_kareler/` en fazla bu kadar kare tutar, eskiler silinir |
| `MAX_DOSYA_MB` | 15 | daha büyük yüklemeler reddedilir |
| `GUVEN_UYARI` | 0.75 | güveni bunun altındaki yerler için uyarı yazılır |
| `OTOPARK_BILGI` | 4 otopark | arayüzde otopark düğmesinin altındaki açıklama |
| `LOG_SEVIYE` | `INFO` | `DEBUG` / `INFO` / `WARNING` |

Her ayar kodu değiştirmeden ortam değişkeniyle de ezilebilir, örneğin `set OTOPARK_PORT=8080`.

## 2. Kayıt tutma (logging)

`print` yerine Python'un `logging` modülü kullanılıyor. Kayıtlar hem konsola hem `loglar/otopark.log`
dosyasına yazılır (dosya 1 MB'ı geçince yenisine geçer, 3 eski dosya saklanır). Örnek:

```
2026-11-26 14:10:02 | INFO    | otopark.model | Model yüklendi: resnet18_en_iyi.pt (cihaz: cpu)
2026-11-26 14:10:02 | INFO    | otopark.model | Analizci hazır: eşik 0.2308, ROI klasörü ...\rois, otoparklar {'PUCPR': 100, 'UFPR04': 28, 'UFPR05': 40}
2026-11-26 14:10:15 | INFO    | otopark.model | UFPR04_1_2012-12-20_13_20_08.jpg kare 0: 28 yer, 27 dolu, 1 boş, 41 ms
2026-11-26 14:10:15 | WARNING | otopark.model | UFPR04_1_2012-12-20_13_20_08.jpg kare 0: 1 park yerinde model emin değil (güven < 0.75)
2026-11-26 14:10:15 | INFO    | otopark.api   | POST /analiz/ornek/UFPR04_1_2012-12-20_13_20_08.jpg → 200 (63 ms)
2026-11-26 14:10:40 | WARNING | otopark.api   | POST /analiz → 400 (3 ms)
```

Uyarı (WARNING) yazılan durumlar: model bazı yerlerde emin değil, fotoğraf park yeri haritasından küçük
(yanlış otopark seçilmiş olabilir), bilinmeyen otopark istendi, okunamayan dosya yüklendi.

## 3. Birim testleri — `tests/` (pytest)

Testler gerçek modeli kullanmaz: `tests/conftest.py` içinde parlak kesite "dolu", karanlığa "boş" diyen
bir **sahte model** var. Böylece testler torch ve GPU olmadan, 1 saniyenin altında çalışır.

- `tests/test_otopark.py` (Kişi 1): kesit alma, köşe sıralama, güven puanı, boş/dolu kararı, JSON alanları,
  kare numarası, zaman damgası, ROI dosyalarının geçerliliği, bozuk ROI/görüntü/eşik hataları, log kayıtları.
- `tests/test_api.py` (Kişi 2): tüm uçlar, fotoğraf yükleme, base64 görüntü, 400/404/422 hataları,
  klasör dışına çıkma denemesi, eski karelerin silinmesi, ana sayfa.

Çalıştırmak için (proje klasöründe, sanal ortam açıkken):

```
pip install pytest httpx
python -m pytest -v
```

Testler yazılırken gerçek bir hata da bulundu ve düzeltildi: park yeri haritasından küçük bir fotoğraf
yüklenince (örneğin telefonda küçültülmüş bir fotoğraf) analiz çöküyordu. Artık çökmüyor, uyarı yazıyor.

## 4. Otomatik test — `.github/workflows/testler.yml` (GitHub Actions)

Proje GitHub'a yüklenirse, her `push`'ta testler GitHub'ın sunucularında kendiliğinden çalışır
(Ubuntu ve Windows, Python 3.11 ve 3.13). Sonuç "Actions" sekmesinde görünür: yeşil tik geçti, kırmızı çarpı bozuldu.
