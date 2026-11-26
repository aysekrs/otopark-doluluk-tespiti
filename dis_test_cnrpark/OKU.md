# Dış veri testi: CNRPark+EXT

**Soru:** PKLot'ta (Brezilya) eğitilen model, hiç görmediği başka bir ülkedeki otoparkta da çalışıyor mu?

**Ne yapıldı:** `resnet18_en_iyi.pt` modeli **hiç yeniden eğitilmeden**, eşiği de değiştirilmeden (0.2308)
CNRPark+EXT veri setinin test bölümünde çalıştırıldı. Bu veri seti İtalya'da (Pisa, CNR kampüsü) 9 farklı
kamerayla, farklı hava koşullarında (güneşli, bulutlu, yağmurlu) çekilmiş. 896 fotoğraf, 31.825 park yeri.
Park yeri kutuları ve boş/dolu etiketleri veri setinin kendisinden geliyor
(YOLO biçimine çevrilmiş hâli: github.com/dhyeyshah28801/ParkVision → CNRPark_YOLO/test).
Tekrar üretmek için: `python dis_test_cnrpark.py CNRPark_YOLO/test`

**Sonuç (tamamı):** Accuracy %95,11 · Precision 0,988 · Recall 0,927 · F1 0,956 · ROC AUC 0,988
(PKLot test setinde: Accuracy %99,93 · F1 0,9992)

| Kamera | Park yeri | Accuracy | F1 |
|---|---|---|---|
| camera1 | 3430 | %85,3 | 0,872 |
| camera2 | 891 | %95,6 | 0,966 |
| camera3 | 2100 | %90,8 | 0,918 |
| camera4 | 3700 | %97,4 | 0,977 |
| camera5 | 4600 | %97,3 | 0,976 |
| camera6 | 4356 | %97,1 | 0,973 |
| camera7 | 4600 | %95,6 | 0,956 |
| camera8 | 5292 | %97,6 | 0,978 |
| camera9 | 2856 | %95,0 | 0,958 |

**Yorum:**
- Model başka ülkede, başka kamerada, hiç ek eğitim almadan park yerlerinin %95'ini doğru biliyor.
  9 kameranın 6'sında %95'in üstünde.
- Hataların büyük çoğunluğu "dolu yere boş deme" (FN 1344, FP 213). Model emin olmadığında "boş" tarafına kayıyor.
- En kötü kamera camera1 (%85). `hata_ornegi_camera1.jpg`: kırmızı = gerçekte dolu, yeşil = gerçekte boş,
  kalın çerçeve + X = modelin yanıldığı yer. Hatalar kameraya doğru vuran güneş (parlama), uzaktaki küçük
  park yerleri ve ağaç dallarının arabayı kapattığı yerlerde toplanıyor.
- PKLot'a göre düşüş (%99,9 → %95,1) beklenen bir şey: kamera açısı, park yeri kutusunun şekli (CNRPark'ta eksene
  paralel kare, PKLot'ta eğik dörtgen) ve görüntü kalitesi farklı. Yeni bir otoparkta kullanılacaksa o otoparktan
  az miktarda etiketli veriyle kısa bir ince ayar yapılması önerilir.

**Dosyalar:** `sonuc.json` (tüm metrikler), `kamera_bazinda.csv`, `hata_ornegi_camera1.jpg`
