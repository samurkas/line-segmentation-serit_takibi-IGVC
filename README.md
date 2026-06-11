# Şerit Takibi — YOLOv8 Segmentasyon + OpenCV | IGVC

Gerçek zamanlı şerit tespiti ve otonom araç yönlendirme sistemi.  
YOLOv8 segmentasyon modeli ve klasik görüntü işleme yöntemlerini bir arada kullanır.  
RTX 4060 + TensorRT ile hızlandırılmış, Logitech USB kamera destekli.

---

## Ne Yapar?

- Kameradan gelen görüntüde **beyaz şeritleri** tespit eder
- Sol ve sağ şerit arasındaki **merkezi** hesaplar
- Merkez sapmasına göre **direksiyon açısı** üretir (normalize edilmiş, -1.0 ile +1.0 arası)
- **TensorRT** ile GPU üzerinde gerçek zamanlı çalışır (~30 FPS, 1280×720)

---

## Yöntemler

Proje iki farklı şerit tespiti yaklaşımı içerir:

### 1. YOLOv8 Segmentasyon (`main.py`, `lane_follow.py`, `segment_only.py`)
- Fine-tune edilmiş YOLOv8 segmentasyon modeli ile şeritler piksel düzeyinde maskelenir
- Maskeler üzerinden **polinom fit** yapılarak şerit eğrisi çıkarılır
- Perspektif düzeltme (bird's-eye view) desteklenir
- `segment.pt` → `segment.onnx` → `segment.engine` (TensorRT) pipeline'ı

### 2. Klasik Görüntü İşleme (`line_tracker.py`)
- **HSV renk filtresi** ile beyaz piksel maskesi
- **Canny kenar tespiti** + **Hough dönüşümü** ile şerit çizgisi bulma
- Model gerektirmez, hafif ve hızlı

---

## Dosya Yapısı

```
main.py                  # Kamera yönetimi, YOLO inference, temel araçlar
lane_follow.py           # Perspektifli şerit takip algoritması (gelişmiş)
segment_only.py          # Sade YOLO segmentasyon + merkez takibi
line_tracker.py          # OpenCV tabanlı klasik şerit takibi
export_tensorrt_4060.py  # ONNX → TensorRT engine dönüştürme (RTX 4060)
tensorrt_camera_test.py  # TensorRT engine ile canlı kamera testi
run_logitech_4060.sh     # Tek komutla çalıştırma scripti
```

---

## Kurulum

```bash
pip install ultralytics opencv-python torch numpy
```

TensorRT için NVIDIA sürücüsü ve TensorRT kütüphanesi gerekmektedir.

---

## Kullanım

### YOLO ile şerit takibi (önerilen)
```bash
python3 lane_follow.py --base-throttle 0.25
```

### Klasik OpenCV ile şerit takibi
```bash
python3 line_tracker.py
```

### Canlı ayar paneli ile çalıştır
```bash
python3 line_tracker.py --tune
```

### TensorRT engine üret (RTX 4060)
```bash
python3 export_tensorrt_4060.py
```

### Kameraları listele
```bash
python3 main.py --list-cameras
```

### Hazır script ile çalıştır
```bash
./run_logitech_4060.sh
```

---

## Önemli Parametreler

| Parametre | Açıklama | Varsayılan |
|---|---|---|
| `--source` | Kamera kaynağı: `usb`, `auto`, index | `usb` |
| `--usb-name` | USB kamera adı filtresi | `Logitech` |
| `--conf` | YOLO güven eşiği | `0.25` |
| `--roi-start` | Takip bölgesinin başlangıcı (ekran yüksekliği oranı) | `0.55` |
| `--kp` | Oransal kontrol kazancı | `0.75` |
| `--perspective` | Perspektif düzeltme | `on` |
| `--base-throttle` | Temel gaz değeri | `0.25` |

---

## Donanım

- **GPU:** NVIDIA RTX 4060
- **Kamera:** Logitech USB (1280×720 @ 30 FPS, MJPG)
- **İşletim Sistemi:** Ubuntu (Linux)

---

## Proje Bağlamı

Bu proje **IGVC (Intelligent Ground Vehicle Competition)** için geliştirilmiştir.  
Otonom aracın dış mekân parkurundaki beyaz şeritleri takip etmesi amacıyla tasarlanmıştır.
