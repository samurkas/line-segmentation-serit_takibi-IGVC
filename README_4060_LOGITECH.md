# RTX 4060 + Logitech kamera kullanimi

Bu proje artik varsayilan olarak Logitech USB kamera arar, kamerayi
1280x720 @ 30 FPS MJPG modunda acmaya calisir ve YOLO icin CUDA varsa
RTX 4060 uzerinden calisir.

## Ana surus calistirma

```bash
python3 lane_follow.py --base-throttle 0.25
```

Ayni ayarlari acik sekilde calistirmak icin:

```bash
./run_logitech_4060.sh
```

## Lane follower algoritmasi

`lane_follow.py` varsayilan olarak perspektif duzeltme acik calisir,
YOLO maskesindeki sol/sag seritlere polinom fit eder ve aradaki merkez
cizgisini hedefler. `steering`, hedef merkez ve serit egimine gore
hesaplanir; `throttle` ise donus buyudukce 0.25 ten asagi dogru yumusar.

Ayarlanabilir onemli parametreler:

```bash
python3 lane_follow.py --perspective off
python3 lane_follow.py --lookahead-ratio 0.78
python3 lane_follow.py --steering-smooth 0.58
python3 lane_follow.py --steer-throttle-drop 0.10
```

## Kamera kontrolu

```bash
python3 main.py --list-cameras
```

Kamera adi farkli gorunurse:

```bash
python3 main.py --usb-name C930
python3 main.py --usb-name C930e
python3 main.py --usb-name G930
python3 main.py --source auto
```

## GPU kontrolu

Kod `--device auto` ile CUDA gorurse `cuda:0`, goremezse CPU kullanir.
Bu makinede RTX 4060 icin hiz almak istiyorsan su komut calismali:

```bash
nvidia-smi
```

`nvidia-smi` calismiyorsa once NVIDIA surucusu duzeltilmeli. TensorRT
engine dosyalari baska PC den geldiyse uyumsuz olabilir; surucu
duzeldikten sonra bu makinede yeniden uret:

```bash
python3 export_tensorrt_4060.py
```

Sonra TensorRT testi:

```bash
python3 tensorrt_camera_test.py
```
