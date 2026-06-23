# Demo AI Voice Recognition

TensorFlow tabanli sesli komut tanima sistemi. Google Speech Commands v0.02 veri seti ile
egitilmis CNN modeli kullanarak gercek zamanli sesli komut tespiti yapar.

## Hedef Komutlar

| Komut | Aciklama |
|-------|----------|
| `down` | Asagi |
| `left` | Sol |
| `no` | Hayir |
| `right` | Sag |
| `stop` | Durdur |
| `up` | Yukari |

> "ok" komutu Google Speech Commands v0.02 veri setinde bulunmadigi icin su an egitim disidir.
> Kendi "ok" ses orneklerinizi toplayip egitebilirsiniz.

Ek siniflar: `_silence_` (sessizlik), `_unknown_` (taninmayan kelime)

## Mimari

```
demo-ai-voice-recognition/
├── scripts/
│   └── download_dataset.sh     # Google Speech Commands indirme
├── dataset/
│   ├── download.py              # Python ile indirme
│   └── preprocess.py            # MFCC oznitelik cikarimi
├── tensorflow/
│   ├── model.py                 # CNN model tanimi (Conv2D)
│   └── train.py                 # Egitim + SavedModel/TFLite export
├── cpp/
│   ├── audio_capture.h/cpp      # ALSA ile mikrofon yakalama
│   ├── preprocess.h/cpp         # MFCC (C++ implementasyon)
│   ├── classifier.h/cpp         # TensorFlow C++ inference
│   ├── realtime.cpp             # Ana uygulama
│   └── CMakeLists.txt
├── models/                      # Egitilmis modeller
├── VERSION                      # Versiyon
└── version.h                    # C++ versiyon makrolari
```

## Gereksinimler

- Python 3.8+
- TensorFlow 2.x
- CMake 3.14+
- GCC 9+
- ALSA (libasound2-dev)
- Git

## Kurulum

```bash
# Bagimliliklari yukle
sudo apt-get install -y libasound2-dev libsndfile1-dev
pip install tensorflow numpy scipy

# Veri setini indir ve isle
bash scripts/download_dataset.sh
python3 dataset/preprocess.py

# Modeli egit
python3 tensorflow/train.py

# C++ uygulamayi derle
cd cpp && mkdir -p build && cd build && cmake .. && make -j$(nproc)
```

## Kullanim

```bash
# Yardim
./cpp/build/realtime --help

# Gercek zamanli calistirma
./cpp/build/realtime

# Ozel model ve esik degeri ile
./cpp/build/realtime --model ../models/saved_model --threshold 0.7 --count 3
```

### Parametreler

| Parametre | Varsayilan | Aciklama |
|-----------|------------|----------|
| `--model` | `../models/saved_model` | SavedModel dizini |
| `--threshold` | `0.6` | Guven esigi (0.0-1.0) |
| `--count` | `3` | Ardil tespit sayisi |
| `--help` | - | Yardim mesaji |
| `--version` | - | Versiyon bilgisi |

## Egitim Detaylari

- **Veri seti:** Google Speech Commands v0.02 (105,829 kayit, 35 kelime)
- **Sample rate:** 16 kHz
- **Frame:** 1 saniye (16000 ornek)
- **Oznitelik:** 13 MFCC katsayisi (512 FFT, 160 hop, 40 Mel filtre)
- **Model:** Conv2D (3 katman) + Global Average Pooling + Dense
- **Test accuracy:** %95.18
- **Cikti formatlari:** SavedModel, TFLite, TFLite (quantized)

## Versiyon Geçmişi

| Versiyon | Tarih | Aciklama |
|----------|------|----------|
| v0.1.0 | 2026-06-23 | Proje yapisi olusturuldu |
| v0.2.0 | 2026-06-23 | Veri seti indirme + MFCC isleme |
| v0.3.0 | 2026-06-23 | TensorFlow CNN egitimi + export |
| v0.4.0 | 2026-06-23 | C++ real-time mikrofon + inference |
| v1.0.0 | 2026-06-23 | Kararli surum |
