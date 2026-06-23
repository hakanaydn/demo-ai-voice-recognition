# Demo AI Voice Recognition

TensorFlow tabanli sesli komut tanima sistemi.

## Hedef Komutlar

- `stop` — Durdur
- `no` — Hayir
- `left` — Sol
- `right` — Sag
- `up` — Yukari
- `down` — Asagi
- `ok` — Tamam

## Klasor Yapisi

```
├── scripts/          # Veri seti indirme ve kurulum scriptleri
├── dataset/          # Veri seti indirme ve on isleme
├── tensorflow/       # TF Keras model egitimi
├── cpp/              # C++ real-time inference
├── models/           # Egitilmis modeller
└── tests/            # Test dosyalari
```

## Kurulum

```bash
# Bagimliliklari yukle
sudo apt-get install -y libasound2-dev libsndfile1-dev
pip install tensorflow numpy scipy librosa

# Veri setini indir
bash scripts/download_dataset.sh

# Modeli egit
python tensorflow/train.py

# C++ uygulamayi derle
cd cpp && mkdir build && cd build && cmake .. && make
```

## Kullanim

```bash
# C++ gercek zamanli komut tanima
./cpp/build/realtime
```
