import os
import sys
import numpy as np
import scipy.io.wavfile as wav
import json

RAW_DIR = os.path.join("dataset", "raw")
OUT_DIR = os.path.join("dataset", "processed")
TARGET_WORDS = ["stop", "no", "left", "right", "up", "down", "ok"]
SAMPLE_RATE = 16000
DURATION = 1.0
N_SAMPLES = int(SAMPLE_RATE * DURATION)
N_MFCC = 13
N_FFT = 512
HOP_LENGTH = 160

def preemphasis(signal, coeff=0.97):
    return np.append(signal[0], signal[1:] - coeff * signal[:-1])

def framesig(signal, frame_len, hop_len):
    n_frames = 1 + (len(signal) - frame_len) // hop_len
    frames = np.zeros((n_frames, frame_len))
    for i in range(n_frames):
        start = i * hop_len
        frames[i] = signal[start:start + frame_len]
    return frames

def hz2mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)

def mel2hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)

def mfcc(signal, samplerate, n_mfcc=13, n_fft=512, hop_length=160, n_mels=40):
    signal = preemphasis(signal)
    frame_len = n_fft
    frames = framesig(signal, frame_len, hop_length)
    window = np.hamming(frame_len)
    frames = frames * window
    mag_spec = np.abs(np.fft.rfft(frames, n=frame_len))
    mag_spec = mag_spec ** 2
    low_mel = 0
    high_mel = hz2mel(samplerate / 2)
    mel_bins = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_bins = mel2hz(mel_bins)
    fft_bins = np.floor((frame_len + 1) * hz_bins / samplerate).astype(int)
    filterbank = np.zeros((n_mels, mag_spec.shape[1]))
    for m in range(1, n_mels + 1):
        f_m_minus = int(fft_bins[m - 1])
        f_m = int(fft_bins[m])
        f_m_plus = int(fft_bins[m + 1])
        for k in range(f_m_minus, f_m):
            filterbank[m - 1, k] = (k - f_m_minus) / (f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            filterbank[m - 1, k] = (f_m_plus - k) / (f_m_plus - f_m)
    mel_spec = np.dot(mag_spec, filterbank.T)
    mel_spec = np.where(mel_spec == 0, np.finfo(float).eps, mel_spec)
    log_mel_spec = np.log(mel_spec)
    dct = np.zeros((n_mfcc, n_mels))
    for i in range(n_mfcc):
        for j in range(n_mels):
            dct[i, j] = np.cos(np.pi * i * (j + 0.5) / n_mels)
    mfccs = np.dot(log_mel_spec, dct.T)
    return mfccs

def load_wav(path, target_sr=16000, target_len=16000):
    try:
        sr, data = wav.read(path)
        if sr != target_sr:
            print(f"  Uyumsuz sample rate: {sr}, atlaniyor: {path}")
            return None
        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)
        if len(data) < target_len:
            pad = target_len - len(data)
            data = np.pad(data, (0, pad), mode="constant")
        elif len(data) > target_len:
            data = data[:target_len]
        return data
    except Exception as e:
        print(f"  Hata: {path} - {e}")
        return None

def process():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_dirs = set(d for d in os.listdir(RAW_DIR)
                   if os.path.isdir(os.path.join(RAW_DIR, d)))
    available_targets = sorted([w for w in TARGET_WORDS if w in all_dirs])
    missing_targets = [w for w in TARGET_WORDS if w not in all_dirs]
    if missing_targets:
        print(f"UYARI: Su hedef komutlar veri setinde bulunamadi: {missing_targets}")
    print(f"Hedef komutlar: {available_targets}")

    X, y = [], []
    label_map = {}
    for idx, word in enumerate(available_targets):
        label_map[word] = idx

    silence_label = len(available_targets)
    unknown_label = len(available_targets) + 1
    n_classes = len(available_targets) + 2

    print(f"Siniflar: {list(label_map.keys())} + silence({silence_label}) + unknown({unknown_label})")

    for word in available_targets:
        word_dir = os.path.join(RAW_DIR, word)
        files = [f for f in os.listdir(word_dir) if f.endswith(".wav")]
        for fname in files:
            path = os.path.join(word_dir, fname)
            signal = load_wav(path)
            if signal is not None:
                feat = mfcc(signal, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)
                X.append(feat)
                y.append(label_map[word])
        print(f"  {word}: {len(files)} dosya islendi")

    background_dir = os.path.join(RAW_DIR, "_background_noise_")
    if os.path.isdir(background_dir):
        bg_files = [f for f in os.listdir(background_dir) if f.endswith(".wav")]
        for fname in bg_files:
            path = os.path.join(background_dir, fname)
            signal = load_wav(path)
            if signal is not None:
                n_segments = len(signal) // N_SAMPLES
                for i in range(n_segments):
                    seg = signal[i * N_SAMPLES:(i + 1) * N_SAMPLES]
                    feat = mfcc(seg, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)
                    X.append(feat)
                    y.append(silence_label)
                print(f"  _silence_ ({fname}): {n_segments} segment")

    other_dirs = [d for d in os.listdir(RAW_DIR)
                  if os.path.isdir(os.path.join(RAW_DIR, d))
                  and d not in available_targets
                  and not d.startswith("_")]
    for word in other_dirs:
        word_dir = os.path.join(RAW_DIR, word)
        files = [f for f in os.listdir(word_dir) if f.endswith(".wav")]
        count = 0
        for fname in files:
            if count >= 500:
                break
            path = os.path.join(word_dir, fname)
            signal = load_wav(path)
            if signal is not None:
                feat = mfcc(signal, SAMPLE_RATE, N_MFCC, N_FFT, HOP_LENGTH)
                X.append(feat)
                y.append(unknown_label)
                count += 1
        print(f"  _unknown_ ({word}): {count} dosya")

    X = np.array(X)
    y = np.array(y)
    print(f"\nToplam ornek: {len(X)}")
    print(f"MFCC boyutu: {X.shape[1]}x{X.shape[2]}")

    idx = np.random.RandomState(42).permutation(len(X))
    X, y = X[idx], y[idx]

    n_total = len(X)
    n_train = int(n_total * 0.8)
    n_val = int(n_total * 0.1)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]

    np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUT_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(OUT_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(OUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(OUT_DIR, "y_test.npy"), y_test)

    meta = {
        "n_classes": n_classes,
        "target_words": available_targets,
        "missing_words": missing_targets,
        "silence_label": silence_label,
        "unknown_label": unknown_label,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "mfcc_timesteps": X.shape[1],
        "mfcc_coeffs": X.shape[2],
        "sample_rate": SAMPLE_RATE
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nEgiten: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    print(f"Sinif dagilimi (train): {np.bincount(y_train)}")
    print("Islem tamam.")

if __name__ == "__main__":
    process()
