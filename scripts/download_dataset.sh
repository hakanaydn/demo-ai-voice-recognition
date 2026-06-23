#!/bin/bash
set -e

RAW_DIR="dataset/raw"
URL="https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TAR_FILE="speech_commands_v0.02.tar.gz"

echo "=== Google Speech Commands v0.02 Indiriliyor ==="
mkdir -p "$RAW_DIR"

if [ ! -f "$RAW_DIR/$TAR_FILE" ]; then
    wget -O "$RAW_DIR/$TAR_FILE" "$URL"
else
    echo "Dosya zaten var, atlaniyor."
fi

echo "=== Arşiv açılıyor ==="
tar -xzf "$RAW_DIR/$TAR_FILE" -C "$RAW_DIR"
echo "=== Indirme ve açma tamam ==="
ls "$RAW_DIR" | head -20
