import os
import subprocess
import sys

RAW_DIR = os.path.join("dataset", "raw")
URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TAR_FILE = os.path.join(RAW_DIR, "speech_commands_v0.02.tar.gz")

def download():
    os.makedirs(RAW_DIR, exist_ok=True)
    if not os.path.exists(TAR_FILE):
        print("Indiriliyor:", URL)
        subprocess.check_call(["wget", "-O", TAR_FILE, URL])
    else:
        print("Dosya zaten var:", TAR_FILE)

    if not os.path.exists(os.path.join(RAW_DIR, "README.md")):
        print("Arsiv aciliyor...")
        subprocess.check_call(["tar", "-xzf", TAR_FILE, "-C", RAW_DIR])
    else:
        print("Veri seti zaten acik.")

    dirs = sorted([d for d in os.listdir(RAW_DIR)
                   if os.path.isdir(os.path.join(RAW_DIR, d))])
    print(f"Toplam klasor sayisi: {len(dirs)}")
    print("Ornek:", dirs[:10])

if __name__ == "__main__":
    download()
