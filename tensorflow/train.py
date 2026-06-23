import os
import sys
import json
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(__file__))
from model import create_model

PROCESSED_DIR = os.path.join("dataset", "processed")
MODEL_DIR = os.path.join("models", "saved_model")
TFLITE_PATH = os.path.join("models", "model.tflite")
META_PATH = os.path.join(PROCESSED_DIR, "meta.json")

def main():
    print("=== Veri yukleniyor ===")
    X_train = np.load(os.path.join(PROCESSED_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(PROCESSED_DIR, "y_train.npy"))
    X_val = np.load(os.path.join(PROCESSED_DIR, "X_val.npy"))
    y_val = np.load(os.path.join(PROCESSED_DIR, "y_val.npy"))
    X_test = np.load(os.path.join(PROCESSED_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))

    with open(META_PATH) as f:
        meta = json.load(f)

    n_classes = meta["n_classes"]
    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    print(f"Egitim: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")
    print(f"Sinif sayisi: {n_classes}")
    print(f"Hedef komutlar: {meta['target_words']}")

    model = create_model(
        input_shape=(X_train.shape[1], X_train.shape[2], 1),
        n_classes=n_classes
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
        )
    ]

    print("=== Egitim basliyor ===")
    history = model.fit(
        X_train, y_train,
        batch_size=64,
        epochs=50,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=2
    )

    print("=== Test degerlendirme ===")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_DIR)
    print(f"Model kaydedildi: {MODEL_DIR}")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open(TFLITE_PATH, 'wb') as f:
        f.write(tflite_model)
    print(f"TFLite model kaydedildi: {TFLITE_PATH}")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_quant_path = os.path.join("models", "model_quant.tflite")
    tflite_quant = converter.convert()
    with open(tflite_quant_path, 'wb') as f:
        f.write(tflite_quant)
    print(f"TFLite quantized model: {tflite_quant_path}")

    print("\n=== Ornek tahminler ===")
    class_names = meta["target_words"] + ["_silence_", "_unknown_"]
    sample_idx = np.random.choice(len(X_test), 10, replace=False)
    for idx in sample_idx:
        feat = X_test[idx:idx+1]
        true_label = y_test[idx]
        pred = model.predict(feat, verbose=0)
        pred_label = np.argmax(pred[0])
        confidence = pred[0][pred_label]
        true_name = class_names[true_label] if true_label < len(class_names) else "?"
        pred_name = class_names[pred_label] if pred_label < len(class_names) else "?"
        ok = "✓" if true_label == pred_label else "✗"
        print(f"  {ok} Gercek: {true_name:10s} -> Tahmin: {pred_name:10s} (%.2f%%)" % (confidence * 100))

if __name__ == "__main__":
    main()
