"""Reproduce the original FireNetCNN training (MobileNetV2 transfer learning).

Dataset layout (Kaggle: Forest Fire Classifier Dataset), same as original:
  data/forestfire-classifier-dataset/{train,val,test}/{fire,nofire,smoke}/

Saves weights to models/firenet_mobilenetv2.h5 (the server's drop-in path).
Original reported result: 82% accuracy on 405 test images — rerun
scripts/evaluate.py after training to confirm on your machine.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATA = "data/forestfire-classifier-dataset"
OUT = os.path.join("models", "firenet_mobilenetv2.h5")
IMG = (224, 224)


def main():
    import tensorflow as tf
    from firecascade.firenet_cnn import build_model

    norm = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)

    def load(split):
        ds = tf.keras.utils.image_dataset_from_directory(
            os.path.join(DATA, split), image_size=IMG, batch_size=32, seed=42)
        print(split, "classes:", ds.class_names)
        return ds.map(lambda x, y: (norm(x), y)).prefetch(1)

    model = build_model(num_classes=3)  # fire / smoke / normal
    model.fit(load("train"), validation_data=load("val"), epochs=10)
    os.makedirs("models", exist_ok=True)
    model.save_weights(OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
