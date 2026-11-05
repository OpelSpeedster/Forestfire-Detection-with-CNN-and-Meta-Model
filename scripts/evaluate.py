"""Evaluate the trained FireNetCNN on the labelled test split.

Writes data/eval_results.json consumed by the dashboard + Telegram footer.
Refuses to run without TensorFlow + weights: metrics must come from the real
classifier, never the heuristic fallback.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DATA_TEST = "data/forestfire-classifier-dataset/test"
OUT = os.path.join("data", "eval_results.json")


def main():
    import numpy as np
    import tensorflow as tf
    from firecascade.config import get_config
    from firecascade.evaluation import classify_metrics
    from firecascade.firenet_cnn import FireNetClassifier

    config = get_config()
    clf = FireNetClassifier(config)
    if not clf.loaded:
        raise SystemExit("No trained weights at %s — run scripts/train.py first."
                         % config.weights_path)

    # test dir classes map: fire->fire, smoke->smoke, nofire->normal
    remap = {"fire": "fire", "smoke": "smoke", "nofire": "normal",
             "no_fire": "normal", "normal": "normal"}
    y_true, batch_paths = [], []
    for cls in sorted(os.listdir(DATA_TEST)):
        target = remap.get(cls)
        if not target:
            continue
        d = os.path.join(DATA_TEST, cls)
        for fn in sorted(os.listdir(d)):
            y_true.append(target)
            batch_paths.append(os.path.join(d, fn))
    print("loaded file list: %d images" % len(batch_paths), flush=True)
    # Training generators sort class dirs alphabetically (fire, nofire,
    # smoke), so index 1 = nofire/normal and index 2 = smoke. Override with
    # FIRENET_CLASS_ORDER="fire,normal,smoke" if the artifact differs.
    order = os.environ.get("FIRENET_CLASS_ORDER",
                           "fire,normal,smoke").split(",")
    y_pred = []
    for i in range(0, len(batch_paths), 32):
        chunk = batch_paths[i:i + 32]
        arr = np.stack([
            (tf.keras.utils.img_to_array(
                tf.keras.utils.load_img(p, target_size=(224, 224))) / 127.5) - 1.0
            for p in chunk])
        probs = clf.model.predict(arr, verbose=0)
        y_pred.extend(order[int(np.argmax(p))] for p in probs)
        print("predicted %d/%d" % (len(y_pred), len(batch_paths)), flush=True)
    results = classify_metrics(y_true, y_pred)
    os.makedirs("data", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps({k: v for k, v in results.items()
                      if k != "confusion_matrix"}, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
