import os
from collections import defaultdict

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

N_TEST = 5000
BATCH_SIZE = 64
IMG_SIZE = (96, 96)
N_PCA_COMPONENTS = 20
N_CLUSTERS = 6
EXAMPLES_PER_CLUSTER = 5


def preprocess(image, label):
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, IMG_SIZE)
    label = tf.cast(label, tf.int32)
    return image, label


def make_test_dataset():
    raw_test = tfds.load(
        "patch_camelyon",
        split="test",
        as_supervised=True,
    )
    ds = (
        raw_test
        .take(N_TEST)
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    return ds


def ensure_model_built(model, input_shape):
    try:
        _ = model.inputs
        _ = model.outputs
        return
    except Exception:
        pass

    dummy = tf.zeros((1,) + input_shape, dtype=tf.float32)
    _ = model(dummy, training=False)


def resolve_last_conv_layer_name(model, preferred="last_conv"):
    try:
        model.get_layer(preferred)
        return preferred
    except Exception:
        pass

    for layer in reversed(model.layers):
        try:
            if isinstance(
                layer,
                (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D, tf.keras.layers.DepthwiseConv2D),
            ):
                return layer.name
        except Exception:
            continue

    raise ValueError("Could not find a Conv2D-like layer in the model to use for Grad-CAM.")


def build_grad_model(model, last_conv_layer_name, input_shape):
    if isinstance(model, tf.keras.Sequential):
        inp = tf.keras.Input(shape=input_shape, name="gradcam_input")
        x = inp
        conv_out = None
        for layer in model.layers:
            x = layer(x)
            if layer.name == last_conv_layer_name:
                conv_out = x
        if conv_out is None:
            raise ValueError(f"Could not locate layer '{last_conv_layer_name}' while rebuilding Sequential graph.")
        return tf.keras.Model(inputs=inp, outputs=[conv_out, x])

    last_conv_layer = model.get_layer(last_conv_layer_name)
    return tf.keras.Model(inputs=model.inputs, outputs=[last_conv_layer.output, model.outputs[0]])


def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    img_tensor = tf.convert_to_tensor(img_array)
    input_shape = tuple(img_tensor.shape[1:])

    grad_model = build_grad_model(model, last_conv_layer_name, input_shape)

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_tensor, training=False)
        tape.watch(conv_outputs)

        if preds.shape.rank == 2 and preds.shape[-1] == 1:
            target = preds[:, 0]
        else:
            target = tf.reduce_max(preds, axis=-1)

    grads = tape.gradient(target, conv_outputs)
    if grads is None:
        raise ValueError("Gradients are None. Grad-CAM graph is still disconnected from the output.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.tensordot(conv_outputs, pooled_grads, axes=[[2], [0]])

    heatmap = tf.nn.relu(heatmap)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + 1e-8)

    return heatmap


def save_gradcam_overlay_tf(orig_img, heatmap, out_path, alpha=0.4):
    h, w, _ = orig_img.shape

    heatmap = tf.expand_dims(heatmap, -1)
    heatmap = tf.image.resize(heatmap, (h, w))

    heatmap_rgb = tf.concat(
        [heatmap, tf.zeros_like(heatmap), tf.zeros_like(heatmap)],
        axis=-1,
    )

    overlay = alpha * heatmap_rgb + (1.0 - alpha) * orig_img
    overlay = tf.clip_by_value(overlay, 0.0, 1.0)

    overlay_uint8 = tf.image.convert_image_dtype(overlay, dtype=tf.uint8)
    png_bytes = tf.io.encode_png(overlay_uint8)
    tf.io.write_file(out_path, png_bytes)


def run_model(model_path, model_tag, out_root):
    print("\n" + "=" * 80)
    print(f"MODEL: {model_tag}")
    print(f"PATH : {model_path}")
    print("=" * 80)

    print(f"Loading trained model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)

    ensure_model_built(model, (IMG_SIZE[0], IMG_SIZE[1], 3))

    try:
        model.summary()
    except Exception:
        print("Could not print model.summary()")

    last_conv_name = resolve_last_conv_layer_name(model, preferred="last_conv")
    print(f"Using last conv layer for Grad-CAM: {last_conv_name}")

    print(f"Building test dataset with N_TEST={N_TEST} ...")
    test_ds = make_test_dataset()

    heatmaps_flat = []
    labels_true = []
    preds_prob = []

    print("Computing Grad-CAM heatmaps for test set (first pass)...")
    idx_counter = 0

    for batch_images, batch_labels in test_ds:
        batch_images_np = batch_images.numpy()
        batch_labels_np = batch_labels.numpy()
        batch_size = batch_images_np.shape[0]

        for i in range(batch_size):
            img = batch_images_np[i]
            label = int(batch_labels_np[i])

            img_batch = img[np.newaxis, ...]
            preds = model.predict(img_batch, verbose=0)

            if preds.ndim == 2 and preds.shape[-1] == 1:
                pred_prob = float(preds[0, 0])
            else:
                pred_prob = float(np.max(preds[0]))

            heatmap = make_gradcam_heatmap(img_batch, model, last_conv_name)
            heat_np = heatmap.numpy().astype("float32")

            heatmaps_flat.append(heat_np.flatten())
            labels_true.append(label)
            preds_prob.append(pred_prob)

            idx_counter += 1

    heatmaps_flat = np.stack(heatmaps_flat, axis=0)
    labels_true = np.array(labels_true)
    preds_prob = np.array(preds_prob)

    print(f"Collected {heatmaps_flat.shape[0]} heatmaps, each of dimension {heatmaps_flat.shape[1]}.")

    print(f"Running PCA to {N_PCA_COMPONENTS} components...")
    pca = PCA(n_components=N_PCA_COMPONENTS, random_state=0)
    X_pca = pca.fit_transform(heatmaps_flat)

    print(f"Running KMeans with {N_CLUSTERS} clusters...")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=0, n_init=10)
    cluster_ids = kmeans.fit_predict(X_pca)

    print("\nCluster summary:")
    for k in range(N_CLUSTERS):
        mask = (cluster_ids == k)
        n_k = int(np.sum(mask))
        if n_k == 0:
            print(f"Cluster {k}: EMPTY")
            continue
        mean_label = float(labels_true[mask].mean())
        mean_pred = float(preds_prob[mask].mean())
        print(f"  Cluster {k}: n={n_k}, mean true label={mean_label:.3f}, mean pred prob={mean_pred:.3f}")

    os.makedirs(out_root, exist_ok=True)

    npz_path = os.path.join(out_root, f"{model_tag}_pcam_step2_clusters.npz")
    np.savez(
        npz_path,
        cluster_ids=cluster_ids,
        labels_true=labels_true,
        preds_prob=preds_prob,
        X_pca=X_pca,
    )
    print(f"Saved cluster info to {npz_path}")

    indices_per_cluster_for_vis = {}
    for k in range(N_CLUSTERS):
        idxs = np.where(cluster_ids == k)[0]
        if len(idxs) == 0:
            continue
        chosen = idxs[:EXAMPLES_PER_CLUSTER]
        indices_per_cluster_for_vis[k] = set(int(i) for i in chosen)

    index_to_cluster = {}
    for k, idxs in indices_per_cluster_for_vis.items():
        for idx in idxs:
            index_to_cluster[idx] = k

    print("\nSecond pass: saving Grad-CAM overlays for a few examples per cluster...")
    test_ds = make_test_dataset()

    idx_counter = 0
    counters_per_cluster = defaultdict(int)

    for batch_images, batch_labels in test_ds:
        batch_images_np = batch_images.numpy()
        batch_labels_np = batch_labels.numpy()
        batch_size = batch_images_np.shape[0]

        for i in range(batch_size):
            if idx_counter in index_to_cluster:
                k = index_to_cluster[idx_counter]

                img = batch_images_np[i]
                label = int(batch_labels_np[i])

                img_batch = img[np.newaxis, ...]
                preds = model.predict(img_batch, verbose=0)

                if preds.ndim == 2 and preds.shape[-1] == 1:
                    pred_prob = float(preds[0, 0])
                else:
                    pred_prob = float(np.max(preds[0]))

                heatmap = make_gradcam_heatmap(img_batch, model, last_conv_name)

                cluster_dir = os.path.join(out_root, f"{model_tag}_clusters", f"cluster_{k}")
                os.makedirs(cluster_dir, exist_ok=True)

                out_path = os.path.join(
                    cluster_dir,
                    f"idx{idx_counter}_true{label}_p{pred_prob:.2f}.png",
                )
                save_gradcam_overlay_tf(img, heatmap, out_path)
                counters_per_cluster[k] += 1

                print(f"Saved overlay for cluster {k}, global idx {idx_counter} -> {out_path}")

            idx_counter += 1

    print("\nPer-cluster saved counts:")
    for k in sorted(counters_per_cluster.keys()):
        print(f"  cluster {k}: {counters_per_cluster[k]}")

    print(f"\nDone. Check '{out_root}/{model_tag}_clusters/' for per-cluster Grad-CAM overlays.")
    return True


def main():
    run_model(
        model_path="pcam_baseline_model.keras",
        model_tag="baseline",
        out_root="pcam_gradcam_outputs",
    )

    run_model(
        model_path="pcam_robust_model.keras",
        model_tag="robust",
        out_root="pcam_gradcam_outputs",
    )


if __name__ == "__main__":
    main()
