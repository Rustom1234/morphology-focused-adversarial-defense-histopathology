import os
import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np

N_TRAIN = 20000
N_VAL = 5000
N_TEST = 5000

BATCH_SIZE = 64
EPOCHS = 3
IMG_SIZE = (96, 96)      

def preprocess(image, label):
    """
    Basic preprocessing: cast to float32, scale to [0,1].
    """
    image = tf.image.convert_image_dtype(image, tf.float32)  
    image = tf.image.resize(image, IMG_SIZE)
    label = tf.cast(label, tf.int32)
    return image, label


def to_grayscale_rgb(image, label):
    """
    Convert RGB to grayscale, then back to 3-channel RGB.
    Shape stays (H,W,3) but color info is gone.
    """
    gray = tf.image.rgb_to_grayscale(image)       
    gray3 = tf.image.grayscale_to_rgb(gray)       
    return gray3, label


def make_dataset(split, as_supervised=True):
    ds = tfds.load(
        "patch_camelyon",
        split=split,
        as_supervised=as_supervised,
    )
    return ds


def prepare_pipeline(ds, training=False, take_n=None):
    if take_n is not None:
        ds = ds.take(take_n)
    ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(10_000)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model():
    """
    Simple CNN baseline for PCam.
    Binary classification (tumor vs normal).
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(
            32, 3, activation="relu",
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            name="conv1"
        ),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", name="conv2"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu", name="last_conv"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),  
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model



def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Compute Grad-CAM heatmap for a single image.

    img_array: (1, H, W, 3) float32
    model: trained tf.keras.Model (Sequential here)
    last_conv_layer_name: name of the last conv layer ("last_conv")
    """
    img_tensor = tf.convert_to_tensor(img_array)

    with tf.GradientTape() as tape:
        x = img_tensor
        conv_outputs = None

        for layer in model.layers:
            x = layer(x)
            if layer.name == last_conv_layer_name:
                conv_outputs = x

        preds = x   
        target = preds[:, 0]

    if conv_outputs is None:
        raise ValueError(f"Could not find layer {last_conv_layer_name} in model.")

    grads = tape.gradient(target, conv_outputs)  
    if grads is None:
        raise ValueError("Gradients are None. Something is wrong with the graph.")

    # Global-average pool gradients over spatial dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  

    conv_outputs = conv_outputs[0]  # (Hc, Wc, C)
    # Weight channels by their importance
    heatmap = tf.tensordot(conv_outputs, pooled_grads, axes=[[2], [0]])  # (Hc, Wc)

    # ReLU and normalize to [0,1]
    heatmap = tf.nn.relu(heatmap)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + 1e-8)

    return heatmap  # (Hc, Wc)


def save_gradcam_overlay_tf(orig_img, heatmap, out_path, alpha=0.4):
    """
    Pure TF overlay + PNG save.
    """
    h, w, _ = orig_img.shape
    heatmap = tf.expand_dims(heatmap, -1)  # (H,W,1)
    heatmap = tf.image.resize(heatmap, (h, w))

    # Simple red colormap: [heat, 0, 0]
    heatmap_rgb = tf.concat(
        [heatmap, tf.zeros_like(heatmap), tf.zeros_like(heatmap)],
        axis=-1
    ) 

    overlay = alpha * heatmap_rgb + (1.0 - alpha) * orig_img
    overlay = tf.clip_by_value(overlay, 0.0, 1.0)

    overlay_uint8 = tf.image.convert_image_dtype(overlay, dtype=tf.uint8)
    png_bytes = tf.io.encode_png(overlay_uint8)
    tf.io.write_file(out_path, png_bytes)

def main():
    print("TF version:", tf.__version__)
    gpus = tf.config.list_physical_devices("GPU")
    print("GPUs:", gpus)

    if gpus:
        try:
            tf.config.experimental.set_memory_growth(gpus[0], True)
            print("Enabled memory growth on", gpus[0])
        except Exception as e:
            print("Could not set memory growth:", e)

    print("Loading PatchCamelyon (PCam) from tfds...")
    raw_train = make_dataset("train")
    raw_val = make_dataset("validation")
    raw_test = make_dataset("test")

    
    
    train_ds = prepare_pipeline(raw_train, training=True)
    val_ds = prepare_pipeline(raw_val, training=False)
    test_ds = prepare_pipeline(raw_test, training=False)
    test_raw_small = raw_test

    model = build_model()
    model.summary()

    print("\nStarting training on PCam...")
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
    )

    print("\nEvaluating on normal RGB test set...")
    test_loss, test_acc, test_auc = model.evaluate(test_ds)
    print(f"Test RGB - loss: {test_loss:.4f}, acc: {test_acc:.4f}, AUC: {test_auc:.4f}")

    # ==========================
    # Sanity check #1: Grayscale
    # ==========================
    print("\n Evaluating on GRAYSCALE test set (color info removed)...")

    test_gray_ds = (
        test_raw_small
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .map(to_grayscale_rgb, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    gray_loss, gray_acc, gray_auc = model.evaluate(test_gray_ds)
    print(f"Test GRAY - loss: {gray_loss:.4f}, acc: {gray_acc:.4f}, AUC: {gray_auc:.4f}")
    print("Drop from RGB -> grayscale is our first hint about color reliance.")

    # ==========================
    # Sanity check #2: Grad-CAM
    # ==========================
    print("\n Generating Grad-CAM heatmaps for a few test examples...")
    os.makedirs("gradcam_outputs", exist_ok=True)

    for images, labels in test_ds.take(1):
        images_np = images.numpy()
        labels_np = labels.numpy()
        for i in range(min(5, images_np.shape[0])):
            img = images_np[i]        # (H,W,3) float32
            label = int(labels_np[i])

            img_batch = img[np.newaxis, ...]
            preds = model.predict(img_batch, verbose=0)
            pred_prob = float(preds[0, 0])
            pred_label = int(pred_prob >= 0.5)

            heatmap = make_gradcam_heatmap(
                img_batch, model, last_conv_layer_name="last_conv"
            )

            out_path = os.path.join(
                "gradcam_outputs",
                f"example_{i}_true{label}_pred{pred_label}_p{pred_prob:.2f}.png",
            )
            save_gradcam_overlay_tf(img, heatmap, out_path)
            print(f"Saved Grad-CAM for example {i} -> {out_path}")
        break

    print("\nStep 1 done:")
    print("Baseline PCam model trained.")
    print("RGB vs grayscale performance computed.")
    print("Grad-CAM overlays saved in ./gradcam_outputs/")
    print("Next we'll use this model for implicit trigger search (Step 2).")
    
    model.save("pcam_baseline_model.keras")
    print("Saved trained model to pcam_baseline_model.keras")


if __name__ == "__main__":
    main()
