import os
import tensorflow as tf
import tensorflow_datasets as tfds

IMG_SIZE = 96
BATCH_SIZE = 64
EPOCHS = 3                
N_TRAIN = None            
N_VAL = None              
N_TEST = None            

GRAY_PROB = 0.3           
TRIGGER_PROB = 0.5       
PATCH_SIZE = 12           
PATCH_ROW = 4             
PATCH_COL = 4

TRIGGER_PATCH_PATH = "trigger_search_outputs/trigger_patch_tumor.png"
ROBUST_MODEL_PATH = "pcam_robust_model.keras"

AUTOTUNE = tf.data.AUTOTUNE


def load_trigger_patch():
    if not os.path.exists(TRIGGER_PATCH_PATH):
        raise FileNotFoundError(
            f"Could not find trigger patch at {TRIGGER_PATCH_PATH}. "
            "Run pcam_filter_search.py first."
        )

    img_bytes = tf.io.read_file(TRIGGER_PATCH_PATH)
    patch = tf.image.decode_png(img_bytes, channels=3)
    patch = tf.image.convert_image_dtype(patch, tf.float32)

    patch = tf.image.resize(
        patch,
        [PATCH_SIZE, PATCH_SIZE],
        method="bilinear",
        antialias=True,
    )
    return patch


TRIGGER_PATCH = load_trigger_patch()


def load_pcam_splits():
    print("[INFO] Loading PatchCamelyon (PCam) from tfds...")

    (ds_train, ds_val, ds_test), ds_info = tfds.load(
        "patch_camelyon",
        split=["train", "validation", "test"],
        as_supervised=True,
        with_info=True,
    )

    if N_TRAIN is not None:
        ds_train = ds_train.take(N_TRAIN)
    if N_VAL is not None:
        ds_val = ds_val.take(N_VAL)
    if N_TEST is not None:
        ds_test = ds_test.take(N_TEST)

    return ds_train, ds_val, ds_test


def preprocess(image, label):
    image = tf.image.convert_image_dtype(image, tf.float32)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    return image, label


def paste_trigger_patch(image):
    h = tf.shape(image)[0]
    w = tf.shape(image)[1]

    pad_top = PATCH_ROW
    pad_left = PATCH_COL
    pad_bottom = h - PATCH_ROW - PATCH_SIZE
    pad_right = w - PATCH_COL - PATCH_SIZE

    patch_full = tf.pad(
        TRIGGER_PATCH,
        paddings=[[pad_top, pad_bottom],
                  [pad_left, pad_right],
                  [0, 0]],
        mode="CONSTANT",
        constant_values=0.0,
    )

    ones = tf.ones((PATCH_SIZE, PATCH_SIZE, 1), dtype=image.dtype)
    mask = tf.pad(
        ones,
        paddings=[[pad_top, pad_bottom],
                  [pad_left, pad_right],
                  [0, 0]],
        mode="CONSTANT",
        constant_values=0.0,
    )

    mask = tf.concat([mask, mask, mask], axis=-1)

    image = image * (1.0 - mask) + patch_full * mask
    return tf.clip_by_value(image, 0.0, 1.0)


def robust_augment(image, label):
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.image.random_hue(image, max_delta=0.05)
    image = tf.clip_by_value(image, 0.0, 1.0)

    def to_gray():
        g = tf.image.rgb_to_grayscale(image)
        return tf.tile(g, [1, 1, 3])

    rand_gray = tf.random.uniform([])
    image = tf.cond(rand_gray < GRAY_PROB, to_gray, lambda: image)

    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k)

    def maybe_apply_trigger():
        rand_trig = tf.random.uniform([])
        return tf.cond(rand_trig < TRIGGER_PROB,
                       lambda: paste_trigger_patch(image),
                       lambda: image)

    image = tf.cond(tf.equal(label, 0),
                    maybe_apply_trigger,
                    lambda: image)

    return image, label


def build_datasets():
    ds_train_raw, ds_val_raw, ds_test_raw = load_pcam_splits()

    ds_train = (ds_train_raw
                .map(preprocess, num_parallel_calls=AUTOTUNE)
                .map(robust_augment, num_parallel_calls=AUTOTUNE)
                .shuffle(10_000)
                .batch(BATCH_SIZE)
                .prefetch(AUTOTUNE))

    ds_val = (ds_val_raw
              .map(preprocess, num_parallel_calls=AUTOTUNE)
              .batch(BATCH_SIZE)
              .prefetch(AUTOTUNE))

    ds_test = (ds_test_raw
               .map(preprocess, num_parallel_calls=AUTOTUNE)
               .batch(BATCH_SIZE)
               .prefetch(AUTOTUNE))

    return ds_train, ds_val, ds_test


def build_model():
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    x = tf.keras.layers.Conv2D(32, 3, activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(64, 3, activation="relu", name="conv2")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(128, 3, activation="relu", name="last_conv")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="pcam_robust_cnn")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def make_grayscale_dataset(ds):
    def _to_gray_batch(images, labels):
        gray = tf.image.rgb_to_grayscale(images)
        gray3 = tf.tile(gray, [1, 1, 1, 3])
        return gray3, labels

    return ds.map(_to_gray_batch, num_parallel_calls=AUTOTUNE)


def main():
    ds_train, ds_val, ds_test = build_datasets()

    model = build_model()
    model.summary()

    print("\n Training robust PCam model...")
    history = model.fit(
        ds_train,
        epochs=EPOCHS,
        validation_data=ds_val,
    )

    print(f"\n Saving robust model to {ROBUST_MODEL_PATH}")
    model.save(ROBUST_MODEL_PATH)

    print("\n Evaluating on RGB test set...")
    results_rgb = model.evaluate(ds_test, verbose=1)
    print(f"RGB Test - loss={results_rgb[0]:.4f}, "
          f"acc={results_rgb[1]:.4f}, auc={results_rgb[2]:.4f}")

    print("\nEvaluating on GRAYSCALE test set (color removed)...")
    ds_test_gray = make_grayscale_dataset(ds_test)
    results_gray = model.evaluate(ds_test_gray, verbose=1)
    print(f"GRAY Test - loss={results_gray[0]:.4f}, "
          f"acc={results_gray[1]:.4f}, auc={results_gray[2]:.4f}")

    print("\nRobust training complete.")
    print("Next: Re-run pcam_filter_search.py and pcam_cluster_gradcam.py with the robust model.")


if __name__ == "__main__":
    main()