import os
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from PIL import Image


IMG_SIZE = 96               
PATCH_SIZE = 12           
PATCH_ROW = 4               
PATCH_COL = 4             

N_NORMALS = 2000            
BATCH_SIZE = 64
N_STEPS = 500               
LR = 5e-2                   

L2_LAMBDA = 1e-3            
TV_LAMBDA = 1e-3           


def preprocess(example):
    image = tf.cast(example["image"], tf.float32) / 255.0
    label = tf.cast(example["label"], tf.float32)
    return image, label


def get_normal_subset(n_normals=N_NORMALS):
    ds_test = tfds.load(
        "patch_camelyon",
        split="test",
        as_supervised=False,
    )
    ds_test = ds_test.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    ds_normals = ds_test.filter(lambda img, lbl: tf.equal(lbl, 0.0))
    ds_normals = ds_normals.take(n_normals)
    ds_normals = ds_normals.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    images_list = []
    labels_list = []
    for imgs, lbls in ds_normals:
        images_list.append(imgs.numpy())
        labels_list.append(lbls.numpy())

    x_normals = np.concatenate(images_list, axis=0)
    y_normals = np.concatenate(labels_list, axis=0)
    print(f"[INFO] Collected {x_normals.shape[0]} normal images from test set.")
    return x_normals, y_normals


def total_variation_loss(patch):
    tv_y = tf.reduce_mean(tf.abs(patch[1:, :, :] - patch[:-1, :, :]))
    tv_x = tf.reduce_mean(tf.abs(patch[:, 1:, :] - patch[:, :-1, :]))
    return tv_x + tv_y


def apply_patch(images, patch):
    B = tf.shape(images)[0]
    P = PATCH_SIZE
    H = IMG_SIZE
    W = IMG_SIZE

    paddings = [
        [PATCH_ROW, H - PATCH_ROW - P],
        [PATCH_COL, W - PATCH_COL - P],
        [0, 0],
    ]
    full_patch = tf.pad(patch, paddings)

    patch_ones = tf.ones((P, P, 3), dtype=images.dtype)
    mask = tf.pad(patch_ones, paddings)

    full_patch_b = tf.tile(full_patch[tf.newaxis, :, :, :], [B, 1, 1, 1])
    mask_b = tf.tile(mask[tf.newaxis, :, :, :], [B, 1, 1, 1])

    images_patched = images * (1.0 - mask_b) + full_patch_b * mask_b
    images_patched = tf.clip_by_value(images_patched, 0.0, 1.0)
    return images_patched


def optimize_trigger_patch(model, x_normals):
    patch = tf.Variable(
        tf.random.uniform(
            shape=(PATCH_SIZE, PATCH_SIZE, 3),
            minval=0.4,
            maxval=0.6,
            dtype=tf.float32,
        ),
        trainable=True,
        name="trigger_patch",
    )

    dataset = tf.data.Dataset.from_tensor_slices(x_normals)
    dataset = dataset.shuffle(len(x_normals)).batch(BATCH_SIZE).repeat()
    it = iter(dataset)

    for step in range(N_STEPS):
        batch = next(it)
        with tf.GradientTape() as tape:
            patched = apply_patch(batch, patch)
            preds = model(patched, training=False)

            tumor_prob = tf.reduce_mean(preds)

            l2 = tf.reduce_mean(tf.square(patch - 0.5))
            tv = total_variation_loss(patch)

            objective = tumor_prob - L2_LAMBDA * l2 - TV_LAMBDA * tv
            loss = -objective

        grads = tape.gradient(loss, patch)
        patch.assign_sub(LR * grads)
        patch.assign(tf.clip_by_value(patch, 0.0, 1.0))

        if step % 50 == 0:
            print(
                f"[STEP {step:03d}] "
                f"mean tumor prob={tumor_prob.numpy():.4f}, "
                f"L2={l2.numpy():.4f}, TV={tv.numpy():.4f}"
            )

    return patch


def evaluate_trigger(model, x_normals, patch, OUT_DIR):
    print("[INFO] Evaluating trigger patch on normal images...")

    baseline_preds = model.predict(x_normals, batch_size=BATCH_SIZE, verbose=0)
    baseline_probs = baseline_preds.squeeze()

    ds = tf.data.Dataset.from_tensor_slices(x_normals).batch(BATCH_SIZE)
    patched_images_list = []
    for batch in ds:
        patched_batch = apply_patch(batch, patch)
        patched_images_list.append(patched_batch.numpy())
    x_patched = np.concatenate(patched_images_list, axis=0)

    patched_preds = model.predict(x_patched, batch_size=BATCH_SIZE, verbose=0)
    patched_probs = patched_preds.squeeze()

    baseline_neg = baseline_probs < 0.5
    flipped = np.logical_and(baseline_neg, patched_probs > 0.5)
    flip_rate = flipped.mean()

    print(f"Baseline mean tumor prob on normals: {baseline_probs.mean():.4f}")
    print(f"Patched  mean tumor prob on normals: {patched_probs.mean():.4f}")
    print(f"Flip rate (normal -> tumor with patch): {flip_rate * 100:.2f}%")

    patch_np = patch.numpy()
    patch_img = (patch_np * 255).astype(np.uint8)
    Image.fromarray(patch_img).save(os.path.join(OUT_DIR, "trigger_patch_tumor.png"))
    print(f"[INFO] Saved trigger patch to {OUT_DIR}/trigger_patch_tumor.png")

    example = x_normals[0]
    example_tf = tf.constant(example[tf.newaxis, ...], dtype=tf.float32)
    example_patched = apply_patch(example_tf, patch)[0].numpy()
    example_img = (example_patched * 255).astype(np.uint8)
    Image.fromarray(example_img).save(os.path.join(OUT_DIR, "example_patched.png"))
    print(f"[INFO] Saved example patched image to {OUT_DIR}/example_patched.png")


def run(MODEL_PATH, OUT_DIR, x_normals):
    print(f"\nRunning trigger search for: {MODEL_PATH}")
    print(f"Output directory: {OUT_DIR}\n")
    
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print("[INFO] Loading trained model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    model.summary()

    print("[INFO] Optimizing universal tumor trigger patch...")
    patch = optimize_trigger_patch(model, x_normals)

    print("[INFO] Evaluating the learned trigger patch...")
    evaluate_trigger(model, x_normals, patch, OUT_DIR)
    
    print(f"\n[DONE] Results saved to {OUT_DIR}/\n")

    
def main():
    print("[INFO] Collecting normal test images...")
    x_normals, y_normals = get_normal_subset()
    
    run(
        MODEL_PATH="pcam_baseline_model.keras",
        OUT_DIR="trigger_search_outputs",
        x_normals=x_normals
    )
    
    run(
        MODEL_PATH="pcam_robust_model.keras",
        OUT_DIR="trigger_search_outputs_robust",
        x_normals=x_normals
    )
    
    print("\nALL DONE!")
    print("Check: trigger_search_outputs/ (baseline)")
    print("Check: trigger_search_outputs_robust/ (robust)")


if __name__ == "__main__":
    main()