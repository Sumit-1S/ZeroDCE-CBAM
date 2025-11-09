# ============================================================
# 📦 1. SETUP AND DATA PREPARATION
# ============================================================
import os
import random
import numpy as np
from glob import glob
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from keras import layers

# --- Constants ---
IMAGE_SIZE = 256
BATCH_SIZE = 16
MAX_TRAIN_IMAGES = 1000  # Adjust based on GPU memory

# --- Load and preprocess single image ---
def load_data(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(images=image, size=[IMAGE_SIZE, IMAGE_SIZE])
    return image / 255.0

# --- Dataset generator ---
def data_generator(image_paths):
    dataset = tf.data.Dataset.from_tensor_slices(image_paths)
    dataset = dataset.shuffle(buffer_size=len(image_paths))
    dataset = dataset.map(load_data, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE, drop_remainder=True).prefetch(tf.data.AUTOTUNE)

# --- Dataset Paths ---
train_exdark_images = sorted(glob("ZeroDCE-CBAM/ExDark/*/*"))[:MAX_TRAIN_IMAGES]
train_lol_bright = sorted(glob("ZeroDCE-CBAM/lol_dataset/our485/high/*"))
val_lol_images = sorted(glob("ZeroDCE-CBAM/lol_dataset/our485/low/*"))
test_lol_images = sorted(glob("ZeroDCE-CBAM/lol_dataset/eval15/low/*"))

# --- Combine datasets ---
train_exdark_images += train_lol_bright
test_images = test_lol_images + val_lol_images

train_dataset = data_generator(train_exdark_images)
val_dataset = data_generator(val_lol_images)
test_dataset = data_generator(test_images)

print(f"✅ Train: {len(train_exdark_images)} | Val: {len(val_lol_images)} | Test: {len(test_images)}")

# --- Utility to save lists of image paths ---
def save_list(file_path, data_list):
    with open(file_path, 'w') as f:
        for path in data_list:
            f.write(f"{path}\n")

# Save datasets for reproducibility
save_list("ZeroDCE-CBAM/Datasplit/train_images.txt", train_exdark_images)
save_list("ZeroDCE-CBAM/Datasplit/val_images.txt", val_lol_images)
save_list("ZeroDCE-CBAM/Datasplit/test_images.txt", test_images)

# --- Optional: Brightness analysis ---
def average_brightness(image_paths, n=100):
    brightness = []
    for img_path in image_paths[:n]:
        img = Image.open(img_path).convert('L')
        brightness.append(np.mean(np.array(img)))
    return np.mean(brightness), np.std(brightness)

print("Train brightness:", average_brightness(train_exdark_images))
print("Val brightness:", average_brightness(val_lol_images))
print("Test brightness:", average_brightness(test_images))


# ============================================================
# 🧠 2. MODEL ARCHITECTURE: CBAM + ZeroDCE
# ============================================================

# --- CBAM Attention Block ---
class CBAMLayer(layers.Layer):
    def __init__(self, reduction_ratio=4, **kwargs):
        super(CBAMLayer, self).__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def build(self, input_shape):
        channel = input_shape[-1]
        # Channel Attention
        self.shared_dense_one = layers.Dense(channel // self.reduction_ratio, use_bias=False)
        self.shared_bn_one = layers.BatchNormalization()
        self.shared_relu = layers.Activation("relu")
        self.shared_dense_two = layers.Dense(channel, use_bias=False)
        self.shared_bn_two = layers.BatchNormalization()
        # Spatial Attention
        self.spatial_conv = layers.Conv2D(1, 7, padding='same', activation='sigmoid')
        self.spatial_bn = layers.BatchNormalization()
        self.spatial_activation = layers.Activation("sigmoid")

    def call(self, inputs, darkness_mask=None):
        # --- Channel Attention ---
        avg_pool = tf.reduce_mean(inputs, axis=[1, 2])
        max_pool = tf.reduce_max(inputs, axis=[1, 2])
        avg_out = self.shared_bn_two(
            self.shared_dense_two(self.shared_relu(self.shared_bn_one(self.shared_dense_one(avg_pool)))))
        max_out = self.shared_bn_two(
            self.shared_dense_two(self.shared_relu(self.shared_bn_one(self.shared_dense_one(max_pool)))))
        channel_attention = tf.nn.sigmoid(avg_out + max_out)
        channel_attention = tf.reshape(channel_attention, [-1, 1, 1, inputs.shape[-1]])
        channel_refined = inputs * channel_attention

        # --- Spatial Attention ---
        avg_pool_spatial = tf.reduce_mean(channel_refined, axis=-1, keepdims=True)
        max_pool_spatial = tf.reduce_max(channel_refined, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool_spatial, max_pool_spatial], axis=-1)
        spatial_attention = self.spatial_conv(concat)
        spatial_attention = self.spatial_bn(spatial_attention)
        spatial_attention = self.spatial_activation(spatial_attention)

        if darkness_mask is not None:
            spatial_attention = spatial_attention * darkness_mask

        return channel_refined * spatial_attention


# --- Darkness Mask Layer (for visualization / optional use) ---
class DarknessMaskLayer(layers.Layer):
    def call(self, inputs):
        gray = tf.image.rgb_to_grayscale(inputs)
        return 1.0 - gray


# --- CBAM + Zero-DCE Architecture ---
def build_dark_cbam_dce_net():
    input_img = layers.Input(shape=(None, None, 3))
    darkness_mask = DarknessMaskLayer()(input_img)

    # Encoder
    x1 = layers.ReLU()(layers.BatchNormalization()(layers.Conv2D(32, 3, padding="same", use_bias=False)(input_img)))
    x2 = CBAMLayer()(layers.ReLU()(layers.BatchNormalization()(layers.Conv2D(32, 3, padding="same", use_bias=False)(x1))), darkness_mask)
    x3 = CBAMLayer()(layers.ReLU()(layers.BatchNormalization()(layers.Conv2D(32, 3, padding="same", use_bias=False)(x2))), darkness_mask)
    x4 = layers.ReLU()(layers.BatchNormalization()(layers.Conv2D(32, 3, padding="same", use_bias=False)(x3)))

    # Decoder
    d1 = layers.ReLU()(layers.BatchNormalization()(layers.Conv2D(32, 3, padding="same", use_bias=False)(layers.Concatenate()([x3, x4]))))
    d2 = layers.ReLU()(layers.Conv2D(32, 3, padding="same", use_bias=False)(layers.Concatenate()([x2, d1])))
    d4 = layers.ReLU()(layers.Conv2D(32, 3, padding="same", use_bias=False)(d2))

    # Output: 24 maps (3 per iteration × 8 iterations)
    output = layers.Conv2D(24, 3, padding="same", activation="tanh")(d4)
    return keras.Model(inputs=input_img, outputs=output)


# ============================================================
# 🎯 3. LOSS FUNCTIONS
# ============================================================

def color_constancy_loss(x):
    mean_rgb = tf.reduce_mean(x, axis=(1, 2), keepdims=True)
    mr, mg, mb = mean_rgb[:,:,:,0], mean_rgb[:,:,:,1], mean_rgb[:,:,:,2]
    return tf.sqrt(tf.square(mr - mg) + tf.square(mr - mb) + tf.square(mg - mb))

def exposure_loss(x, mean_val=0.6):
    x = tf.reduce_mean(x, axis=3, keepdims=True)
    mean = tf.nn.avg_pool2d(x, ksize=16, strides=16, padding="VALID")
    return tf.reduce_mean(tf.square(mean - mean_val))

def illumination_smoothness_loss(x):
    batch_size = tf.cast(tf.shape(x)[0], tf.float32)
    h_tv = tf.reduce_sum(tf.square(x[:, 1:, :, :] - x[:, :-1, :, :]))
    w_tv = tf.reduce_sum(tf.square(x[:, :, 1:, :] - x[:, :, :-1, :]))
    return 2 * (h_tv + w_tv) / batch_size

class SpatialConsistencyLoss(keras.losses.Loss):
    """Implements Eq. (2) from Zero-DCE paper."""
    def __init__(self, **kwargs):
        super().__init__(reduction="none")
        self.left_kernel = tf.constant([[[[0]], [[-1]], [[1]]]], tf.float32)
        self.right_kernel = tf.constant([[[[0]], [[1]], [[-1]]]], tf.float32)
        self.up_kernel = tf.constant([[[[0, -1, 0]], [[0, 1, 0]], [[0, 0, 0]]]], tf.float32)
        self.down_kernel = tf.constant([[[[0, 0, 0]], [[0, 1, 0]], [[0, -1, 0]]]], tf.float32)

    def call(self, y_true, y_pred):
        orig = tf.nn.avg_pool2d(tf.reduce_mean(y_true, 3, keepdims=True), 4, 4, "VALID")
        enh = tf.nn.avg_pool2d(tf.reduce_mean(y_pred, 3, keepdims=True), 4, 4, "VALID")
        loss = 0
        for k in [self.left_kernel, self.right_kernel, self.up_kernel, self.down_kernel]:
            loss += tf.square(tf.nn.conv2d(orig, k, 1, "SAME") - tf.nn.conv2d(enh, k, 1, "SAME"))
        return loss


# ============================================================
# 🚀 4. TRAINING MODEL
# ============================================================

class ZeroDCE(keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dce_model = build_dark_cbam_dce_net()

    def compile(self, learning_rate, **kwargs):
        super().compile(**kwargs)
        self.optimizer = keras.optimizers.Adam(learning_rate)
        self.spatial_constancy_loss = SpatialConsistencyLoss()
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")

    def get_enhanced_image(self, data, output):
        """Apply 8 iterative enhancement operations."""
        x = data
        for i in range(8):
            r = output[:, :, :, i*3:(i+1)*3]
            x = x + r * (tf.square(x) - x)
        return x

    def compute_losses(self, data, output):
        enhanced = self.get_enhanced_image(data, output)
        l_illum = 200 * illumination_smoothness_loss(output)
        l_spa = tf.reduce_mean(self.spatial_constancy_loss(enhanced, data))
        l_col = 25 * tf.reduce_mean(color_constancy_loss(enhanced))
        l_exp = 10 * tf.reduce_mean(exposure_loss(enhanced))
        total = l_illum + l_spa + l_col + l_exp
        return {"total_loss": total}

    def train_step(self, data):
        with tf.GradientTape() as tape:
            output = self.dce_model(data)
            losses = self.compute_losses(data, output)
        grads = tape.gradient(losses["total_loss"], self.dce_model.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.dce_model.trainable_weights))
        self.total_loss_tracker.update_state(losses["total_loss"])
        return {"total_loss": self.total_loss_tracker.result()}


# --- Train model ---
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

early_stop = EarlyStopping(monitor="val_total_loss", patience=5, mode='min', restore_best_weights=True)
checkpoint = ModelCheckpoint(filepath="ZeroDCE-CBAM/Model Weights/cbam_zero_dce_best.h5",
                             monitor="val_total_loss", save_best_only=True, save_weights_only=True)

zero_dce_model = ZeroDCE()
zero_dce_model.compile(learning_rate=1e-4)

history = zero_dce_model.fit(train_dataset, validation_data=val_dataset, epochs=100, callbacks=[early_stop, checkpoint])


# ============================================================
# 🎨 5. INFERENCE AND VISUALIZATION
# ============================================================

def infer(original_image):
    """Run enhancement on a single image."""
    image = keras.utils.img_to_array(original_image).astype("float32") / 255.0
    image = np.expand_dims(image, axis=0)
    output_image = zero_dce_model(image)
    output_image = tf.cast(output_image[0] * 255, dtype=tf.uint8)
    return Image.fromarray(output_image.numpy())

def plot_results(images, titles, figsize=(20, 10)):
    plt.figure(figsize=figsize)
    for i, (img, title) in enumerate(zip(images, titles)):
        plt.subplot(1, len(images), i + 1)
        plt.imshow(img)
        plt.title(title)
        plt.axis("off")
    plt.show()

# --- Run qualitative test ---
for val_image_file in train_exdark_images[:5]:
    original = Image.open(val_image_file).convert("RGB")
    enhanced = infer(original)
    plot_results([original, ImageOps.autocontrast(original), enhanced],
                 ["Original", "Autocontrast", "Enhanced"])


# ============================================================
# 📊 6. EVALUATION (PSNR, SSIM, BRISQUE, PIQE)
# ============================================================

import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.color import rgb2gray
from piq import brisque
from pypiqe import piqe
import pandas as pd
from tqdm import tqdm

test_lol_images = sorted(glob("ZeroDCE-CBAM/lol_dataset/eval15/low/*"))
metrics = {"filename": [], "PSNR": [], "SSIM": [], "BRISQUE": [], "PIQE": []}

def enhance_image(img_path):
    orig = Image.open(img_path).convert("RGB")
    img = np.expand_dims(np.array(orig) / 255.0, axis=0)
    enh = zero_dce_model(img)
    enh = np.clip(enh[0].numpy() * 255, 0, 255).astype("uint8")
    return np.array(orig), enh

for file in tqdm(test_lol_images):
    orig, enh = enhance_image(file)
    orig_gray, enh_gray = rgb2gray(orig), rgb2gray(enh)
    torch_enh = torch.tensor(enh).permute(2, 0, 1).unsqueeze(0).float() / 255.0

    metrics["filename"].append(file)
    metrics["PSNR"].append(psnr(orig, enh, data_range=255))
    metrics["SSIM"].append(ssim(orig_gray, enh_gray, data_range=1.0))
    with torch.no_grad(): metrics["BRISQUE"].append(brisque(torch_enh).item())
    metrics["PIQE"].append(piqe(enh))

df = pd.DataFrame(metrics)
df.to_csv("ZeroDCE-CBAM/Results/cbam_zero_dce_metrics.csv", index=False)
print(df.describe())

# ============================================================
# 🏁 7. MODEL COMPARISON SUMMARY
# ============================================================

results_dir = "ZeroDCE-CBAM/Results/"
csv_files = [f for f in os.listdir(results_dir) if f.endswith(".csv")]

summary_data = []
for file in csv_files:
    df = pd.read_csv(os.path.join(results_dir, file))
    summary_data.append({
        "Model": file.replace(".csv", ""),
        "Avg_PSNR": df["PSNR"].mean(),
        "Avg_SSIM": df["SSIM"].mean(),
        "Avg_BRISQUE": df["BRISQUE"].mean(),
        "Avg_PIQE": df["PIQE"].mean(),
    })

summary_df = pd.DataFrame(summary_data).sort_values(by="Avg_PSNR", ascending=False)
summary_df.to_csv(os.path.join(results_dir, "model_comparison_summary.csv"), index=False)
print(summary_df)
