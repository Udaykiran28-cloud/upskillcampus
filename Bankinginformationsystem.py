"""
weed_detection_train.py

A complete example: loads images from folders, fine-tunes MobileNetV2,
trains classifier, evaluates, saves model, and shows inference example.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# --------- CONFIG ----------
DATA_DIR = "dataset"         # parent dataset folder
BATCH_SIZE = 32
IMG_SIZE = (224, 224)        # MobileNetV2 default input
SEED = 123
EPOCHS = 10                  # increase for real training
MODEL_SAVE_PATH = "weed_detector_mobilenetv2.h5"
AUTOTUNE = tf.data.AUTOTUNE
# ---------------------------

# Helper: display sample images
def show_sample(dataset, class_names, n=9):
    plt.figure(figsize=(7,7))
    for images, labels in dataset.take(1):
        for i in range(n):
            ax = plt.subplot(3,3,i+1)
            plt.imshow(images[i].numpy().astype("uint8"))
            label = class_names[int(labels[i])]
            plt.title(label)
            plt.axis("off")
    plt.show()

# 1) Load datasets from folders
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    labels="inferred",
    label_mode="categorical",    # use categorical for multi-class
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_DIR, "val"),
    labels="inferred",
    label_mode="categorical",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"),
    labels="inferred",
    label_mode="categorical",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# 2) Performance: prefetch + cache
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 3) Data augmentation (applied only during training)
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="data_augmentation")

# show sample
show_sample(train_ds, class_names, n=9)

# 4) Build model: MobileNetV2 backbone + classifier head
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # freeze backbone for initial training

# Preprocessing layer (MobileNetV2 expects [-1,1])
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = preprocess_input(inputs)
x = data_augmentation(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = models.Model(inputs, outputs)
model.summary()

# 5) Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 6) Callbacks
earlystop = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)
checkpoint = callbacks.ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_loss", save_best_only=True)

# 7) Train (initial)
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[earlystop, reduce_lr, checkpoint]
)

# 8) Fine-tune: unfreeze some layers and continue training at lower LR
base_model.trainable = True
# Optionally, freeze first N layers to avoid overfitting
fine_tune_at = 100  # freeze layers before this index
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_epochs = 10
total_epochs = EPOCHS + fine_tune_epochs

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1] if history.epoch else 0,
    callbacks=[earlystop, reduce_lr, checkpoint]
)

# 9) Evaluate on test set
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test accuracy: {test_acc:.4f}, loss: {test_loss:.4f}")

# 10) Save final model (if checkpoint already saved best model, it's okay to resave)
model.save(MODEL_SAVE_PATH)
print(f"Saved model to {MODEL_SAVE_PATH}")

# 11) Inference helper
import pathlib
from PIL import Image

def predict_image(model, img_path, img_size=IMG_SIZE):
    img = Image.open(img_path).convert("RGB").resize(img_size)
    arr = np.array(img)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)  # batch dim
    preds = model.predict(arr)
    prob = np.max(preds)
    class_idx = np.argmax(preds)
    return class_names[class_idx], float(prob)

# Example usage:
# pred_class, prob = predict_image(model, "some_image.jpg")
# print(pred_class, prob)

# 12) Plot training curves
def plot_history(h1, h2=None):
    acc = h1.history.get("accuracy", [])
    val_acc = h1.history.get("val_accuracy", [])
    loss = h1.history.get("loss", [])
    val_loss = h1.history.get("val_loss", [])
    epochs_range = range(len(acc))
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(epochs_range, acc, label="train_acc")
    plt.plot(epochs_range, val_acc, label="val_acc")
    plt.legend()
    plt.title("Accuracy")
    plt.subplot(1,2,2)
    plt.plot(epochs_range, loss, label="train_loss")
    plt.plot(epochs_range, val_loss, label="val_loss")
    plt.legend()
    plt.title("Loss")
    plt.show()

plot_history(history, history_fine)
