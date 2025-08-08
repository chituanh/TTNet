import os
import math
import argparse


def get_random_eraser(p=0.5, s_l=0.02, s_h=0.4, r_1=0.3, r_2=1 / 0.3, v_l=0, v_h=255, pixel_level=False):
    import numpy as np
    def eraser(input_img):
        img_h, img_w, img_c = input_img.shape
        p_1 = np.random.rand()
        if p_1 > p:
            return input_img
        while True:
            s = np.random.uniform(s_l, s_h) * img_h * img_w
            r = np.random.uniform(r_1, r_2)
            w = int(np.sqrt(s / r))
            h = int(np.sqrt(s * r))
            left = np.random.randint(0, img_w)
            top = np.random.randint(0, img_h)
            if left + w <= img_w and top + h <= img_h:
                break
        if pixel_level:
            c = np.random.uniform(v_l, v_h, (h, w, img_c))
        else:
            c = np.random.uniform(v_l, v_h)
        input_img[top:top + h, left:left + w, :] = c
        return input_img

    return eraser


def build_data_generator(dataset_dir: str, image_size: int, batch_size: int, augment: bool):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    if augment:
        datagen = ImageDataGenerator(
            rescale=1.0 / 255.0,
            featurewise_center=False,
            featurewise_std_normalization=False,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            preprocessing_function=get_random_eraser(v_l=0, v_h=1, pixel_level=True),
        )
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    return datagen.flow_from_directory(
        dataset_dir,
        target_size=(image_size, image_size),
        color_mode="rgb",
        shuffle=True,
        class_mode="categorical",
        batch_size=batch_size,
    )


def build_model(image_size: int, num_classes: int, learning_rate: float):
    import tensorflow as tf
    from tensorflow.keras.layers import Flatten, Dense, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import SGD
    from keras_vggface.vggface import VGGFace

    vgg_notop = VGGFace(
        model="resnet50",
        include_top=False,
        input_shape=(image_size, image_size, 3),
        pooling="avg",
    )

    last_layer = vgg_notop.get_layer("avg_pool").output
    x = Flatten(name="flatten")(last_layer)
    x = Dropout(0.5)(x)
    x = Dense(4096, activation="relu", name="fc6")(x)
    x = Dropout(0.5)(x)
    x = Dense(1024, activation="relu", name="fc7")(x)
    x = Dropout(0.5)(x)

    batch_norm_indices = [
        2, 6, 9, 13, 14, 18, 21, 24, 28, 31, 34, 38, 41, 45, 46, 53, 56, 60, 63, 66, 70, 73, 76,
        80, 83, 87, 88, 92, 95, 98, 102, 105, 108, 112, 115, 118, 122, 125, 128, 132, 135, 138,
        142, 145, 149, 150, 154, 157, 160, 164, 167, 170,
    ]
    for i in range(170):
        if i not in batch_norm_indices and i < len(vgg_notop.layers):
            vgg_notop.layers[i].trainable = False

    out = Dense(num_classes, activation="softmax", name="classifier")(x)
    model = Model(vgg_notop.input, out)

    optimizer = SGD(learning_rate=learning_rate, momentum=0.9, decay=0.0001, nesterov=True)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train emotion classification model using VGGFace backbone")
    parser.add_argument("--train-dir", type=str, default="./data/train", help="Path to training images directory")
    parser.add_argument("--val-dir", type=str, default="./data/val", help="Path to validation images directory")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Where to save models and logs")

    parser.add_argument("--epochs", type=int, default=128, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--image-size", type=int, default=197, help="Image size (square)")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="Initial learning rate")

    return parser.parse_args()


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.isdir(args.train_dir) or not os.path.isdir(args.val_dir):
        print("[ERROR] Dataset directories not found.")
        print(f" - train-dir: {args.train_dir}")
        print(f" - val-dir:   {args.val_dir}")
        print("Expected structure compatible with Keras flow_from_directory, e.g.:")
        print("  train/")
        print("    angry/")
        print("    happy/")
        print("    ...")
        print("  val/")
        print("    angry/")
        print("    happy/")
        print("    ...")
        return

    # Lazy import tf only when we actually need to train
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

    train_gen = build_data_generator(
        dataset_dir=args.train_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        augment=True,
    )
    val_gen = build_data_generator(
        dataset_dir=args.val_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        augment=False,
    )

    num_classes = train_gen.num_classes
    model = build_model(image_size=args.image_size, num_classes=num_classes, learning_rate=args.learning_rate)

    early_stopping = EarlyStopping(monitor="val_accuracy", patience=20, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor="val_accuracy", patience=10, verbose=1, factor=0.5, min_lr=0.0001)

    best_weights_path = os.path.join(args.output_dir, "best.weights.h5")
    checkpoint = ModelCheckpoint(
        filepath=best_weights_path,
        save_weights_only=True,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    )

    steps_per_epoch = max(1, math.ceil(train_gen.samples / float(args.batch_size)))
    validation_steps = max(1, math.ceil(val_gen.samples / float(args.batch_size)))

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        epochs=args.epochs,
        callbacks=[reduce_lr, early_stopping, checkpoint],
        shuffle=True,
        verbose=1,
    )

    # Ensure best weights are loaded, then save the full model
    if os.path.isfile(best_weights_path):
        model.load_weights(best_weights_path)

    model.save(os.path.join(args.output_dir, "model.h5"))

    # Persist training curves
    try:
        import matplotlib.pyplot as plt
        import json

        curves_path = os.path.join(args.output_dir, "history.json")
        with open(curves_path, "w") as f:
            json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f)

        plt.figure(figsize=(20, 6))
        # Accuracy
        plt.subplot(1, 2, 1)
        if "accuracy" in history.history:
            plt.plot(history.history["accuracy"], label="Training")
        if "val_accuracy" in history.history:
            plt.plot(history.history["val_accuracy"], label="Validation")
        plt.title("Training and validation accuracy")
        plt.xlabel("epochs")
        plt.ylabel("accuracy")
        plt.legend()

        # Loss
        plt.subplot(1, 2, 2)
        if "loss" in history.history:
            plt.plot(history.history["loss"], label="Training")
        if "val_loss" in history.history:
            plt.plot(history.history["val_loss"], label="Validation")
        plt.title("Training and validation loss")
        plt.xlabel("epochs")
        plt.ylabel("loss")
        plt.legend()

        fig_path = os.path.join(args.output_dir, "training_curves.png")
        plt.savefig(fig_path, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"[WARN] Failed to save plots: {e}")


if __name__ == "__main__":
    main()