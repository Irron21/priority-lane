import os
import tensorflow as tf
import matplotlib.pyplot as plt
from data_loader import create_data_loaders, get_data_augmentation

def build_model(num_classes):
    """Builds the final MobileNetV2 transfer learning architecture."""
    # Build data augmentation pipeline
    data_augmentation = get_data_augmentation()
    
    # Load MobileNetV2 without the top dense layers
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze the base model to prevent destroying pre-trained weights
    base_model.trainable = False
    
    # Create new model on top
    inputs = tf.keras.Input(shape=(224, 224, 3))
    
    # Data Augmentation layer
    x = data_augmentation(inputs)
    
    # MobileNetV2 preprocessing mapping pixels to [-1, 1]
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    
    # Run in inference mode, so batchnorm statistics do not get updated
    x = base_model(x, training=False)
    
    # Flatten the outputs with GlobalAveragePooling2D
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    # Dropout to prevent overfitting
    x = tf.keras.layers.Dropout(0.2)(x)
    
    # Output layer with generic unit size based on dynamically loaded classes
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    # Final Model
    model = tf.keras.Model(inputs, outputs, name="PriorityLane_MobileNetV2")
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def plot_history(history):
    """Plots and saves the Model Training history accuracy and loss."""
    acc = history.history['accuracy']
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history['loss']
    val_loss = history.history.get('val_loss', [])
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 6))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    if val_acc:
        plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    plt.grid(True)

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    if val_loss:
        plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.grid(True)

    # Ensure output dir exists, then save
    os.makedirs('output', exist_ok=True)
    out_path = os.path.join('output', 'training_history.png')
    plt.savefig(out_path)
    print(f"\\n[INFO] Training history graph saved to {out_path}")
    
    try:
        plt.show()
    except Exception as e:
        pass

def main():
    print("=== PriorityLane: Phase 2 Model Training ===")
    
    # 1. Load Data
    train_ds, valid_ds, test_ds, class_names = create_data_loaders()
    num_classes = len(class_names)
    print(f"Dynamically determined 'num_classes' = {num_classes} from directory names.")
    
    if valid_ds is None:
        print("WARNING: 'valid' split dataset not found.")
        print("Falling back to training split for validation metrics (this is heavily discouraged).")
        valid_ds = train_ds

    # 2. Build Model
    model = build_model(num_classes)
    model.summary()
    
    # 3. Callbacks
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath='priority_lane_model.keras',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    # 4. Train
    print("\\n[INFO] Commencing Training Phase...")
    history = model.fit(
        train_ds,
        epochs=20,
        validation_data=valid_ds,
        callbacks=[early_stopping, model_checkpoint]
    )
    
    # 5. Output Graphics
    print("\\n[INFO] Generating Training History Plots...")
    plot_history(history)
    print("[INFO] Model execution fully completed!")

if __name__ == "__main__":
    main()
