import tensorflow as tf
import matplotlib.pyplot as plt
import os

# Configuration
DATASET_PATH = 'emergency.v1i.folder' # Updated to match your actual folder name!
BATCH_SIZE = 16
IMG_SIZE = (224, 224) # Typical input size for MobileNetV2

def create_data_loaders(dataset_path=DATASET_PATH, batch_size=BATCH_SIZE, img_size=IMG_SIZE):
    """
    Loads the dataset using image_dataset_from_directory.
    We are not applying augmentation inside this loading function directly,
    so we can apply it later inside the training model as layers for better GPU utilization.
    """
    
    train_dir = os.path.join(dataset_path, 'train')
    valid_dir = os.path.join(dataset_path, 'valid')
    test_dir = os.path.join(dataset_path, 'test')
    
    print(f"Loading training data from: {train_dir}")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        shuffle=True,
        batch_size=batch_size,
        image_size=img_size,
        label_mode='categorical'
    )
    
    valid_ds = None
    if os.path.exists(valid_dir):
        print(f"Loading validation data from: {valid_dir}")
        valid_ds = tf.keras.utils.image_dataset_from_directory(
            valid_dir,
            shuffle=True,
            batch_size=batch_size,
            image_size=img_size,
            label_mode='categorical'
        )
        
    test_ds = None
    if os.path.exists(test_dir):
        print(f"Loading testing data from: {test_dir}")
        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            shuffle=False, 
            batch_size=batch_size,
            image_size=img_size,
            label_mode='categorical'
        )
        
    class_names = train_ds.class_names
    print(f"Found classes: {class_names}")
    
    # Configure datasets for performance tuning
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    if valid_ds:
        valid_ds = valid_ds.cache().prefetch(buffer_size=AUTOTUNE)
    if test_ds:
        test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)
        
    return train_ds, valid_ds, test_ds, class_names

def get_data_augmentation():
    """
    Returns a Keras Sequential model composed of standard augmentation layers.
    Ideal for our small dataset to prevent overfitting.
    """
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.2),
    ], name="data_augmentation")
    return data_augmentation

def visualize_augmented_images(train_ds, class_names):
    """Reads a batch from the dataset, applies augmentation, and visualizes it."""
    data_augmentation = get_data_augmentation()
    
    plt.figure(figsize=(10, 10))
    for images, labels in train_ds.take(1):
        first_image = images[0]
        first_image = tf.expand_dims(first_image, 0)
        
        label_idx = tf.argmax(labels[0]).numpy()
        class_name = class_names[label_idx]

        for i in range(9):
            ax = plt.subplot(3, 3, i + 1)
            augmented_image = data_augmentation(first_image, training=True)
            plt.imshow(augmented_image[0].numpy().astype("uint8"))
            plt.title(f"{class_name} ({i+1})")
            plt.axis("off")
            
    os.makedirs('output', exist_ok=True)
    out_path = os.path.join('output', 'augmented_samples.png')
    plt.savefig(out_path)
    print(f"\nVisualization saved: check {out_path} to verify augmented data!")
    
    try:
        plt.show()
    except Exception as e:
        print(f"Could not open interactive plot window: {e}")

if __name__ == "__main__":
    print("=== PriorityLane: Data Loader and Augmentation Test ===")
    try:
        train_ds, valid_ds, test_ds, class_names = create_data_loaders()
        print("\nGenerating augmented images to verify pipeline...")
        visualize_augmented_images(train_ds, class_names)
    except Exception as e:
        print(f"\nError loading data: {e}")