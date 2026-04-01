import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers
import matplotlib.pyplot as plt

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# Configuration - Optimized for better convergence
IMG_SIZE = 224
BATCH_SIZE = 16  # Smaller batch for better generalization
EPOCHS = 50  # More epochs but will stop early
TRAIN_DIR = "Training_Data"
MODEL_SAVE_PATH = "enhanced_fruit_disease_model.h5"

# Strong data augmentation to prevent overfitting
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.2,
    zoom_range=0.25,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest',
    validation_split=0.2
)

# Validation data - only rescaling
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Load training data
print("\nLoading training data...")
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# Load validation data
print("Loading validation data...")
validation_generator = val_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Print class information
print(f"\nClasses found: {train_generator.class_indices}")
print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {validation_generator.samples}")

# Build improved model
print("\nBuilding model...")
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model initially
base_model.trainable = False

# Add simplified custom layers with L2 regularization
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
x = BatchNormalization()(x)
x = Dropout(0.5)(x)
x = Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
x = Dropout(0.4)(x)
predictions = Dense(len(train_generator.class_indices), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile model with lower learning rate
model.compile(
    optimizer=Adam(learning_rate=0.00005),  # Lower LR for stability
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

# Callbacks - Early stopping at 5-6 epochs if no improvement
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=6,  # Stop after 6 epochs without improvement
        restore_best_weights=True,
        verbose=1,
        min_delta=0.001
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# Train model
print("\nStarting training...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    callbacks=callbacks,
    verbose=1
)

# Fine-tuning with very low learning rate
print("\n" + "="*60)
print("FINE-TUNING: Unfreezing last layers...")
print("="*60)
base_model.trainable = True

# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Recompile with much lower learning rate
model.compile(
    optimizer=Adam(learning_rate=5e-6),  # Very low LR for fine-tuning
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Fine-tuning callbacks with tighter early stopping
fine_callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1,
        min_delta=0.0005
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=2,
        min_lr=1e-8,
        verbose=1
    )
]

# Continue training
history_fine = model.fit(
    train_generator,
    epochs=20,
    validation_data=validation_generator,
    callbacks=fine_callbacks,
    verbose=1
)

# Combine histories
for key in history.history.keys():
    history.history[key].extend(history_fine.history[key])

# Save model
print(f"\nSaving model to {MODEL_SAVE_PATH}...")
model.save(MODEL_SAVE_PATH)
print("Model saved successfully!")

# Plot professional training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Calculate fine-tuning start point
fine_tune_start = len(history.history['accuracy']) - len(history_fine.history['accuracy'])

# Accuracy plot
ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2.5, color='#2E86AB')
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2.5, color='#A23B72')
ax1.axvline(x=fine_tune_start, color='red', linestyle='--', linewidth=2, label='Fine-tuning Start', alpha=0.7)
ax1.set_title('Model Accuracy Over Epochs', fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Epoch', fontsize=13, fontweight='bold')
ax1.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
ax1.legend(loc='lower right', fontsize=11, framealpha=0.9)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_ylim([0, 1.05])
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Loss plot
ax2.plot(history.history['loss'], label='Training Loss', linewidth=2.5, color='#2E86AB')
ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2.5, color='#A23B72')
ax2.axvline(x=fine_tune_start, color='red', linestyle='--', linewidth=2, label='Fine-tuning Start', alpha=0.7)
ax2.set_title('Model Loss Over Epochs', fontsize=16, fontweight='bold', pad=20)
ax2.set_xlabel('Epoch', fontsize=13, fontweight='bold')
ax2.set_ylabel('Loss', fontsize=13, fontweight='bold')
ax2.legend(loc='upper right', fontsize=11, framealpha=0.9)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('training_history.png', dpi=200, bbox_inches='tight')
print("Training history plot saved as 'training_history.png'")

# Print final results
print("\n" + "="*60)
print("TRAINING RESULTS")
print("="*60)
print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Final Training Loss: {history.history['loss'][-1]:.4f}")
print(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}")
print("="*60)
