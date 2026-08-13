import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import *

def create_data_generators():
    # Use more moderate augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,      # Reduced from 40
        width_shift_range=0.2,  # Reduced from 0.3
        height_shift_range=0.2, # Reduced from 0.3
        shear_range=0.2,        # Reduced from 0.3
        zoom_range=0.2,         # Reduced from 0.3
        horizontal_flip=True,
        brightness_range=[0.8, 1.2], # Reduced from [0.7, 1.3]
        fill_mode='nearest'
    )

    # Only rescale for validation and testing
    validation_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=True
    )

    validation_generator = validation_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )
    
    test_generator = validation_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False
    )
    
    return train_generator, validation_generator, test_generator