import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from config import *
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

def create_transfer_model():
    
    base_model = MobileNetV3Small(
        weights='imagenet',
        include_top=False
    )

    # --- PHASE 1 SETTING ---
    # Freeze the entire base model
    base_model.trainable = False
    # --- END PHASE 1 SETTING ---

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    
    x = preprocess_input(inputs * 255.0) 
    
    # Set training=False for Phase 1
    x = base_model(x, training=False) 
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
    
    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=LEARNING_RATE, # This will be 1e-4
            weight_decay=0.01
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model

def create_custom_cnn():
    """Wrapper function to create the transfer learning model."""
    return create_transfer_model()