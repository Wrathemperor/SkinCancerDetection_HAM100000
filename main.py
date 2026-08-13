import os
import numpy as np
import matplotlib.pyplot as plt
from data_preprocessing import create_data_generators
from model_architecture import create_custom_cnn
from src.visualization import plot_training_history, plot_confusion_matrix
from config import *
import tensorflow as tf
from tensorflow import keras
import glob
from sklearn.metrics import confusion_matrix

def main():
    print("=== SKIN CANCER DETECTION: PHASE 2 (Fine-Tuning) ===")
    print("Loading HAM10000 dataset...")

    train_gen, val_gen, test_gen = create_data_generators()

    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Test samples: {test_gen.samples}")

    checkpoint_path = os.path.join(MODELS_DIR, "checkpoints", "finetune_epoch_{epoch:02d}.keras")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    initial_learning_rate = LEARNING_RATE
    decay_steps = EPOCHS
    cosine_decay_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate,
        decay_steps=decay_steps,
        alpha=0.0
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=20,
            restore_best_weights=True
        ),
        tf.keras.callbacks.LearningRateScheduler(lambda epoch, lr: float(cosine_decay_schedule(epoch))),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, 'best_finetuned_model.keras'), 
            monitor='val_accuracy',
            save_best_only=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            save_weights_only=False,
            save_freq='epoch'
        )
    ]
    
    best_model_path = os.path.join(MODELS_DIR, 'best_cnn_model.keras')
    initial_epoch = 0 
    if os.path.exists(best_model_path):
        print(f"\nLoading best model from {best_model_path} for fine-tuning...\n")
        model = tf.keras.models.load_model(best_model_path)
        
    
        model.compile(
            optimizer=keras.optimizers.AdamW(
                learning_rate=LEARNING_RATE,
                weight_decay=0.01
            ),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        print("Model re-compiled with new fine-tuning settings.")
        
    else:
        print(f"ERROR: 'best_cnn_model.keras' not found in {MODELS_DIR}")
        print("Please run the initial training (Phase 1) first.")
        return 

    model.summary()
    
    print(f"\nFine-tuning model for {EPOCHS} epochs...")
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
        initial_epoch=initial_epoch
    )
    
    plot_training_history(history)
    
    print("\nEvaluating fine-tuned model on test set...")
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(test_gen)
    
    print(f"Test Accuracy: {test_accuracy:.3f}")
    print(f"Test Precision: {test_precision:.3f}")
    print(f"Test Recall: {test_recall:.3f}")
    
    test_gen.reset()
    predictions = model.predict(test_gen)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes
    
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES)
    
    print(f"\nModel saved to: {os.path.join(MODELS_DIR, 'best_finetuned_model.keras')}")
    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    main()