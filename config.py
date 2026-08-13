import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data directories
DATA_DIR = os.path.join(BASE_DIR, 'data', 'HAM10000')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'validation')
TEST_DIR = os.path.join(DATA_DIR, 'test')

# Results and models directories
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Model path for Flask app inference
MODEL_PATH = os.path.join(MODELS_DIR, 'best_finetuned_model.keras')

# Create directories if they don't exist
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Model hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50 # Early stopping will find the best epoch

# Learning rate for fine-tuning
LEARNING_RATE = 1e-4 

# Class names for HAM10000
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

# Full diagnostic descriptions for prediction outputs
CLASS_LABELS = {
    'akiec': 'Actinic Keratoses / Bowen\'s Disease (AKIEC)',
    'bcc': 'Basal Cell Carcinoma (BCC)',
    'bkl': 'Benign Keratosis-like Lesions (BKL)',
    'df': 'Dermatofibroma (DF)',
    'mel': 'Melanoma (MEL)',
    'nv': 'Melanocytic Nevi (NV)',
    'vasc': 'Vascular Lesions (VASC)'
}