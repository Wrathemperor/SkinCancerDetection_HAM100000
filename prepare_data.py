import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from config import RESULTS_DIR, DATA_DIR

def organize_ham10000_data():
    base_path = DATA_DIR
    metadata_path = os.path.join(base_path, 'HAM10000_metadata.csv')
    df = pd.read_csv(metadata_path)

    # --- BEFORE OVERSAMPLING PLOT ---
    original_counts = df['dx'].value_counts()
    plt.figure(figsize=(12, 6))
    sns.barplot(x=original_counts.index, y=original_counts.values, palette='viridis')
    plt.xlabel("Disease Class", fontsize=12)
    plt.ylabel("Number of Images", fontsize=12)
    plt.title("Class Distribution Before Oversampling", fontsize=16)
    plt.xticks(rotation=30)
    plt.savefig(os.path.join(RESULTS_DIR, 'class_distribution_before.png'))
    plt.show()

    image_folders = [
        os.path.join(base_path, 'HAM10000_images_part_1'),
        os.path.join(base_path, 'HAM10000_images_part_2')
    ]
    
    all_image_paths = {}
    for folder in image_folders:
        for img_file in os.listdir(folder):
            if img_file.endswith('.jpg'):
                all_image_paths[os.path.splitext(img_file)[0]] = os.path.join(folder, img_file)
    
    df['image_path'] = df['image_id'].map(all_image_paths)
    df.dropna(subset=['image_path'], inplace=True)
    
    train_dir = os.path.join(base_path, 'train')
    val_dir = os.path.join(base_path, 'validation')
    test_dir = os.path.join(base_path, 'test')
    splits = [train_dir, val_dir, test_dir]
    classes = df['dx'].unique()
    
    for split_dir in splits:
        for class_name in classes:
            os.makedirs(os.path.join(split_dir, class_name), exist_ok=True)
            
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['dx'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['dx'])

    def move_images(dataframe, split_name):
        for _, row in dataframe.iterrows():
            src_path = row['image_path']
            dst_folder = os.path.join(base_path, split_name, row['dx'])
            shutil.copy(src_path, os.path.join(dst_folder, os.path.basename(src_path)))

    move_images(train_df, 'train')
    move_images(val_df, 'validation')
    move_images(test_df, 'test')
    
    print("Initial file move complete. Starting strategic oversampling...")

    # Strategic multipliers to boost rare classes without full balancing
    oversampling_multipliers = {
        'mel': 4,
        'bkl': 2,
        'bcc': 4,
        'akiec': 6,
        'vasc': 10,
        'df': 12,
        'nv': 1 
    }

    for folder in os.listdir(train_dir):
        folder_path = os.path.join(train_dir, folder)
        initial_count = len(os.listdir(folder_path))
        target_count = initial_count * oversampling_multipliers.get(folder, 1)
        
        if initial_count < target_count:
            images = os.listdir(folder_path)
            extra_images_needed = target_count - initial_count
            for i in range(extra_images_needed):
                img_name = images[i % initial_count]
                src = os.path.join(folder_path, img_name)
                dst = os.path.join(folder_path, f"copy_{i}_{img_name}")
                shutil.copyfile(src, dst)
    
    print("Strategic oversampling complete!")

    after_counts = {folder: len(os.listdir(os.path.join(train_dir, folder))) for folder in os.listdir(train_dir)}
    balanced_train_samples = sum(after_counts.values())

    print(f"Original Train samples: {len(train_df)}")
    print(f"Balanced Train samples: {balanced_train_samples}")
    print(f"Validation samples: {len(val_df)}")
    print(f"Test samples: {len(test_df)}")

    plt.figure(figsize=(12, 6))
    sns.barplot(x=list(after_counts.keys()), y=list(after_counts.values()), palette='plasma')
    plt.xlabel("Disease Class", fontsize=12)
    plt.ylabel("Number of Images", fontsize=12)
    plt.title("Class Distribution After Strategic Oversampling (Training Set)", fontsize=16)
    plt.xticks(rotation=30)
    plt.savefig(os.path.join(RESULTS_DIR, 'class_distribution_after_strategic.png'))
    plt.show()

if __name__ == "__main__":
    organize_ham10000_data()