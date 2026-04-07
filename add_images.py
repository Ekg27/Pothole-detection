import os
import shutil
import random

# Paths
source_folder = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\normal"
train_images_folder = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\dataset\train\images"
valid_images_folder = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\dataset\valid\images"
train_labels_folder = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\dataset\train\labels"
valid_labels_folder = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\dataset\valid\labels"

# Create folders if they don't exist
for folder in [train_images_folder, valid_images_folder, train_labels_folder, valid_labels_folder]:
    os.makedirs(folder, exist_ok=True)

# Get all image files
images = [f for f in os.listdir(source_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

# Shuffle for randomness
random.shuffle(images)

# Split 80-20
split_index = int(len(images) * 0.8)
train_images = images[:split_index]
valid_images = images[split_index:]

# Function to copy images and create empty labels
def copy_images_and_labels(image_list, images_folder, labels_folder):
    for img in image_list:
        # Copy image
        shutil.copy2(os.path.join(source_folder, img), os.path.join(images_folder, img))
        # Create empty label file
        label_file = os.path.splitext(img)[0] + ".txt"
        open(os.path.join(labels_folder, label_file), 'w').close()

# Copy train and valid images + labels
copy_images_and_labels(train_images, train_images_folder, train_labels_folder)
copy_images_and_labels(valid_images, valid_images_folder, valid_labels_folder)

print(f"Training images: {len(train_images)}")
print(f"Validation images: {len(valid_images)}")
print("Done! Images and empty labels created.")