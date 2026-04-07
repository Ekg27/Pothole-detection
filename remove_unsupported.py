import os

folder = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\dataset\train\images"
supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')

for f in os.listdir(folder):
    if not f.lower().endswith(supported_formats):
        print("Removing unsupported file:", f)
        os.remove(os.path.join(folder, f))