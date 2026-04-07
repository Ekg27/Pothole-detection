from ultralytics import YOLO
import cv2

# Path to your fused model
model_path = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\runs\detect\pothole_detector3\weights\best.pt"

# Path to the image you want to test
image_path = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_project\dataset\potholes\8.jpg"

# Load the model
model = YOLO(model_path)

# Run inference (do NOT use show=True here)
results = model.predict(source=image_path, conf=0.3, imgsz=640)

# Draw boxes on the image
img_with_boxes = results[0].plot()  # returns a numpy array

# Display the image using OpenCV
cv2.imshow("Pothole Detection", img_with_boxes)
cv2.waitKey(0)  # wait until any key is pressed
cv2.destroyAllWindows()