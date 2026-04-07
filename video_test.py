from ultralytics import YOLO
import cv2

# Path to your fused model
model_path = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\runs\detect\pothole_detector3\weights\best.pt"

# Path to the sample video
video_path = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\sample_video.mp4"

# Output video path
output_path = r"C:\Users\12p20\OneDrive\Desktop\coding\pothole_detection_yolo\output_detected.mp4"

# Load the model
model = YOLO(model_path)

# Open the video
cap = cv2.VideoCapture(video_path)

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Video writer to save output
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

print(f"Processing video: {total_frames} frames at {fps} FPS")

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference on the frame
    results = model.predict(source=frame, conf=0.3, imgsz=640, verbose=False)

    # Draw boxes on the frame
    annotated_frame = results[0].plot()

    # Write to output video
    out.write(annotated_frame)

    # Display live preview
    cv2.imshow("Pothole Detection", annotated_frame)

    frame_count += 1
    print(f"Frame {frame_count}/{total_frames}", end="\r")

    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("\nStopped early by user.")
        break

# Cleanup
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"\nDone! Output saved to: {output_path}")