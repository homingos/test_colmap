import cv2
import os

# Video file path
video_path = 'IMG_1832.MOV'

# Output directory
output_dir = 'images'

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Open video file
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video file {video_path}")
    exit(1)

frame_count = 0
saved_count = 0
frame_interval = 15  # Extract every 15th frame

print(f"Extracting every {frame_interval}th frame from {video_path}...")

while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    # Extract every 15th frame
    if frame_count % frame_interval == 0:
        # Save frame as image
        output_path = os.path.join(output_dir, f'frame_{frame_count:06d}.jpg')
        cv2.imwrite(output_path, frame)
        saved_count += 1
        
        if saved_count % 10 == 0:
            print(f"Saved {saved_count} frames...")
    
    frame_count += 1

cap.release()
print(f"\nExtraction complete!")
print(f"Total frames processed: {frame_count}")
print(f"Frames saved: {saved_count}")
print(f"Images saved to: {output_dir}/")

