import cv2
import numpy as np
import pytesseract
import pandas as pd
from ultralytics import YOLO
import time

# Load the pre-trained YOLO models
vehicle_model = YOLO(r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\yolov8s.pt')  # Vehicle detection model
license_plate_model = YOLO(r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\license_plate_detector2.pt')  # License plate detection model

# Configure Tesseract executable path (Update as needed)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Class names (update this with your model's class names)
class_names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat']  # Add other classes as needed

# List of vehicle class IDs
vehicle_class_ids = [2, 3, 5, 7]  # 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'

# Data storage for detected vehicles and license plates
detected_data = []

def extract_license_plate(frame, vehicle_box):
    """Extract license plate text from detected vehicle area."""
    # Get bounding box coordinates
    x1, y1, x2, y2 = vehicle_box.xyxy[0].cpu().numpy().astype(int)
    vehicle_region = frame[y1:y2, x1:x2]

    # Use the license plate model to predict on the vehicle region
    license_results = license_plate_model.predict(vehicle_region, conf=0.5)

    for license_result in license_results:
        for license_box in license_result.boxes:
            # Get bounding box coordinates for the license plate
            lx1, ly1, lx2, ly2 = license_box.xyxy[0].cpu().numpy().astype(int)

            # Extract the license plate image
            plate_img = vehicle_region[ly1:ly2, lx1:lx2]

            # Use Tesseract to recognize the license plate text
            plate_text = pytesseract.image_to_string(plate_img, config='--psm 8').strip()
            return plate_text

    return None

def detect_vehicles_only(video_path):
    cap = cv2.VideoCapture(video_path)  # Open the video file
    fps = cap.get(cv2.CAP_PROP_FPS)  # Get the video FPS
    frame_time = 1.0 / fps  # Calculate time per frame

    while cap.isOpened():
        start_time = time.time()  # Start time for frame processing

        ret, frame = cap.read()  # Read a frame from the video
        if not ret:
            break  # Exit if there are no frames left

        # Use the vehicle model to predict on the frame
        vehicle_results = vehicle_model.predict(frame, conf=0.5)

        # Loop through each vehicle result
        for result in vehicle_results:
            vehicle_boxes = result.boxes
            for vehicle_box in vehicle_boxes:
                class_id = int(vehicle_box.cls[0].cpu().numpy())  # Get class ID of the detected vehicle

                if class_id in vehicle_class_ids:  # Filter by vehicle classes
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = vehicle_box.xyxy[0].cpu().numpy().astype(int)

                    # Draw a rectangle around the detected vehicle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue box for vehicles

                    # Get the label of the detected vehicle
                    vehicle_label = f'{class_names[class_id]}'

                    # Extract license plate text
                    license_plate_text = extract_license_plate(frame, vehicle_box)

                    # Store the result
                    detected_data.append({'Vehicle Type': vehicle_label, 'License Plate': license_plate_text})

                    # Optionally, label the detected vehicle with its class name
                    cv2.putText(frame, vehicle_label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                    # If a license plate is detected, put the text on the frame
                    if license_plate_text:
                        cv2.putText(frame, license_plate_text, (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # Display the resulting frame
        cv2.imshow('Vehicle Detection', frame)

        # Calculate the time taken for processing and adjust wait time
        elapsed_time = time.time() - start_time
        wait_time = max(1, int((frame_time - elapsed_time) * 1000))  # Convert to milliseconds
        if cv2.waitKey(wait_time) & 0xFF == ord('q'):
            break

    cap.release()  # Release the video capture object
    cv2.destroyAllWindows()  # Close all OpenCV windows

    # Save detected data to Excel once the video is done processing
    df = pd.DataFrame(detected_data)
    df.to_excel('detected_vehicles.xlsx', index=False)

# Example usage
detect_vehicles_only(r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\istockphoto-1188451242-640_adpp_is.mp4')  # Replace with your video path
