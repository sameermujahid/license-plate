import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import pytesseract

# Configure the path for Tesseract OCR
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Load the pre-trained YOLO models
vehicle_model = YOLO(r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\yolov8n.pt')  # Vehicle detection model
license_plate_model = YOLO(
    r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\new_license_plate_detector.pt')  # License plate detection model

# Class names (update this with your model's class names)
class_names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
               'boat']  # Add other classes as needed

# List of vehicle class IDs
vehicle_class_ids = [2, 3, 5, 7]  # 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'

# Data storage for detected vehicles and license plates
detected_data = []


def detect_vehicles_and_plates(video_path):
    cap = cv2.VideoCapture(video_path)  # Open the video file

    while cap.isOpened():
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
                    cv2.rectangle(frame, (x1, y1 - 20), (x2, y1), (255, 0, 0), cv2.FILLED)  # Background for text

                    # Get the label of the detected vehicle
                    vehicle_label = f'{class_names[class_id]}'
                    detected_data.append({'Vehicle Type': vehicle_label})

                    # Optionally, label the detected vehicle with its class name
                    cv2.putText(frame, vehicle_label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    # Now look for the license plate within the vehicle's bounding box
                    vehicle_frame = frame[y1:y2, x1:x2]
                    license_plate_results = license_plate_model.predict(vehicle_frame, conf=0.5)

                    # Loop through each license plate result
                    for result in license_plate_results:
                        plate_boxes = result.boxes
                        for plate_box in plate_boxes:
                            # Get bounding box coordinates for the license plate
                            px1, py1, px2, py2 = plate_box.xyxy[0].cpu().numpy().astype(int)

                            # Draw a rectangle around the detected license plate
                            cv2.rectangle(frame, (x1 + px1, y1 + py1), (x1 + px2, y1 + py2), (0, 0, 255),
                                          2)  # Red box for license plates

                            # Extract the license plate from the vehicle frame
                            license_plate_image = vehicle_frame[py1:py2, px1:px2]

                            # Convert the license plate image to grayscale for OCR
                            gray_plate = cv2.cvtColor(license_plate_image, cv2.COLOR_BGR2GRAY)

                            # Use Tesseract to extract text from the license plate
                            license_plate_text = pytesseract.image_to_string(gray_plate, config='--psm 8').strip()

                            # Store the result
                            detected_data[-1][
                                'License Plate'] = license_plate_text  # Append to the last detected vehicle

        # Display the resulting frame
        cv2.imshow('Vehicle and License Plate Detection', frame)

        # Exit if the 'q' key is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()  # Release the video capture object
    cv2.destroyAllWindows()  # Close all OpenCV windows

    # Save detected data to CSV once the video is done processing
    df = pd.DataFrame(detected_data)
    df.to_csv('detected_vehicles.csv', index=False)


# Example usage
video_path = r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\istockphoto-1188451242-640_adpp_is - Trim.mp4'
detect_vehicles_and_plates(video_path)
