import streamlit as st
from ultralytics import YOLO
import cv2
import easyocr
import pandas as pd
import re
import tempfile
import os

# Load models
coco_model = YOLO(r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\yolov8n.pt')
license_plate_detector = YOLO(r"C:\Users\samee\PycharmProjects\vehicle_plate_detection\lizyrunned.pt")
reader = easyocr.Reader(['en'])

# Define vehicle classes (example, update as needed)
vehicle_classes = {
    0: "Car",
    1: "Motorbike",
    2: "Bus",
    3: "Truck",
    # Add more classes as per your model's configuration
}

# Define function for license plate validation
def is_valid_license_plate(plate):
    patterns = [
        r'^[A-Z]{1,3}\d{1,3}[A-Z]{1,3}$',
        r'^[A-Z]{2,3}\d{2,3}$',
        r'^\d{1,3}[A-Z]{1,3}$',
        r'^[A-Z]{1,3}\d{1,2}[A-Z]{1,2}$',
        r'^[A-Z]{1,2}\d{1,4}$',
        r'^[A-Z0-9]{5,10}$'
    ]
    if not (5 <= len(plate) <= 10):
        return False
    return any(re.match(pattern, plate) for pattern in patterns)

# Main app function
def main():
    st.title("Vehicle and License Plate Detection")

    # Upload files
    uploaded_file = st.file_uploader("Upload an image or video", type=['jpg', 'jpeg', 'png', 'mp4'])

    if uploaded_file is not None:
        # Temporary file to store the uploaded file
        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            temp_file.write(uploaded_file.read())
            temp_file_path = temp_file.name

        results = []
        detected_license_plates = set()

        # Process video or image
        if uploaded_file.type == 'video/mp4':
            cap = cv2.VideoCapture(temp_file_path)
            frame_skip = 2
            frame_nmr = -1

            while cap.isOpened():
                frame_nmr += 1
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_nmr % frame_skip != 0:
                    continue

                frame_resized = cv2.resize(frame, (480, 270))
                vehicle_detections = coco_model(frame_resized)[0]

                for vehicle in vehicle_detections.boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = vehicle
                    if score >= 0.6:
                        vehicle_type = vehicle_classes.get(int(class_id), "Unknown")

                        license_plate_detections = license_plate_detector(frame_resized)[0]
                        for license_plate in license_plate_detections.boxes.data.tolist():
                            lp_x1, lp_y1, lp_x2, lp_y2, lp_score, lp_class_id = license_plate
                            if lp_score >= 0.6:
                                license_plate_crop = frame[int(lp_y1):int(lp_y2), int(lp_x1):int(lp_x2)]
                                license_plate_text = ''.join(reader.readtext(license_plate_crop, detail=0,
                                                                              allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')).strip()

                                if license_plate_text and is_valid_license_plate(license_plate_text):
                                    unique_id = (vehicle_type, license_plate_text)
                                    if unique_id not in detected_license_plates:
                                        detected_license_plates.add(unique_id)
                                        results.append((vehicle_type, license_plate_text, frame_nmr))

                # Optional: Display frame in the app
                st.image(frame, channels="BGR", caption=f"Frame {frame_nmr}")

            cap.release()
        else:
            # Process a single image
            image = cv2.imread(temp_file_path)
            frame_resized = cv2.resize(image, (480, 270))
            vehicle_detections = coco_model(frame_resized)[0]

            for vehicle in vehicle_detections.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = vehicle
                if score >= 0.6:
                    vehicle_type = vehicle_classes.get(int(class_id), "Unknown")

                    license_plate_detections = license_plate_detector(frame_resized)[0]
                    for license_plate in license_plate_detections.boxes.data.tolist():
                        lp_x1, lp_y1, lp_x2, lp_y2, lp_score, lp_class_id = license_plate
                        if lp_score >= 0.6:
                            license_plate_crop = image[int(lp_y1):int(lp_y2), int(lp_x1):int(lp_x2)]
                            license_plate_text = ''.join(reader.readtext(license_plate_crop, detail=0,
                                                                          allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')).strip()

                            if license_plate_text and is_valid_license_plate(license_plate_text):
                                unique_id = (vehicle_type, license_plate_text)
                                if unique_id not in detected_license_plates:
                                    detected_license_plates.add(unique_id)
                                    results.append((vehicle_type, license_plate_text, 0))  # Frame number for images can be set to 0

            # Optionally show the processed image
            st.image(image, caption="Processed Image")

        # Save results to CSV
        if results:
            df = pd.DataFrame(results, columns=['Vehicle Type', 'License Plate', 'Frame Number'])
            csv_file_path = 'detected_license_plates.csv'
            df.to_csv(csv_file_path, index=False)

            st.success("Detection complete! Download your results below:")
            with open(csv_file_path, 'rb') as f:
                st.download_button("Download CSV", f, file_name=csv_file_path)

        # Clean up temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

if __name__ == "__main__":
    main()
