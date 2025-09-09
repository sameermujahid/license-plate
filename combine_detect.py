import cv2
from ultralytics import YOLO
import easyocr

# Load the pretrained YOLOv8 models for vehicle and license plate detection
vehicle_model = YOLO('yolov8n.pt')  # Model for vehicle detection
license_plate_model = YOLO(r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\new_license_plate_detector.pt')  # Model for license plate detection

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])  # Specify languages

# Class names for the vehicle model
vehicle_class_names = vehicle_model.names
vehicle_class_ids = [2, 3, 5, 7]  # Car, motorcycle, bus, truck

def detect_vehicles_and_plates(video_path):
    cap = cv2.VideoCapture(video_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Perform vehicle detection
        vehicle_results = vehicle_model(frame)
        vehicle_detections = vehicle_results[0].boxes.data.tolist()

        # Process vehicle detections
        for result in vehicle_detections:
            x1, y1, x2, y2, conf, class_id = map(int, result)
            if class_id in vehicle_class_ids:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                label = f"{vehicle_class_names[class_id]}: {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Extract the region of interest for license plate detection
                vehicle_roi = frame[y1:y2, x1:x2]

                # Perform license plate detection
                license_plate_results = license_plate_model(vehicle_roi)
                if license_plate_results:
                    plate_detections = license_plate_results[0].boxes.data.tolist()
                    for plate in plate_detections:
                        px1, py1, px2, py2, pconf, _ = map(int, plate)
                        cv2.rectangle(frame, (px1 + x1, py1 + y1), (px2 + x1, py2 + y1), (0, 255, 0), 2)  # Draw license plate box

                        # Crop the detected license plate region
                        license_plate_img = vehicle_roi[py1:py2, px1:px2]

                        # Perform OCR on the license plate
                        ocr_results = reader.readtext(license_plate_img)
                        for (bbox, text, prob) in ocr_results:
                            # Draw the OCR results
                            (top_left, top_right, bottom_right, bottom_left) = bbox
                            top_left = tuple(map(int, top_left))
                            bottom_right = tuple(map(int, bottom_right))
                            cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)
                            cv2.putText(frame, text, (top_left[0], top_left[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Display the frame
        cv2.imshow('Vehicle and License Plate Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Example usage
video_path = r'C:\Users\samee\PycharmProjects\vehicle_plate_detection\gettyimages-807748644-640_adpp.mp4'
detect_vehicles_and_plates(video_path)
