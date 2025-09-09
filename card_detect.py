import cv2
import easyocr
import re
import tkinter as tk
from PIL import Image, ImageTk

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])  # Specify the language(s) you want to use

def preprocess_image(image_path):
    """
    Load and preprocess the image for better OCR accuracy.
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Could not load image. Please check the file path.")
        return None

    # Convert to grayscale (not necessary for EasyOCR, but can be useful for other processing)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image, gray  # Return original image and grayscale version

def extract_text_and_boxes(image, processed_image):
    """
    Perform OCR on the image to extract text and their bounding boxes.
    """
    # Perform OCR using EasyOCR
    results = reader.readtext(processed_image)

    # Draw boxes on the original image
    for (bbox, text, prob) in results:
        (top_left, top_right, bottom_right, bottom_left) = bbox
        top_left = tuple(map(int, top_left))
        bottom_right = tuple(map(int, bottom_right))

        # Draw the bounding box
        cv2.rectangle(image, top_left, bottom_right, (0, 255, 0), 2)
        cv2.putText(image, text, (top_left[0], top_left[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return image

def extract_details(text):
    """
    Extract key details like name, email, phone number, website, and address.
    """
    details = {
        "name": None,
        "role": None,
        "phone": [],
        "email": None,
        "website": None,
        "address": None
    }

    lines = text.splitlines()
    for line in lines:
        line = line.strip()

        # Extracting name (assuming first line is the name)
        if details["name"] is None and len(line) > 0:
            details["name"] = line
            continue  # Skip to next line

        # Extracting role (assuming the next line is the role)
        if details["role"] is None and len(line) > 0:
            details["role"] = line
            continue  # Skip to next line

        # Extract phone numbers (assuming phone numbers start with + and have 10 digits)
        phone_match = re.findall(r'(\+?\d{1,2}[- ]?\d{3}[- ]?\d{3}[- ]?\d{4})', line)
        details["phone"].extend(phone_match)

        # Extract email
        email_match = re.search(r'[\w\.-]+@[\w\.-]+', line)
        if email_match:
            details["email"] = email_match.group()

        # Extract website (including variations like www or http/https)
        website_match = re.search(r'www\.[\w\.-]+|https?://[\w\.-]+', line)
        if website_match:
            details["website"] = website_match.group()

    # Clean up phone numbers to remove duplicates and format the output
    details["phone"] = list(set(details["phone"]))  # Remove duplicates

    # Combine remaining lines for address (if any)
    address_start_index = 3  # Adjust based on how many lines you expect to be name/role
    address_lines = lines[address_start_index:]
    details["address"] = ' '.join(address_lines).strip() if address_lines else None

    return details

def show_results(image, details):
    """
    Display the annotated image and extracted details in a window.
    """
    # Create window first
    root = tk.Tk()
    root.title("Extracted Business Card Details")

    # Convert image to PhotoImage format for Tkinter
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tk = ImageTk.PhotoImage(img_pil)

    # Store reference to the image to prevent garbage collection
    root.img_tk = img_tk  # Keep a reference to the image

    # Display image
    image_label = tk.Label(root, image=root.img_tk)
    image_label.pack()

    # Prepare details to display
    results = f"Name: {details['name']}\n"
    results += f"Role: {details['role']}\n"
    results += f"Phone: {details['phone']}\n"
    results += f"Email: {details['email']}\n"
    results += f"Website: {details['website']}\n"
    results += f"Address: {details['address']}\n"

    # Display extracted details
    details_label = tk.Label(root, text=results)
    details_label.pack()

    button = tk.Button(root, text="Close", command=root.quit)
    button.pack()

    # Start the Tkinter event loop
    root.mainloop()


def main(image_path):
    # Preprocess image
    original_image, processed_image = preprocess_image(image_path)
    if processed_image is None:
        return  # Stop the script if image loading failed

    # Perform OCR and get annotated image
    annotated_image = extract_text_and_boxes(original_image.copy(), processed_image)
    text = reader.readtext(processed_image, detail=0)  # Get just the text
    extracted_text = "\n".join(text)
    print("Extracted Text:\n", extracted_text)

    # Extract details
    details = extract_details(extracted_text)

    # Display the extracted details and the image
    show_results(annotated_image, details)


# Run the main function with a sample business card image
if __name__ == "__main__":
    image_path = r"C:\Users\samee\Downloads\1.png"
    main(image_path)
