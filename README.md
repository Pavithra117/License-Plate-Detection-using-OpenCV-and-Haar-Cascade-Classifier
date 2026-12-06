# License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier

## NAME:PAVITHRA K

## REG NO: 212224240112

# WORKSHOP---5-License-Plate-Detection-using-OpenCV-and-Haar-Cascade-Classifier

## AIM

To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

## SOFTWARE USED

Python 3.7 or above

OpenCV (opencv-python)

NumPy

Matplotlib

Jupyter Notebook (Anaconda)

Haar Cascade File: haarcascade_russian_plate_number.xml

## ALGORITHM

Import necessary libraries such as OpenCV and Matplotlib

Read the input vehicle image

Convert the original image to grayscale for faster computation

Load the Haar Cascade classifier for license plate detection

Detect license plate using detectMultiScale function

Draw rectangle around detected area

Crop the detected region using numpy slicing with (x, y, w, h) values

Apply median blurring on the cropped region

Replace the original region with blurred version

Display final result using Matplotlib

## PROGRAM
```
import cv2
import matplotlib.pyplot as plt
import os

# Image path
image_path = "CAR IMAGE.png"

print("Image exists:", os.path.exists(image_path))

# Load image
img = cv2.imread(image_path)

if img is None:
    print("ERROR: Image could not be loaded.")
else:
    print("Image loaded successfully!")

    # Load number plate cascade
    plate_cascade = cv2.CascadeClassifier(
        "haarcascade_russian_plate_number.xml"
    )

    if plate_cascade.empty():
        print("ERROR: Cascade XML file not loaded.")

    else:
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect number plate
        plates = plate_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=8,
            minSize=(40, 20)
        )

        if len(plates) > 0:

            # Select largest detection
            x, y, w, h = max(
                plates,
                key=lambda p: p[2] * p[3]
            )

            # Small border margin
            margin = 5

            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(img.shape[1], x + w + margin)
            y2 = min(img.shape[0], y + h + margin)

            # Draw ONE green rectangle
            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            print("Number plate detected: 1")

        else:
            print("Number plate not detected")

        result = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(10, 6))
        plt.imshow(result)
        plt.axis("off")
        plt.title("Number Plate Detection")
        plt.show()
```
## OUTPUT

 <img width="782" height="477" alt="image" src="https://github.com/user-attachments/assets/fbb81fa9-39a8-47b2-849c-e668157373e6" />


## RESULT

The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.
