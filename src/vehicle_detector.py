import cv2
import numpy as np
import os


VIDEO_PATH = os.path.join('data', 'Traffic.mp4')
ROI_HEIGHT = 600
MIN_AREA = 800

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"Error: Video not found at {VIDEO_PATH}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    
    # Background Subtractor (MOG2)
    object_detector = cv2.createBackgroundSubtractorMOG2(history=400, varThreshold=15, detectShadows=True)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    # Morphological Kernel
    kernel = np.ones((3,3), np.uint8)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        roi_frame = frame[0:ROI_HEIGHT, :]

        # --- NEW STEP: CONTRAST ENHANCEMENT ---
        # 1. Convert to Grayscale (CLAHE works on luminance)
        gray_frame = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)

        # 2. Apply CLAHE
        # This makes the gray car look distinct from the gray road
        enhanced_frame = clahe.apply(gray_frame)

        # 3. Apply Background Subtraction on the ENHANCED frame
        mask = object_detector.apply(enhanced_frame)
        
        # --- Standard Cleaning ---
        _, mask_clean = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)
        mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_OPEN, kernel)
        mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)
        
        # Optional: Dilate slightly to connect broken car parts
        mask_clean = cv2.dilate(mask_clean, kernel, iterations=1)

        # --- Contours ---
        contours, _ = cv2.findContours(mask_clean, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) > MIN_AREA:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(roi_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # SHOW THE DIFFERENCE
        # Display the enhanced view to understand what the computer sees
        cv2.imshow("CLAHE Input", enhanced_frame)
        cv2.imshow("Vehicle Detection", roi_frame)
        
        if cv2.waitKey(30) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()