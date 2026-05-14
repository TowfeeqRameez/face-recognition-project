import cv2
import os

def capture_face(name):
    # Ensure dataset directory exists
    dataset_dir = "dataset"
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)
        
    filepath = os.path.join(dataset_dir, f"{name}.jpg")
    
    print(f"Starting webcam to capture face for '{name}'...")
    print("Press 's' to SAVE the image, or 'q' to QUIT.")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        # Display instructions on the frame
        cv2.putText(frame, "Press 's' to save your face", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
        cv2.imshow("Capture Face", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            # Save the frame
            cv2.imwrite(filepath, frame)
            print(f"Success! Saved your face to {filepath}")
            
            # Since DeepFace caches the dataset in a .pkl file, we should delete the cache 
            # so it rebuilds it with the new image on the next run.
            cache_file = os.path.join(dataset_dir, "representations_arcface.pkl")
            if os.path.exists(cache_file):
                os.remove(cache_file)
                
            break
        elif key == ord('q'):
            print("Cancelled.")
            break
            
    cap.release()
    cv2.destroyAllWindows()

import sys

if __name__ == "__main__":
    name = "Towfeeq"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    capture_face(name)
