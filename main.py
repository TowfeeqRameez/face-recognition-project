import cv2
import time
import os
from face_detector import FaceDetector
from face_recognizer import FaceRecognizer

def ask_for_name_opencv(frame):
    """Draws an overlay on the frame and captures keystrokes for a name."""
    name_chars = []
    
    while True:
        display_frame = frame.copy()
         
        # Darken the frame for the popup effect
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (display_frame.shape[1], display_frame.shape[0]), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)
        
        # Draw the popup box
        box_width = 400
        box_height = 200
        x1 = (display_frame.shape[1] - box_width) // 2
        y1 = (display_frame.shape[0] - box_height) // 2
        cv2.rectangle(display_frame, (x1, y1), (x1 + box_width, y1 + box_height), (255, 255, 255), -1)
        cv2.rectangle(display_frame, (x1, y1), (x1 + box_width, y1 + box_height), (0, 255, 0), 2)
        
        # Draw text
        cv2.putText(display_frame, "Unrecognized Face!", (x1 + 20, y1 + 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(display_frame, "Type name & press ENTER:", (x1 + 20, y1 + 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # Draw typed name
        current_name = "".join(name_chars)
        cv2.putText(display_frame, current_name + "_", (x1 + 20, y1 + 130), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
                    
        cv2.putText(display_frame, "Press ESC to cancel", (x1 + 20, y1 + 180), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        
        cv2.imshow('Face Detection & Recognition', display_frame)
        
        # Wait for key press indefinitely
        key = cv2.waitKey(0) & 0xFF
        
        if key == 13 or key == 10:  # Enter key
            return current_name
        elif key == 27:  # ESC key
            return None
        elif key == 8 or key == 127:  # Backspace (Mac usually uses 127)
            if len(name_chars) > 0:
                name_chars.pop()
        elif 32 <= key <= 126: # Valid ASCII characters
            name_chars.append(chr(key))

def main():
    print("Initializing components...")
    detector = FaceDetector()
    recognizer = FaceRecognizer(db_path="dataset")
    
    # Using webcam (0 is usually the built-in webcam)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    print("Application started. Press 'q' to exit.")
    
    # We don't want to run heavy DeepFace recognition on EVERY frame, 
    # it would make the video laggy. We'll run it every few frames.
    frame_counter = 0
    recognition_interval = 10 # Run recognition every 10 frames
    current_names = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        frame_counter += 1
        
        # 1. Fast detection using Haar Cascades
        faces = detector.detect_faces(frame)
        
        # 2. Recognition using DeepFace (ArcFace) periodically
        if frame_counter % recognition_interval == 0 and len(faces) > 0:
            # We pass the whole frame to deepface, it will find faces and recognize
            # This is wrapped in try/except in the recognizer to prevent crashes
            results = recognizer.recognize_face(frame)
            
            # Map results to our current_names list
            current_names = [res["name"] for res in results]
            
            # If we found faces but couldn't recognize anyone (or dataset is empty)
            if len(current_names) == 0:
                print("Unrecognized face detected! Pausing for registration...")
                
                # Show popup using OpenCV native drawing
                new_name = ask_for_name_opencv(frame)
                
                if new_name and new_name.strip():
                    new_name = new_name.strip()
                    # Save the current frame to dataset
                    dataset_dir = "dataset"
                    filepath = os.path.join(dataset_dir, f"{new_name}.jpg")
                    cv2.imwrite(filepath, frame)
                    print(f"Saved new face as '{new_name}' to {filepath}")
                    
                    # Delete the deepface cache so it rebuilds on next recognition
                    cache_file = os.path.join(dataset_dir, "representations_arcface.pkl")
                    if os.path.exists(cache_file):
                        os.remove(cache_file)
                        
                    # Add to current names so we display it immediately
                    current_names = [new_name]
                    
                    # Reset counter to skip immediate re-recognition
                    frame_counter = 1
                else:
                    print("Registration cancelled.")
        
        # 3. Draw bounding boxes
        frame = detector.draw_faces(frame, faces)
        
        # 4. Display names if recognized
        # (This is a simplified mapping: if we found names, we just print them near the top left.
        # A more advanced version would map the DeepFace bounding boxes to our OpenCV boxes).
        if current_names:
            y0, dy = 30, 30
            for i, name in enumerate(current_names):
                y = y0 + i * dy
                cv2.putText(frame, f"Recognized: {name}", (10, y), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Show the video feed
        cv2.imshow('Face Detection & Recognition', frame)
        
        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
