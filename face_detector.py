import cv2
import os

class FaceDetector:
    def __init__(self):
        # Load the pre-trained Haar Cascade model for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise IOError("Could not load Haar cascade from " + cascade_path)

    def detect_faces(self, frame):
        """
        Detects faces in a given frame/image.
        Returns the frame with bounding boxes drawn, and the list of faces (x, y, w, h).
        """
        # Convert frame to grayscale for the face detection algorithm
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        return faces
    
    def draw_faces(self, frame, faces):
        """
        Draws bounding boxes around the detected faces.
        """
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
        return frame

if __name__ == "__main__":
    # Test the face detector on webcam
    print("Starting webcam... Press 'q' to quit.")
    cap = cv2.VideoCapture(0)
    detector = FaceDetector()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        faces = detector.detect_faces(frame)
        frame = detector.draw_faces(frame, faces)
        
        cv2.imshow('Face Detection Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
