import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
from deepface import DeepFace
import cv2
import os

class FaceRecognizer:
    def __init__(self, db_path="dataset"):
        self.db_path = db_path
        
        # Create dataset directory if it doesn't exist
        if not os.path.exists(self.db_path):
            os.makedirs(self.db_path)
            
    def recognize_face(self, frame_or_path):
        """
        Takes a frame (numpy array) or image path and tries to recognize faces 
        against the database using the ArcFace model.
        """
        try:
            # We use enforce_detection=False so it doesn't crash if no face is perfectly aligned
            dfs = DeepFace.find(
                img_path=frame_or_path, 
                db_path=self.db_path, 
                model_name="ArcFace",
                enforce_detection=False,
                silent=True
            )
            
            # DeepFace returns a list of pandas DataFrames (one per face found)
            results = []
            for df in dfs:
                if len(df) > 0:
                    # df contains columns like 'identity', 'target_x', 'target_y', 'target_w', 'target_h', 'distance'
                    best_match = df.iloc[0]
                    identity = best_match['identity']
                    
                    # Extract just the filename without extension as the person's name
                    name = os.path.basename(identity).split('.')[0]
                    
                    # You can also get bounding boxes if DeepFace detected them
                    x = best_match.get('source_x', 0)
                    y = best_match.get('source_y', 0)
                    w = best_match.get('source_w', 0)
                    h = best_match.get('source_h', 0)
                    
                    results.append({
                        "name": name,
                        "distance": best_match['distance'],
                        "box": (x, y, w, h)
                    })
            return results
        except Exception as e:
            print(f"Recognition error: {e}")
            return []

if __name__ == "__main__":
    # Test block
    print("Initializing face recognizer...")
    recognizer = FaceRecognizer()
    print("Done. To test, please add an image of yourself to the 'dataset' folder.")
