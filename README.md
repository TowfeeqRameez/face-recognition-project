# 🎯 Face Recognition System (Python + OpenCV)

A real-time face recognition system built using **Python**, **OpenCV**, and **face recognition techniques**. This project captures faces, trains a model, and identifies individuals through a webcam feed.

---

## 🚀 Features

* 📸 Capture and store face images
* 🧠 Train face recognition model
* 🎥 Real-time face detection via webcam
* 👤 Identify known vs unknown faces
* 💾 Persistent dataset storage
* ⚡ Fast and lightweight implementation

---

## 🛠️ Tech Stack

* **Python 3**
* **OpenCV**
* **NumPy**
* **Face Recognition (dlib-based)**

---

## 📂 Project Structure

```
face_project/
│
├── face_recognizer.py     # Face recognition logic
├── face_detector.py       # Face detection logic
├── capture_face.py        # Capture and store dataset images
├── main.py                # Main entry point
├── requirements.txt       # Dependencies
│
├── dataset/               # Stored face encodings
│   └── ds_arcface_opencv_v2.pkl
│
├── README.md
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/face-recognition-project.git
cd face-recognition-project
```

### 2. Create virtual environment (recommended)

```bash
python3 -m venv face_env
source face_env/bin/activate   # Mac/Linux
face_env\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Step 1: Capture Faces

```bash
python capture_face.py
```

* Enter a name when prompted
* Face images will be stored in dataset

---

### Step 2: Train / Load Model

(Handled internally using stored dataset)

---

### Step 3: Run Face Recognition

```bash
python main.py
```

* Opens webcam
* Detects and recognizes faces in real-time

---

## 🧠 How It Works

1. **Face Detection**

   * Detects faces in each frame using OpenCV

2. **Feature Extraction**

   * Converts faces into numerical encodings

3. **Face Matching**

   * Compares live face encodings with stored dataset

4. **Prediction**

   * Displays name if match found
   * Otherwise labels as "Unknown"

---

## 📌 Requirements

Make sure you have:

* Python 3.8+
* Webcam access enabled

---

## ⚠️ Notes

* Ensure good lighting for better accuracy
* Avoid duplicate face entries
* Large datasets may slightly affect performance

---

## 🌟 Future Improvements

* Add GUI (Tkinter / Flask / Streamlit)
* Store data in database instead of pickle
* Improve accuracy with deep learning models
* Add multi-user support
* Deploy as a web app

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repo
2. Create a new branch
3. Commit changes
4. Open a pull request

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 🙌 Acknowledgements

* OpenCV community
* Face recognition libraries
* Python ecosystem

---

## 📬 Contact

For any queries or suggestions, feel free to reach out!

---

⭐ If you like this project, give it a star on GitHub!
