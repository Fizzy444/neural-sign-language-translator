# 🤟 SignaText AI — Real-Time Sign Language to Text Translator

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=flat&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Vision-00b488?style=flat&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=flat&logo=flask&logoColor=white)](https://flask.palletprojects.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-Frontend-646CFF?style=flat&logo=vite&logoColor=white)](https://vitejs.dev/)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Dataset-20BEFF?style=flat&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/fizzy2005/asl-alphabet-real-time-webcam-and-landmark-dataset/data)

**SignaText AI** is a full-stack, real-time sign language recognition system designed to translate webcam hand gestures into fluid text. Powered by Google's **MediaPipe Hand Landmarker** and a custom **TensorFlow/Keras** neural network, the application captures 3D hand spatial coordinates, normalizes scale and rotation, predicts symbols with high confidence, and constructs coherent sentences on a responsive **React + Vite** frontend.

---

## ✨ Key Features

- **⚡ Real-Time 3D Hand Tracking:** Uses MediaPipe Vision API to detect 21 hand landmarks per frame with robust confidence thresholds.
- **🧠 Custom Neural Network Classifier:** Lightweight TensorFlow/Keras model trained on coordinate-normalized landmark data for high-accuracy symbol prediction.
- **🔁 Intelligent Data Augmentation:** Automatically generates synthetic training data using scale jitter, coordinate noise, and bilateral hand flipping.
- **💬 Smart Sentence Construction:** Implements a moving buffer and hold-counter stabilization algorithm to prevent flickering and string together words into full sentences.
- **🖥️ Modern Web Interface:** Built with React 19 and Vite, featuring a live webcam feed, real-time prediction overlays, dynamic confidence indicators, and sentence management.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Webcam Feed] -->|CV2 / MediaPipe| B[3D Hand Landmark Extraction]
    B -->|21 Coordinates x 3| C[Scale & Wrist Normalization]
    C -->|Feature Vector| D[TensorFlow / Keras Classifier]
    D -->|Label & Confidence| E[Buffer & Stabilization Algorithm]
    E -->|REST API & Video Feed| F[Flask Backend Server]
    F -->|Live Stream & JSON State| G[React + Vite Frontend UI]
```

---

## 📂 Project Structure

```text
├── data/
│   └── landmarks.csv               # Raw landmark coordinate dataset
├── models/
│   ├── sign_model.keras            # Trained TensorFlow/Keras neural network
│   ├── label_encoder.pkl           # Pickled label encoder for symbol mapping
│   └── training_history.png        # Model loss/accuracy training plots
├── src/
│   ├── app.py                      # Flask backend API & streaming server
│   ├── collect.py                  # Landmark dataset collection utilities
│   ├── collect_from_camera.py      # Live webcam data capture script
│   ├── train.py                    # Data augmentation & model training pipeline
│   └── inference.py                # Standalone CLI inference tester
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # Main React UI component
│   │   ├── index.css               # Vanilla CSS styling
│   │   └── main.jsx                # React DOM entry point
│   ├── package.json                # Frontend dependencies & scripts
│   └── vite.config.js              # Vite bundler configuration
├── hand_landmarker.task            # MediaPipe task asset bundle
└── README.md                       # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python:** `3.10` or higher
- **Node.js:** `v18` or higher
- **Webcam:** Required for real-time gesture recognition

### 2. Backend Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Fizzy444/neural-sign-language-translator.git
   cd neural-sign-language-translator
   ```

2. **Create and activate a Python virtual environment:**
   ```bash
   # On Windows
   python -m venv .venv
   .venv\Scripts\activate

   # On macOS/Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Python dependencies:**
   ```bash
   pip install flask flask-cors opencv-python mediapipe tensorflow scikit-learn pandas numpy matplotlib
   ```

4. **Start the Flask backend server:**
   ```bash
   python src/app.py
   ```
   > The API server will start on `http://localhost:5000`.

### 3. Frontend Setup

1. **Open a new terminal and navigate to the frontend directory:**
   ```bash
   cd frontend
   ```

2. **Install Node dependencies:**
   ```bash
   npm install
   ```

3. **Start the Vite development server:**
   ```bash
   npm run dev
   ```
   > Open your browser to the URL displayed in the terminal (typically `http://localhost:5173`).

---

## 📊 Dataset

The complete raw image dataset (~13,000+ real-time webcam ASL alphabet captures) was **created, curated, and published by the author of this repository** specifically for training robust real-time gesture recognition models:

- 👤 **Created by:** [Fizzy (@Fizzy444)](https://github.com/Fizzy444)
- 📥 **Download on Kaggle:** [ASL Alphabet Real-Time Webcam & Landmark Dataset](https://www.kaggle.com/datasets/fizzy2005/asl-alphabet-real-time-webcam-and-landmark-dataset/data)
- 📝 **Details:** Includes 26 classes (A–Z) with ~500 images per class captured under everyday natural indoor lighting conditions.

---

## 🧪 Training & Data Collection

If you wish to train the model on new sign language gestures or expand the vocabulary:

1. **Collect Data:**
   Run the live camera collection script and follow the on-screen prompts to record hand landmarks for new classes:
   ```bash
   python src/collect_from_camera.py
   ```

2. **Train the Model:**
   Execute the training script to preprocess data, apply augmentations (noise, scale jitter, hand flipping), train the Keras model, and output the updated weights and encoder:
   ```bash
   python src/train.py
   ```

---

## 🛠️ Tech Stack

- **Computer Vision:** [OpenCV](https://opencv.org/), [MediaPipe Vision API](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- **Deep Learning & ML:** [TensorFlow 2 / Keras](https://www.tensorflow.org/), [Scikit-Learn](https://scikit-learn.org/), [NumPy](https://numpy.org/), [Pandas](https://pandas.pydata.org/)
- **Backend API:** [Flask](https://flask.palletprojects.com/), [Flask-CORS](https://flask-cors.readthedocs.io/)
- **Frontend UI:** [React 19](https://react.dev/), [Vite](https://vitejs.dev/)

---

## 👨‍💻 Author & Creator

**Fizzy (@Fizzy444)** — *Creator of SignaText AI and the accompanying Kaggle ASL Webcam Dataset.*
- **GitHub:** [@Fizzy444](https://github.com/Fizzy444)
- **Kaggle:** [fizzy2005](https://www.kaggle.com/fizzy2005)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
