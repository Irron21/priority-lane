# PriorityLane: Traffic Light Preemption AI

PriorityLane is a Computer Vision engine built with Python, TensorFlow (MobileNetV2), OpenCV, and Streamlit. It uses Deep Learning to identify approaching emergency vehicles in real-time and visualizes a simulated traffic light preemption system (switching lights to green to prioritize emergency dispatch flow).

## Key Features

- **Transfer Learning Backbone:** Utilizes `MobileNetV2` fine-tuned for custom imagery classes to ensure extremely fast local inference suitable for real-time video inputs.
- **Preemption Logic Engine:** Evaluates visual classification confidence (>= 75%) to immediately manipulate a mocked traffic signal when triggers (`ambulance`, `fire_truck`, `police_car`) are detected. Systematically ignores civilian or press vehicles like `news_van`.
- **Three-Tier Input Interface:** Clean Streamlit dashboard allowing users to interact with the neural network via static images, pre-recorded videos (.mp4/.mov), or a live webcam feed.
- **Augmentation Pipeline:** Robust runtime data augmentation to mitigate overfitting on smaller custom datasets.

## Technology Stack

- **Python 3.10+**
- **Deep Learning:** TensorFlow 2.x & Keras
- **Computer Vision:** OpenCV (`cv2`)
- **Frontend / UI:** Streamlit
- **Data Handling:** NumPy, Matplotlib, PIL

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/PriorityLane.git
cd PriorityLane
```

### 2. Install Dependencies
Make sure you are in an isolated virtual environment (recommended), then install all dependencies:
```bash
pip install -r requirements.txt
```

### 3. Dataset Setup
Download your multi-class custom dataset (eg. from Roboflow) and format it directly into a `dataset` folder in the root directory. It should follow general Keras directory logic:
```text
PriorityLane/
├── dataset/
│   ├── train/
│   │   ├── ambulance/
│   │   ├── fire_truck/
│   │   ├── news_van/
│   │   └── police_car/
│   └── valid/
        └── [Same Classes]
```

### 4. Run the Pipeline

**A. Data Verification (Optional)**
Check if your dataset structure is completely aligned and test your data augmentation visualizer:
```bash
python data_loader.py
```
*(Check `output/augmented_samples.png` post-execution)*

**B. Train the Model**
Initiate the transfer learning process. This freezes the MobileNet weights, trains the custom upper dense layers, and actively saves a local `priority_lane_model.keras` checkpoint possessing the highest validation accuracy.
```bash
python train.py
```

**C. Launch the UI Dashboard**
Boot up the Streamlit interface to connect your webcam or pass physical image/video test media through the trained network.
```bash
streamlit run app.py
```

## Contributing
Contributions, issues, and architectural improvements are highly welcome!
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingAlgorithm`)
3. Commit your Changes (`git commit -m 'Add new preemption capability'`)
4. Push to the Branch (`git push origin feature/AmazingAlgorithm`)
5. Open a Pull Request

## License
Distributed under the MIT License. See `LICENSE` for more information.
