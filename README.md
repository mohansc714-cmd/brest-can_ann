# Breast Cancer Classification using ANN

An end-to-end deep learning application for breast cancer diagnosis using Artificial Neural Networks (ANN) built with TensorFlow and deployed with Flask.

## 🎯 Overview

This application uses a Sequential Neural Network to classify breast cancer tumors as **Malignant** or **Benign** based on cellular features extracted from digitized images of fine needle aspirate (FNA) of breast mass.

## 📊 Model Performance

- **Test Accuracy**: 97.37%
- **Architecture**: Sequential ANN with Dense and Dropout layers
- **Framework**: TensorFlow/Keras

## 🚀 Features

- Real-time prediction through interactive web interface
- Premium dark-mode UI with glassmorphism design
- High accuracy neural network model
- RESTful API for predictions

## 🛠️ Tech Stack

- **Backend**: Flask
- **ML Framework**: TensorFlow
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **Visualization**: Matplotlib
- **Deployment**: Docker, Hugging Face Spaces

## 📦 Installation

```bash
pip install -r requirements.txt
```

## 🏃 Running Locally

```bash
python app.py
```

Access the application at `http://localhost:7860`

## 🐳 Docker Deployment

```bash
docker build -t breast-cancer-ann .
docker run -p 7860:7860 breast-cancer-ann
```

## 📁 Project Structure

```
├── app.py                          # Flask application
├── model.py                        # Model training script
├── breast_cancer_ann_model.h5      # Trained model
├── data.csv                        # Dataset
├── requirements.txt                # Dependencies
├── Dockerfile                      # Docker configuration
├── templates/
│   └── index.html                  # Web interface
└── static/
    └── style.css                   # Styling
```

## 🎨 UI Features

- Modern glassmorphism design
- Responsive layout
- Real-time prediction display
- Confidence score visualization

## 📈 Model Details

The Sequential ANN consists of:
- Input layer matching 30 cellular features
- Hidden layers with ReLU activation and Dropout
- Output layer with Sigmoid activation for binary classification

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## 📄 License

MIT License

## 👨‍💻 Author

Created with ❤️ for medical diagnostics assistance
