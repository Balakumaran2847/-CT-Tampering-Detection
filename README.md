# CT Tampering Detection

A deep learning-based Digital Image Processing project that classifies CT images as **Tampered** or **Legitimate** using a Convolutional Neural Network (CNN). The application also supports visual highlighting of suspected tampered regions using available reviewer annotations.

## Overview

Medical image integrity is important for reliable diagnosis and analysis. This project explores the use of deep learning to identify potential manipulation in CT images.

The system provides a simple interface where users can upload a CT image, obtain a classification result, and view an annotated region when matching reviewer data is available.

## Features

- **CT Image Upload:** Upload supported CT images through a Streamlit interface.
- **Image Classification:** Classify images into two categories:
  - Tampered
  - Legitimate
- **Visual Localisation:** Display suspected regions using available reviewer annotations.
- **Prediction Scores:** View the model's output scores for both classes.
- **DICOM Support:** Process medical images in DICOM format.
- **Simple Interface:** Clean interface designed for straightforward image analysis.

## How It Works

1. The user uploads a CT image.
2. The image is converted to grayscale and resized to 128 × 128 pixels.
3. The preprocessed image is passed to a trained CNN model.
4. The model predicts whether the image is Tampered or Legitimate.
5. If matching reviewer annotation data is available, the application highlights the annotated region.

**Important:** Classification is performed by the CNN. Localisation is based on reviewer-provided annotations, not an independently generated CNN segmentation or localisation map.

## Model Architecture

The project uses a custom Convolutional Neural Network implemented with PyTorch.

The architecture consists of:

- Convolutional layer with 16 filters
- ReLU activation
- Max pooling
- Convolutional layer with 32 filters
- ReLU activation
- Max pooling
- Fully connected layer with 64 neurons
- Output layer with 2 classes

**Input size:** 128 × 128 grayscale image  
**Output classes:** Tampered and Legitimate

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | CNN development and training |
| Streamlit | Web application interface |
| OpenCV | Image processing |
| Pydicom | DICOM image handling |
| NumPy | Numerical operations |
| Pillow | Image loading and processing |

## Project Structure

```text
CT-TAMPERING-DETECTION/
│
├── app.py
│
├── backend/
│   ├── train_model.py
│   ├── predict.py
│   ├── prepare_data.py
│   ├── prepare_legitimate.py
│   └── organize_dataset.py
│
├── model/
│   └── ct_model.pth
│
├── dataset/
│   ├── tampered/
│   └── legitimate/
│
├── .gitignore
└── README.md
```

The dataset directory is excluded from the GitHub repository.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Balakumaran2847/-CT-Tampering-Detection.git
```

### 2. Navigate to the project directory

```bash
cd -CT-Tampering-Detection
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install torch torchvision streamlit pydicom opencv-python pillow numpy pandas
```

Install a PyTorch build compatible with your system's CPU or CUDA configuration if needed.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Training

The CNN training script is available at:

```text
backend/train_model.py
```

The expected dataset structure is:

```text
dataset/
├── tampered/
└── legitimate/
```

Run training from the project root:

```bash
python backend/train_model.py
```

The trained model is saved in the `model/` directory.

## Dataset

The project uses a small collection of CT image slices organised into Tampered and Legitimate categories.

Original medical image files and the dataset are not included in this public repository.

## Limitations

- The current dataset is small and is intended for academic experimentation.
- The reported test accuracy is based on a small random slice-level split and should not be interpreted as independently validated model performance.
- The model has not been clinically validated.
- Localisation depends on the availability of matching reviewer annotations.
- Prediction scores are model outputs and are not calibrated probabilities of clinical certainty.

## Future Improvements

- Expand the training dataset.
- Evaluate using patient-level train/test separation.
- Improve model generalisation and validation.
- Explore automated tampering localisation and segmentation.
- Evaluate performance using additional metrics such as precision, recall, F1-score, and Dice coefficient when appropriate.

## Disclaimer

This project is developed for academic and educational purposes as part of a Digital Image Processing course. It is not intended for clinical diagnosis or medical decision-making.

## Author

**Balakumaran**

GitHub: [Balakumaran2847](https://github.com/Balakumaran2847)
