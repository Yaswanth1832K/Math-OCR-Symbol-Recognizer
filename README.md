# Handwritten Math OCR (HOG + LBP + SVM)

A lightweight OCR system for recognizing handwritten mathematical symbols using classical Machine Learning. Supports digits, operators, and variables, and converts predictions into LaTeX format.

## Features
- Hybrid feature extraction using HOG + LBP
- Data augmentation (rotation, translation, scaling)
- SVM classifier for multi-class handwritten symbol recognition
- Segmentation of handwritten expressions into individual symbols
- LaTeX string generation from model predictions
- Generation of synthetic test collage images (3–5 symbols)
- Visualization of predicted symbols for debugging

## Technologies Used
Python, OpenCV, NumPy, Scikit-Learn, Scikit-Image, Matplotlib

## Installation
pip install opencv-python numpy matplotlib scikit-learn scikit-image

## Training the OCR Model
ocr = AugmentedFeatureOCR()
features, labels = ocr.load_and_augment_dataset("dataset/", max_samples=4000, augment_factor=1)
ocr.train_classifier(features, labels)

## Testing a Handwritten Image
symbols = ocr.segment_symbols_fixed("test.jpg", n_symbols=4)
pred = ocr.classify_symbols(symbols)
latex = ocr.to_latex(pred)
print("Predicted:", pred)
print("LaTeX:", latex)
ocr.visualize_results(symbols, pred)

## Generate Test Collages (Variable Symbol Count)
test_images_info = generate_test_collages_variable_length(
    data_dir="dataset/",
    classes=class_folders,
    n_test=50,
    min_symbols=3,
    max_symbols=5
)

## Example Collage Output
Saved test_image_12.jpg with 4 symbols: ['2', 'add', '3', 'mul']

## Test All Generated Images
test_all_images(ocr, test_images_info)

## Example Prediction
Predicted characters: ['2', 'add', '3', 'mul', 'x']
Generated LaTeX: 2 + 3 × x

## Requirements
opencv-python  
numpy  
matplotlib  
scikit-learn  
scikit-image  

