# Iris Flower Classification Trainer

This project contains a neural network implementation for classifying iris flowers using the famous Iris dataset with the scikit-learn framework.

## Files Description

- **`trainer.v2.py`** - Scikit-learn implementation with detailed logging

## Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

## Setup Instructions

### 1. Clone or Download the Project
```bash
# If using git
git clone <repository-url>
cd iris_trainer

# Or simply navigate to the project directory if you already have the files
cd /path/to/iris_trainer
```

### 2. Create a Virtual Environment (Recommended)
```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Training Script
```bash
python trainer.v2.py
```

## What the Script Does

The script follows a complete machine learning pipeline:

1. **Data Loading**: Loads the Iris dataset (150 samples, 4 features, 3 classes)
2. **Data Preprocessing**: Normalizes the features using StandardScaler
3. **Data Splitting**: Divides data into 80% training and 20% testing
4. **Model Building**: Creates a neural network with hidden layers
5. **Training**: Trains the model using backpropagation
6. **Evaluation**: Tests the model on unseen data and reports accuracy

## Expected Output

The script will display detailed progress information including:
- Dataset information (shape, feature names, class distribution)
- Data preprocessing steps
- Model architecture details
- Training progress
- Final accuracy results

## Model Architecture

### Scikit-learn Implementation (`trainer.v2.py`)
- **Architecture**: 4 inputs → 10 neurons (ReLU) → 5 neurons (ReLU) → 3 outputs
- **Solver**: Adam
- **Max Iterations**: 1000
- **Activation**: ReLU

## Requirements

See `requirements.txt` for the complete list of dependencies.

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Make sure you've activated the virtual environment and installed requirements
2. **Permission Denied**: On some systems, you might need to use `python3` instead of `python`
3. **CUDA Issues**: If you encounter GPU-related errors, the scripts will automatically fall back to CPU

### Getting Help

If you encounter any issues:
1. Ensure all dependencies are installed correctly
2. Check that you're using Python 3.7 or higher
3. Verify the virtual environment is activated
4. Try running with `python3` instead of `python`

## Results

The implementation typically achieves high accuracy (95%+) on the Iris dataset, demonstrating the effectiveness of neural networks for this classification task.
