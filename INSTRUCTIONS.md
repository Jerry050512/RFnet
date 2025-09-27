# Instructions for RFNet Training and Testing

This document provides instructions on how to set up the environment and run the training and testing scripts for the RFNet model on the NEU-RSSDDS-AUG dataset.

## 1. Environment Setup

It is recommended to use a virtual environment (e.g., conda or venv) to manage dependencies.

### Using Conda:
```bash
conda create -n rfnet python=3.8
conda activate rfnet
```

## 2. Install Dependencies

Install the required Python libraries using pip:

```bash
pip install torch torchvision
pip install numpy
pip install opencv-python
pip install Pillow
pip install tensorboardX
```

**Note:** Ensure you install a version of PyTorch that is compatible with your CUDA toolkit if you plan to use a GPU.

## 3. Data Preparation

The model is configured to use the NEU-RSSDDS-AUG dataset with the following directory structure. Make sure your data is organized as follows relative to the project's root directory:

```
../datasets/
└── NEU-RSDDS-AUG/
    ├── Image_train/      # .bmp format
    ├── Depth_train/      # .tiff format
    ├── GT_train/         # .png format
    ├── Image_test/       # .bmp format
    ├── Depth_test/       # .tiff format
    └── GT_test/          # .png format (required by data loader)
```

## 4. Training

To start the training process, use the `run.py` script with the `train` argument:

```bash
python run.py train
```

- **Logs:** Training and validation logs will be saved to `/hy-tmp/output/result.log`.
- **Checkpoints:** The model checkpoint will be saved and overwritten at each save interval to `/hy-tmp/output/checkpoint.pth`.

## 5. Testing

After training, you can generate prediction maps on the test set using the `test_RFNet.py` script. This script will automatically load the trained checkpoint from `/hy-tmp/output/checkpoint.pth`.

Run the following command from the root of the project directory:

```bash
python test_RFNet.py
```

- **Predictions:** The output prediction maps will be saved as PNG files in the `/hy-tmp/output/predictions/` directory. The predictions will be resized to the original image dimensions.