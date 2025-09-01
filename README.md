# About project

This project was prepared for Master Thesis in 2024/2025.<br>
The scope of this project includes the implementation of three neural networks architectures: Attention UNet,<br> 
custom TransUNet and Swin-UNet which were compared in terms of accuracy and efficiency.<br>
The aim was to determine whether transformer-based architectures are capable of outperforming traditional<br> 
convolution-based methods in segmentation task. Moreover, models were implemented in both 2D and 3D versions<br>
to verify segmentation accuracy on two-dimensional and three-dimensional data.<br>

### Data
For the purpose of training and testing the models, the BraTS 2020 Challenge dataset was utilized (https://www.kaggle.com/datasets/awsaf49/brats2020-training-data).<br>
Database includes 369 volumes representing MRI images of brains. Every volume consist of 155 slices with dimensions 255 x 255 px.<br>
Each slice consist of four images from various MRI modes:
- T1-weighted
- T1-weighted with contrast enhancing
- T2-weighted
- FLAIR

For each image, three binary masks were provided, each representing a single brain region affected by the tumor.
The task of the models is to perform segmentation of regions belonging to four classes:
- ET (enhanced tumor)
- ED (edema)
- NCR/NET (necrotic/non-enhancing tumor core)
- Background

<br>

### Repository

Repository includes:
- tools fo visualization of original data (images)
- model implementation
- data transformation (preparation)
- functions for training
- functions for testing
- tools for results analysis


# Instruction of usage

#### Repository pip packages in the requirements.txt
```
pip freeze > requirements.txt
```

#### Base UI
```
python3 main.py --help
```

#### (Optional) Before running (using venv)
```
python3 --version
python3 -m venv .venv
source .venv/bin/activate
which python<br>
pip install -r requirements.txt
```

#### (Optional) Execute program from Terminal (using venv)
```
export PYTHONPATH=/Users/ola/Master_Thesis/BraTS_2020_Unet/.venv
python3 src/main.py
python3 -m src.main
```
