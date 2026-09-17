# RoCA: Robust Contrastive Adaptation for unsupervised anomaly detection


## 1. Environments

Create a new conda environment and install required packages.

```
conda create -n my_env python=3.8.12
conda activate my_env
pip install -r requirements.txt
```
Experiments are conducted on NVIDIA GeForce RTX 5090 (32GB). Same GPU and package version are recommended. 

## 2. Prepare Datasets
You can also alter it according to your need, just remember to modify the `train_path` and `test_path` in the code. 

### MVTec AD 2 
Download the MVTec AD 2 dataset from [URL](https://www.mvtec.com/company/research/datasets/mvtec-ad-2)
Unzip the file to `/data`.
```
|--data
    |-- mvtec_ad_2
        |-- can
        |-- fabric
        |-- fruit_jelly
        |-- ....
```

### MVTec AD

Download the MVTec-AD dataset from [URL](https://www.mvtec.com/company/research/datasets/mvtec-ad).
Unzip the file to `/data`.
```
|--data
    |-- mvtec
        |-- bottle
        |-- cable
        |-- capsule
        |-- ....
```

###   Describable Textures Dataset
Refer to [DRAEM](https://github.com/VitjanZ/DRAEM), download  Describable Textures dataset from [Describable Textures dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) for anomaly synthesis. 
Unzip the file to `/data/`.
```
|--data
    |-- dtd
        |-- images
        |-- ....
```
### Foreground Mask
Download the foreground mask from [url](https://drive.google.com/drive/folders/1JgKO8ir5D3G7NAbU9yme_ErAWEwJxAqx?usp=sharing)
Unzip the file to `/data`.

## 2. Run Experiments
MVTec AD 2
```
python train_mvtec_2.py
```

mvtec
```
python train_other.py --dataset mvtec
```
