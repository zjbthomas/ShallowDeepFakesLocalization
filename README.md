# Shallow- and Deep-fake Image Manipulation Localization Using Vision Mamba and Guided Graph Neural Network

This is the repository for paper [Shallow- and Deep-fake Image Manipulation Localization Using Vision Mamba and Guided Graph Neural Network](https://arxiv.org/abs/2601.02566), a journal extention to [Shallow- and Deep-fake Image Manipulation Localization Using Deep Learning](https://ieeexplore.ieee.org/document/10074246).

![](./github/network.png)

## Datasets

### Deepfakes

The deepfake dataset we constructed in Section V.A of our paper can be downloaded [here](https://1drv.ms/u/c/2ca1c92474df2856/IQByRz0fIzcLRYuJ7tn_bJjAAe39oIqCt9-yxccFHHwNWwQ?e=cIYMjU).

### Shallowfakes

Shallowfake dataset used in our paper can be downloaded individually via the following links:

- [CASIAv2](https://github.com/namtpham/casia2groundtruth)
- [CASIAv1](https://github.com/namtpham/casia1groundtruth)
- [Columbia](https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/)
- [COVERAGE](https://github.com/wenbihan/coverage)
- [NIST16](https://www.nist.gov/itl/iad/mig/open-media-forensics-challenge)

### Train/Val/Test Subsets

The way (file paths) of how we split the datasets into train/val/test subsets can be downloaded [here](https://1drv.ms/u/c/2ca1c92474df2856/IQA_aiMfqaHNR6-Hx6cgQHiWAQfCxTTgp2sNnDU7kspzEb0?e=YUDqEi).

The format of each line in these files is as the following. For authentic images, `/path/to/mask.png` and `/path/to/egde.png` are set to string `None`. We use digit `0` to represent authentic images, and `1` to represent manipulated images.

```
/path/to/image.png /path/to/mask.png /path/to/egde.png 0/1
```

## Checkpoints

Our trained model can be found [here](https://1drv.ms/u/c/2ca1c92474df2856/IQCoXQLuoN-ITpSB4nd1T6llARcl80A5Xgcm1J4xxHqMpBs?e=liUM98).

## ONNX

An ONNX version of our trained model can be found [here](https://1drv.ms/u/c/2ca1c92474df2856/IQAQcgHYzwspT5J8p0xRXSqxAbme5TNOkCNlCO3HI1aCcDE?e=CGUrfh), with inference script [here](./onnx/onnx_infer.py).