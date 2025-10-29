# DeepLabV3+ 语义分割项目

基于PyTorch实现的DeepLabV3+语义分割模型，支持多种骨干网络和数据集，包含Web界面用于图像分割演示。

## 项目特性

- ✅ 支持多种骨干网络：ResNet、Xception、DRN、MobileNet
- ✅ 支持多种数据集：PASCAL VOC、COCO、Cityscapes、自定义数据集
- ✅ 多GPU训练支持
- ✅ 实时语义分割Web界面
- ✅ 可视化分割结果
- ✅ 支持自定义数据集训练

### 模型性能

| Backbone  | train/eval os  |mIoU in val |Pretrained Model|
| :-------- | :------------: |:---------: |:--------------:|
| ResNet    | 16/16          | 78.43%     | [google drive](https://drive.google.com/open?id=1NwcwlWqA-0HqAPk3dSNNPipGMF0iS0Zu) |
| MobileNet | 16/16          | 70.81%     | [google drive](https://drive.google.com/open?id=1G9mWafUAj09P4KvGSRVzIsV_U5OqFLdt) |
| DRN       | 16/16          | 78.87%     | [google drive](https://drive.google.com/open?id=131gZN_dKEXO79NknIQazPJ-4UmRrZAfI) |

## 快速开始



| Backbone  | train/eval os  |mIoU in val |Pretrained Model|
| :-------- | :------------: |:---------: |:--------------:|
| ResNet    | 16/16          | 78.43%     | [google drive](https://drive.google.com/open?id=1NwcwlWqA-0HqAPk3dSNNPipGMF0iS0Zu) |
| MobileNet | 16/16          | 70.81%     | [google drive](https://drive.google.com/open?id=1G9mWafUAj09P4KvGSRVzIsV_U5OqFLdt) |
| DRN       | 16/16          | 78.87%     | [google drive](https://drive.google.com/open?id=131gZN_dKEXO79NknIQazPJ-4UmRrZAfI) |



### 项目介绍

这是一个基于PyTorch实现的[DeepLab-V3-Plus](https://arxiv.org/pdf/1802.02611)语义分割模型。支持Modified Aligned Xception和ResNet等骨干网络。项目包含完整的训练代码和Web界面，可用于PASCAL VOC、COCO、Cityscapes以及自定义数据集的语义分割任务。

![分割结果示例](doc/results.png)

## 安装依赖


### 环境配置

项目已在Python 3.6+环境中测试通过。推荐使用Anaconda环境：

1. 克隆项目：
    ```bash
    git clone https://github.com/jfzhang95/pytorch-deeplab-xception.git
    cd pytorch-deeplab-xception
    ```

2. 安装依赖：
    ```bash
    pip install -r requirements.txt
    ```

    **主要依赖包：**
    - PyTorch >= 1.9.0
    - torchvision >= 0.10.0
    - Flask >= 2.3.3
    - Pillow >= 8.3.0
    - OpenCV >= 4.5.0
    - NumPy >= 1.21.0

3. 安装PyTorch（如果未安装）：
    ```bash
    # 根据您的CUDA版本选择合适的命令
    pip install torch torchvision
    ```
## 模型训练

### 准备数据集

1. 配置数据集路径：
   编辑 <mcfile name="mypath.py" path="c:\Users\23896\Desktop\deeplabv3\mypath.py"></mcfile> 文件，设置您的数据集路径。

### 训练命令

查看完整的训练参数：
```bash
python train.py --help
```

主要训练参数：
- `--backbone`: 骨干网络 (resnet, xception, drn, mobilenet)
- `--dataset`: 数据集 (pascal, coco, cityscapes, canju)
- `--batch-size`: 批大小
- `--epochs`: 训练轮数
- `--lr`: 学习率
- `--gpu-ids`: GPU ID列表

### 快速开始训练

1. 使用PASCAL VOC数据集和ResNet骨干网络：
    ```bash
    bash train_voc.sh
    ```

2. 使用COCO数据集和ResNet骨干网络：
    ```bash
    bash train_coco.sh
    ```

3. 使用优化版本训练：
    ```bash
    bash train_optimized.sh
    ```

## Web界面使用

项目包含一个基于Flask的Web界面，用于实时语义分割演示：

1. 启动Web服务：
    ```bash
    python app.py
    ```

2. 打开浏览器访问：`http://localhost:5000`

3. 上传图像进行语义分割，查看分割结果和统计信息

### Web界面功能

- ✅ 图像上传和实时分割
- ✅ 三视图显示：原图、分割结果、叠加效果
- ✅ 像素统计和类别分布
- ✅ 模型信息查询
- ✅ 支持大文件上传（最大100MB）

## 项目结构

```
deepLabV3/
├── app.py                    # Flask Web应用
├── train.py                  # 训练脚本
├── train_optimized.py        # 优化训练脚本
├── requirements.txt          # 依赖包列表
├── modeling/                 # 模型定义
│   ├── deeplab.py           # DeepLab模型
│   ├── backbone/            # 骨干网络
│   └── sync_batchnorm/      # 同步批归一化
├── dataloaders/             # 数据加载器
│   ├── datasets/            # 数据集定义
│   └── custom_transforms.py # 数据增强
├── utils/                   # 工具函数
│   ├── loss.py              # 损失函数
│   ├── metrics.py           # 评估指标
│   └── lr_scheduler.py      # 学习率调度
├── templates/               # Web模板
│   └── index.html           # 主页模板
└── run/                     # 训练输出目录
```

## 自定义数据集

项目支持自定义数据集训练：

1. 在 <mcfile name="dataloaders/datasets" path="c:\Users\23896\Desktop\deeplabv3\dataloaders\datasets"></mcfile> 中添加数据集类
2. 在 <mcfile name="mypath.py" path="c:\Users\23896\Desktop\deeplabv3\mypath.py"></mcfile> 中配置数据集路径
3. 使用 <mcfile name="label_gernert.py" path="c:\Users\23896\Desktop\deeplabv3\label_gernert.py"></mcfile> 生成标签文件

## 致谢

本项目基于以下开源项目构建：

- [PyTorch-Encoding](https://github.com/zhanghang1989/PyTorch-Encoding)
- [Synchronized-BatchNorm-PyTorch](https://github.com/vacancy/Synchronized-BatchNorm-PyTorch)
- [drn](https://github.com/fyu/drn)

## 许可证

本项目基于MIT许可证开源，详见 <mcfile name="LICENSE" path="c:\Users\23896\Desktop\deeplabv3\LICENSE"></mcfile> 文件。
