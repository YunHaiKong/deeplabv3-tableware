import os
# 解决OpenMP库冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import io
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from flask import Flask, request, render_template, jsonify, send_file
import base64
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端

# 导入项目模块
from modeling.deeplab import DeepLab
from dataloaders.utils import decode_segmap
from dataloaders import custom_transforms as tr

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB限制
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# 全局变量存储模型
model = None
device = None

def load_model():
    """加载预训练模型"""
    global model, device
    
    # 检查CUDA是否可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建模型
    model = DeepLab(num_classes=5,  # canju数据集有5个类别（包括背景）
                    backbone='resnet',
                    output_stride=16,
                    sync_bn=False,
                    freeze_bn=False)
    
    # 加载预训练权重
    checkpoint_path = 'run\canju\deeplab-resnet\model_best.pth.tar'
    if os.path.exists(checkpoint_path):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
        print(f"Model loaded successfully! Best mIoU: {checkpoint.get('best_pred', 'N/A')}")
    else:
        print("Warning: No checkpoint found, using random weights")
    
    model.to(device)
    model.eval()
    return model

def compress_image(image, max_size=512, quality=70):
    """压缩图像以减少内存使用"""
    # 获取原始尺寸
    width, height = image.size
    
    # 更激进的压缩策略
    if max(width, height) > max_size:
        if width > height:
            new_width = max_size
            new_height = int(height * max_size / width)
        else:
            new_height = max_size
            new_width = int(width * max_size / height)
        
        image = image.resize((new_width, new_height), Image.LANCZOS)
    
    # 如果仍然很大，进一步压缩
    if max(image.size) > 256:
        scale = 256 / max(image.size)
        new_size = (int(image.size[0] * scale), int(image.size[1] * scale))
        image = image.resize(new_size, Image.LANCZOS)
    
    return image

def preprocess_image(image):
    """预处理输入图像"""
    # 转换为RGB（如果是RGBA）
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # 压缩图像以减少内存使用
    image = compress_image(image)
    
    # 定义预处理变换
    composed_transforms = transforms.Compose([
        tr.FixedResize(size=256),  # 调整大小
        tr.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        tr.ToTensor()
    ])
    
    # 应用变换
    sample = {'image': image, 'label': image}  # label在推理时不使用
    sample = composed_transforms(sample)
    
    # 添加batch维度
    image_tensor = sample['image'].unsqueeze(0)
    return image_tensor

def predict_segmentation(image):
    """执行语义分割预测"""
    global model, device
    
    if model is None:
        raise ValueError("Model not loaded")
    
    # 预处理图像
    input_tensor = preprocess_image(image).to(device)
    
    # 执行推理
    with torch.no_grad():
        output = model(input_tensor)
        output = F.softmax(output, dim=1)
        pred = output.data.cpu().numpy()
        pred = np.argmax(pred, axis=1)
    
    return pred[0]  # 返回第一个（也是唯一一个）预测结果

def create_visualization(original_image, prediction):
    """创建可视化结果"""
    # 解码分割图
    colored_mask = decode_segmap(prediction, dataset='canju')
    
    # 创建图像
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原始图像
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image', fontsize=14)
    axes[0].axis('off')
    
    # 分割结果
    axes[1].imshow(colored_mask)
    axes[1].set_title('Segmentation Result', fontsize=14)
    axes[1].axis('off')
    
    # 叠加结果 - 增强对比度
    original_array = np.array(original_image) / 255.0
    # 使用更强的对比度和不同的混合方式
    overlay = original_array * 0.4 + colored_mask * 0.6
    # 确保值在有效范围内
    overlay = np.clip(overlay, 0, 1)
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay Result', fontsize=14)
    axes[2].axis('off')
    
    plt.tight_layout()
    
    # 保存到内存
    img_buffer = io.BytesIO()
    plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
    img_buffer.seek(0)
    plt.close()
    
    return img_buffer

@app.route('/')
def index():
    """主页"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """处理图像上传和预测"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': '没有上传文件'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400
        
        # 检查文件大小
        file.seek(0, 2)  # 移动到文件末尾
        file_size = file.tell()
        file.seek(0)  # 重置到开头
        
        if file_size > 100 * 1024 * 1024:  # 50MB
            return jsonify({'error': '文件太大，请选择小于100MB的图片'}), 413
        
        if file:
            try:
                # 读取图像
                image = Image.open(file.stream)
                
                # 立即压缩以减少内存使用
                image = compress_image(image, max_size=256, quality=60)
                original_size = image.size
                
                # 执行预测
                prediction = predict_segmentation(image)
                
                # 调整预测结果大小以匹配压缩后的图像
                prediction_resized = Image.fromarray(prediction.astype(np.uint8))
                prediction_resized = prediction_resized.resize(original_size, Image.NEAREST)
                prediction_resized = np.array(prediction_resized)
                
                # 创建可视化
                img_buffer = create_visualization(image, prediction_resized)
                
                # 转换为base64
                img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                
                # 计算像素数和各类别统计
                total_pixels = prediction_resized.shape[0] * prediction_resized.shape[1]
                
                # 统计各类别像素数量
                unique, counts = np.unique(prediction_resized, return_counts=True)
                category_stats = {}
                for i in range(5):  # 0-4类别
                    if i in unique:
                        idx = np.where(unique == i)[0][0]
                        category_stats[f'category{i}'] = int(counts[idx])
                    else:
                        category_stats[f'category{i}'] = 0
                
                # 计算覆盖率（非背景像素占比）
                non_background_pixels = total_pixels - category_stats['category0']
                coverage_rate = (non_background_pixels / total_pixels * 100) if total_pixels > 0 else 0
                
                return jsonify({
                    'success': True,
                    'image': f'data:image/png;base64,{img_base64}',
                    'message': '分割完成！',
                    'pixels': total_pixels,
                    'category_stats': category_stats,
                    'coverage_rate': round(coverage_rate, 1)
                })
            except Exception as img_error:
                return jsonify({'error': f'图像处理失败: {str(img_error)}'}), 500
    
    except Exception as e:
        return jsonify({'error': f'处理失败: {str(e)}'}), 500

@app.route('/model_info')
def model_info():
    """获取模型信息"""
    global model, device
    
    if model is None:
        return jsonify({'error': '模型未加载'})
    
    # 计算模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return jsonify({
        'device': str(device),
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model_type': 'DeepLabV3+ with ResNet backbone',
        'num_classes': 5,
        'dataset': 'canju'
    })

if __name__ == '__main__':
    print("正在加载模型...")
    load_model()
    print("模型加载完成！")
    print("启动Flask应用...")
    app.run(debug=True, host='0.0.0.0', port=5000)