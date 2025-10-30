# License Plate Recognition System

[中文](#中文说明) | [English](#english-description)

## 中文说明

### 🚗 项目简介

这是一个基于深度学习的中国车牌识别系统，采用HyperLPR3引擎和PyQt5图形界面，支持单张图片识别和批量处理，具有多种图像预处理功能，识别准确率高，界面友好。

### ✨ 主要功能

#### 核心功能
- **单张图片识别**: 选择单张车牌图片进行实时识别
- **批量处理**: 批量识别文件夹内的所有车牌图片
- **实时预览**: 在图像上标注识别结果（车牌号+置信度）
- **结果保存**: 支持保存单张或批量导出所有处理结果

#### 图像预处理
- **原始图像**: 直接识别，无预处理
- **高斯滤波**: 降噪处理，适用于噪声图像
- **中值滤波**: 去除椒盐噪声
- **直方图均衡化**: 增强对比度，改善光照不均图像

#### 形态学处理
- **开运算**: 去除小噪点
- **闭运算**: 填充小孔洞
- **可调节核尺寸**: 支持1-5的核大小调节

#### 界面特性
- **现代化UI设计**: 美观的图形界面
- **实时进度显示**: 批量处理进度条
- **结果列表**: 显示所有处理结果，可点击查看
- **中文路径支持**: 完美支持中文文件名和路径

### 🛠️ 技术栈

- **Python 3.7+**
- **深度学习引擎**: HyperLPR3 (高精度车牌识别)
- **GUI框架**: PyQt5
- **图像处理**: OpenCV, PIL
- **字体支持**: 自定义TrueType字体

### 📁 项目结构

```
license-plate-recognition-system/
├── 数字图像.py           # 主程序文件
├── platech.ttf          # 车牌字体文件
├── 车牌照片/            # 示例车牌图片
│   ├── *.png
│   └── ...
└── README.md            # 项目说明文档
```

### 🚀 快速开始

#### 1. 安装依赖

```bash
pip install opencv-python PyQt5 Pillow hyperlpr3 numpy
```

#### 2. 运行程序

```bash
python 数字图像.py
```

#### 3. 使用方法

1. **单张识别**:
   - 点击"选择文件"按钮
   - 选择一张车牌图片
   - 查看识别结果和标注图像
   - 点击"保存结果"导出图像

2. **批量处理**:
   - 点击"批量处理"按钮
   - 选择包含车牌图片的文件夹
   - 等待处理完成
   - 在结果列表中查看所有结果
   - 点击列表项可预览具体图片
   - 点击"导出全部"保存所有结果

3. **调整参数**:
   - 在"预处理方式"下拉框选择预处理方法
   - 在"核尺寸"调节形态学处理参数
   - 重新进行识别以查看效果

### 🎨 界面预览

系统界面包含：
- **左侧**: 大图显示区域（800x500像素）
- **右侧控制面板**:
  - 操作按钮组（选择文件、批量处理、保存、导出）
  - 预处理参数设置
  - 形态学参数调节
  - 处理结果列表

### 📊 识别效果

- **识别率**: 基于HyperLPR3高精度引擎，支持多种车牌类型
- **支持的车牌类型**:
  - 蓝牌（普通小型车）
  - 黄牌（大型车辆）
  - 绿牌（新能源车）
  - 其他特殊车牌

- **标注样式**:
  - 橙色边框标记车牌位置
  - 顶部显示车牌号和置信度
  - 自动处理文本清洗

### 🔍 核心技术

#### 车牌检测与识别
- 使用HyperLPR3的高精度检测模式
- 自动定位车牌区域
- 深度学习模型识别车牌字符
- 输出置信度评分

#### 图像预处理
```python
# 高斯滤波
img = cv2.GaussianBlur(img, (5, 5), 0)

# 中值滤波
img = cv2.medianBlur(img, 5)

# 直方图均衡化
img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
```

#### 形态学处理
```python
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
```

### 🎯 应用场景

- 停车场管理系统
- 交通监控系统
- 智能安防系统
- 车辆出入管理
- 车牌识别教学演示
- 计算机视觉课程设计

### ⚙️ 系统要求

- **操作系统**: Windows / Linux / macOS
- **Python版本**: 3.7+
- **内存**: 建议4GB以上
- **摄像头**: 可选（用于实时识别扩展）

### 📝 注意事项

1. 首次运行会自动下载HyperLPR3模型文件
2. 车牌图片建议清晰度较高，光照均匀
3. 支持JPG、PNG、BMP等常见图片格式
4. 中文路径和文件名完全支持
5. 保存路径默认为桌面，可自定义

### 🔧 常见问题

**Q: 识别率不高怎么办？**
A: 尝试不同的预处理方法，调整形态学参数，或提高图片质量。

**Q: 支持哪些车牌类型？**
A: 支持中国大陆的蓝牌、黄牌、绿牌等主流车牌类型。

**Q: 可以识别模糊的车牌吗？**
A: 对于模糊图片，可以尝试使用直方图均衡化预处理。

**Q: 批量处理速度慢怎么办？**
A: 检测级别设置为HIGH保证准确率，处理大量图片需要时间，可以考虑降低检测级别。

### 🚀 未来扩展

- [ ] 实时摄像头车牌识别
- [ ] 视频流车牌跟踪
- [ ] 车牌数据库管理
- [ ] 识别历史记录
- [ ] 车牌去重和统计
- [ ] 多线程批量处理加速

### 🤝 贡献

欢迎提交Issue和Pull Request来改进这个项目！

### 📄 许可证

本项目基于HyperLPR3开源引擎，仅供学习和研究使用。

---

## English Description

### 🚗 Project Overview

A deep learning-based Chinese license plate recognition system powered by HyperLPR3 engine and PyQt5 GUI. Supports single image recognition and batch processing with multiple image preprocessing options, high accuracy, and user-friendly interface.

### ✨ Key Features

#### Core Functions
- **Single Image Recognition**: Real-time recognition of individual license plates
- **Batch Processing**: Process entire folders of license plate images
- **Real-time Preview**: Annotated results displayed on images
- **Result Export**: Save single or batch export all processed results

#### Image Preprocessing
- **Original Image**: Direct recognition without preprocessing
- **Gaussian Blur**: Noise reduction for noisy images
- **Median Filter**: Remove salt-and-pepper noise
- **Histogram Equalization**: Enhance contrast for uneven lighting

#### Morphological Processing
- **Opening**: Remove small noise points
- **Closing**: Fill small holes
- **Adjustable Kernel Size**: Support kernel sizes 1-5

#### Interface Features
- **Modern UI Design**: Beautiful graphical interface
- **Progress Display**: Real-time progress bar for batch processing
- **Result List**: Display all results with click-to-view
- **Chinese Path Support**: Full support for Chinese filenames and paths

### 🛠️ Tech Stack

- **Python 3.7+**
- **Deep Learning Engine**: HyperLPR3 (High-precision plate recognition)
- **GUI Framework**: PyQt5
- **Image Processing**: OpenCV, PIL
- **Font Support**: Custom TrueType fonts

### 🚀 Quick Start

#### 1. Install Dependencies

```bash
pip install opencv-python PyQt5 Pillow hyperlpr3 numpy
```

#### 2. Run Program

```bash
python 数字图像.py
```

#### 3. Usage

1. **Single Recognition**:
   - Click "Select File" button
   - Choose a license plate image
   - View recognition results
   - Click "Save Result" to export

2. **Batch Processing**:
   - Click "Batch Processing" button
   - Select folder containing plate images
   - Wait for processing completion
   - View all results in the list
   - Click items to preview
   - Click "Export All" to save all results

3. **Adjust Parameters**:
   - Select preprocessing method from dropdown
   - Adjust morphological kernel size
   - Re-recognize to see effects

### 📊 Recognition Performance

- **Accuracy**: Based on HyperLPR3 high-precision engine
- **Supported Plate Types**:
  - Blue plates (ordinary vehicles)
  - Yellow plates (large vehicles)
  - Green plates (new energy vehicles)
  - Other special plates

### 🎯 Use Cases

- Parking management systems
- Traffic monitoring systems
- Smart security systems
- Vehicle access control
- License plate recognition teaching demonstrations
- Computer vision coursework

### ⚙️ System Requirements

- **OS**: Windows / Linux / macOS
- **Python**: 3.7+
- **RAM**: 4GB+ recommended
- **Camera**: Optional (for real-time recognition extension)

### 📝 Notes

1. First run will automatically download HyperLPR3 model files
2. High-quality images with even lighting recommended
3. Supports JPG, PNG, BMP and other common formats
4. Full Chinese path and filename support
5. Default save location is Desktop, customizable

### 🤝 Contributing

Issues and Pull Requests are welcome!

### 📄 License

This project is based on the HyperLPR3 open-source engine and is for educational and research purposes only.
