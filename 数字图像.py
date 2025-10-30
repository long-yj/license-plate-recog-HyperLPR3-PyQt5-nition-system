import sys
import os
import cv2
import numpy as np
import re
from datetime import datetime
from PIL import ImageFont, Image, ImageDraw
import hyperlpr3 as lpr3
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton,
                             QVBoxLayout, QHBoxLayout, QWidget, QFileDialog,
                             QMessageBox, QSplitter, QProgressDialog, QListWidget,
                             QGroupBox,QComboBox,QSpinBox, QListWidgetItem)
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtCore import Qt, QSize


class RecognitionCore:
    def __init__(self):
        self.lpr_catcher = lpr3.LicensePlateCatcher(detect_level=lpr3.DETECT_LEVEL_HIGH)
        self._load_font()

    def _load_font(self):
        try:
            self.font = ImageFont.truetype("platech.ttf", 28)
        except IOError:
            self.font = ImageFont.load_default()

    def _clean_plate_text(self, text):
        """清洗车牌文本，移除非中文字母数字字符"""
        # 保留中文、字母和数字
        cleaned = re.sub(r'[^a-zA-Z0-9\u4e00-\u9fa5]', '', text)
        return cleaned if len(cleaned) >= 5 else text  # 保留有效长度车牌

    def _draw_plate(self, img, box, text):
        x1, y1, x2, y2 = box
        # 绘制橙色边框
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), 3)
        # 文字背景板
        cv2.rectangle(img, (x1, y1 - 35), (x2, y1), (0, 165, 255), -1)
        # 添加文本
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        draw.text((x1 + 5, y1 - 30), text, (255, 255, 255), font=self.font)
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    def _spatial_preprocess(self, img, method=0):
        """空域变换预处理"""
        if method == 1:  # 高斯滤波
            return cv2.GaussianBlur(img, (5, 5), 0)
        elif method == 2:  # 中值滤波
            return cv2.medianBlur(img, 5)
        elif method == 3:  # 直方图均衡化
            img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
            img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
            return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
        else:  # 原始图像
            return img

    def process_image(self, img_path, method=0, kernel_size=3):
        try:
            # 支持中文路径读取
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("无法读取图像文件")

            # 空域变换预处理
            img = self._spatial_preprocess(img, method=method)

            results = self.lpr_catcher(img)
            processed_img = img.copy()

            # 形态学后处理
            processed_img = self._morphological_process(processed_img, kernel_size=(kernel_size, kernel_size))

            # 绘制车牌
            plates = []
            for code, confidence, _, box in results:
                cleaned_code = self._clean_plate_text(code)
                processed_img = self._draw_plate(processed_img, box, cleaned_code)
                plates.append(f"{cleaned_code} ({confidence:.0%})")

            return {
                "success": True,
                "original": img,
                "processed": processed_img,
                "plate": "，".join(plates) if plates else "未检测到车牌",
                "filename": os.path.basename(img_path)
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "filename": os.path.basename(img_path)
            }

    def _morphological_process(self, img, kernel_size=(3, 3)):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        return closed

class LicensePlateApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.core = RecognitionCore()
        self.current_image = None
        self.batch_results = []
        self._init_ui()
        self._connect_events()


    def _init_ui(self):
        self.setWindowTitle("车牌识别系统 v4.0")
        self.setGeometry(200, 200, 1280, 720)
        self.setStyleSheet("""
            QMainWindow { background: #F5F7FA; }
            QPushButton { 
                background: #4CAF50;
                color: white;
                padding: 10px;
                border-radius: 5px;
                min-width: 120px;
            }
            QPushButton:hover { background: #45A049; }
            QGroupBox { 
                border: 2px solid #E0E0E0;
                border-radius: 8px;
                margin-top: 15px;
                padding-top: 20px;
            }
        """)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        splitter = QSplitter(Qt.Horizontal)

        # 左侧图像显示
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.img_display = QLabel()
        self.img_display.setAlignment(Qt.AlignCenter)
        self.img_display.setMinimumSize(800, 500)
        self.img_display.setStyleSheet("border: 2px solid #E0E0E0;")
        left_layout.addWidget(self.img_display)

        # 右侧控制面板
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)


        # 操作按钮组
        control_group = QGroupBox("操作控制")
        control_layout = QVBoxLayout()
        self.btn_single = QPushButton("📁 选择文件")
        self.btn_batch = QPushButton("📂 批量处理")
        self.btn_save = QPushButton("💾 保存结果")
        self.btn_export = QPushButton("⏬ 导出全部")
        for btn in [self.btn_single, self.btn_batch, self.btn_save, self.btn_export]:
            btn.setIconSize(QSize(24, 24))
            control_layout.addWidget(btn)
        control_group.setLayout(control_layout)
        control_layout.addWidget(QLabel("预处理方式："))
        self.preprocess_combo = QComboBox()
        self.preprocess_combo.addItems(["原始图像", "高斯滤波", "中值滤波", "直方图均衡化"])
        control_layout.addWidget(self.preprocess_combo)

        # 结果列表
        result_group = QGroupBox("处理结果")
        result_layout = QVBoxLayout()
        self.result_list = QListWidget()
        self.result_list.setStyleSheet("""
            QListWidget::item { 
                border-bottom: 1px solid #EEE;
                padding: 8px;
            }
        """)
        result_layout.addWidget(self.result_list)
        result_group.setLayout(result_layout)

        right_layout.addWidget(control_group)
        right_layout.addWidget(result_group)

        # 形态学参数组
        morph_group = QGroupBox("形态学参数")
        morph_layout = QHBoxLayout()
        self.morph_size = QSpinBox()
        self.morph_size.setRange(1, 5)
        self.morph_size.setValue(3)
        morph_layout.addWidget(QLabel("核尺寸："))
        morph_layout.addWidget(self.morph_size)
        morph_group.setLayout(morph_layout)
        
        # 添加形态学参数到控制面板
        control_layout.addWidget(morph_group)
        
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        layout.addWidget(splitter)

    def _connect_events(self):
        self.btn_single.clicked.connect(self._handle_single)
        self.btn_batch.clicked.connect(self._handle_batch)
        self.btn_save.clicked.connect(self._save_result)
        self.btn_export.clicked.connect(self._export_all)
        self.result_list.itemClicked.connect(self._show_selected)

    def _handle_single(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp)"
        )
        if path:
            result = self.core.process_image(
                path, 
                method=self.preprocess_combo.currentIndex(),
                kernel_size=self.morph_size.value()
            )
            self._display_result(result)

    def _display_result(self, result):
        if result["success"]:
            self.current_image = result["processed"]
            img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
            self.img_display.setPixmap(QPixmap.fromImage(qimg).scaled(
                self.img_display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.btn_save.setEnabled(True)
        else:
            QMessageBox.critical(self, "错误",
                                 f"文件处理失败：{result['filename']}\n错误信息：{result['error']}")

    def _handle_batch(self):
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if folder:
            self._process_batch(folder)

    def _process_batch(self, folder):
        self.batch_results = []
        self.result_list.clear()

        files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.png'))]
        progress = QProgressDialog("批量处理中...", "取消", 0, len(files), self)
        progress.setWindowModality(Qt.WindowModal)

        for idx, filename in enumerate(files):
            if progress.wasCanceled():
                break
            progress.setValue(idx + 1)
            progress.setLabelText(f"正在处理：{filename} ({idx + 1}/{len(files)})")

            filepath = os.path.join(folder, filename)
            result = self.core.process_image(
                filepath,
                method=self.preprocess_combo.currentIndex(),
                kernel_size=self.morph_size.value()
            )
            self.batch_results.append(result)

            item = QListWidgetItem()
            status = result["plate"] if result["success"] else "识别失败"
            item.setText(f"{filename}\n{status}")
            item.setData(Qt.UserRole, idx)
            self.result_list.addItem(item)

            QApplication.processEvents()

        progress.close()
        self.btn_export.setEnabled(True)

    def _save_result(self):
        if self.current_image is None:
            QMessageBox.warning(self, "警告", "没有可保存的结果")
            return

        try:
            # 处理中文桌面路径
            desktop = os.path.expanduser("~/Desktop")
            if not os.path.exists(desktop):
                os.makedirs(desktop, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_name = f"车牌结果_{timestamp}.jpg"
            save_path, _ = QFileDialog.getSaveFileName(
                self, "保存结果",
                os.path.join(desktop, default_name),
                "JPEG图像 (*.jpg);;PNG图像 (*.png)"
            )

            if save_path:
                # 处理中文路径保存
                ext = os.path.splitext(save_path)[1][1:]
                save_img = cv2.cvtColor(self.current_image, cv2.COLOR_RGB2BGR)
                ret, buf = cv2.imencode(f'.{ext}', save_img)
                if ret:
                    with open(save_path, 'wb') as f:
                        buf.tofile(f)
                    QMessageBox.information(self, "保存成功",
                                            f"文件已保存至：\n{save_path}\n"
                                            f"大小：{os.path.getsize(save_path) // 1024}KB")
                else:
                    raise RuntimeError("图像编码失败")
        except Exception as e:
            QMessageBox.critical(self, "保存失败",
                                 f"错误信息：{str(e)}\n"
                                 "请检查：\n1. 路径是否合法\n2. 磁盘空间是否充足\n3. 文件权限设置")

    def _export_all(self):
        if not self.batch_results:
            QMessageBox.warning(self, "提示", "没有可导出的结果")
            return

        folder = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if folder:
            try:
                export_dir = os.path.join(folder, f"导出结果_{datetime.now().strftime('%Y%m%d%H%M%S')}")
                os.makedirs(export_dir, exist_ok=True)

                success = 0
                for result in self.batch_results:
                    if result["success"]:
                        filename = result["filename"]
                        save_path = os.path.join(export_dir, filename)
                        save_img = cv2.cvtColor(result["processed"], cv2.COLOR_RGB2BGR)
                        ext = os.path.splitext(filename)[1][1:] or 'jpg'
                        ret, buf = cv2.imencode(f'.{ext}', save_img)
                        if ret:
                            with open(save_path, 'wb') as f:
                                buf.tofile(f)
                            success += 1

                QMessageBox.information(self, "导出完成",
                                        f"成功导出 {success}/{len(self.batch_results)} 个文件\n"
                                        f"目录：{export_dir}")
            except Exception as e:
                QMessageBox.critical(self, "导出失败",
                                     f"错误信息：{str(e)}\n"
                                     "请检查导出目录权限和磁盘空间")

    def _show_selected(self, item):
        idx = item.data(Qt.UserRole)
        result = self.batch_results[idx]
        if result["success"]:
            self.current_image = result["processed"]
            img_rgb = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            qimg = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
            self.img_display.setPixmap(QPixmap.fromImage(qimg).scaled(
                self.img_display.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 10))
    window = LicensePlateApp()
    window.show()
    sys.exit(app.exec_())