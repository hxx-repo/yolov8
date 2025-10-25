#!/usr/bin/env python3
"""
02. 模型转换脚本：PyTorch -> ONNX -> TensorFlow Lite/TensorRT/NCNN
第二步执行：转换模型格式以支持不同推理后端
运行前确保: python 01_check_deps.py 成功
"""

import argparse
import os
import sys
import time
import glob
import shutil
import json
import tempfile
import subprocess
from pathlib import Path
import torch
import torch.nn as nn
from ultralytics import YOLO
from typing import Dict, Optional, Tuple

def get_calibration_images(dataset_path, max_images=100):
    """
    获取校准图像列表
    
    Args:
        dataset_path (str): 数据集路径（支持以下格式）:
                           - 单个图片文件: path/to/image.jpg
                           - 图片目录: path/to/images/
                           - 图片列表文件: path/to/imagelist.txt
        max_images (int): 最大图片数量，避免校准时间过长
    
    Returns:
        list: 图片路径列表
    """
    if not os.path.exists(dataset_path):
        print(f"❌ 错误: 校准数据集路径不存在: {dataset_path}")
        return []
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_paths = []
    
    if os.path.isfile(dataset_path):
        # 检查是否是图片列表文件
        if dataset_path.lower().endswith('.txt'):
            print(f"📝 解析图片列表文件: {dataset_path}")
            try:
                with open(dataset_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                
                for line_num, line in enumerate(lines, 1):
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue  # 跳过空行和注释行
                    
                    # 支持相对路径（相对于列表文件所在目录）
                    if not os.path.isabs(line):
                        base_dir = os.path.dirname(dataset_path)
                        line = os.path.join(base_dir, line)
                    
                    if os.path.exists(line):
                        if any(line.lower().endswith(ext) for ext in image_extensions):
                            image_paths.append(line)
                        else:
                            print(f"⚠️  跳过非图片文件 (第{line_num}行): {os.path.basename(line)}")
                    else:
                        print(f"⚠️  跳过不存在的文件 (第{line_num}行): {line}")
                        
            except Exception as e:
                print(f"❌ 错误: 无法解析图片列表文件: {e}")
                return []
                
        # 如果是单个图片文件
        elif any(dataset_path.lower().endswith(ext) for ext in image_extensions):
            image_paths = [dataset_path]
        else:
            print(f"❌ 错误: 文件不是支持的格式（图片或.txt列表）: {dataset_path}")
            return []
            
    elif os.path.isdir(dataset_path):
        # 如果是目录，扫描所有图片
        print(f"📁 扫描校准数据集目录: {dataset_path}")
        for ext in image_extensions:
            pattern = os.path.join(dataset_path, f"*{ext}")
            image_paths.extend(glob.glob(pattern))
            pattern = os.path.join(dataset_path, f"*{ext.upper()}")
            image_paths.extend(glob.glob(pattern))
        
        # 按文件名排序保证一致性
        image_paths.sort()
        
        # 限制图片数量
        if len(image_paths) > max_images:
            print(f"⚠️  发现 {len(image_paths)} 张图片，限制使用前 {max_images} 张")
            image_paths = image_paths[:max_images]
    
    if not image_paths:
        print(f"❌ 错误: 在 {dataset_path} 中未找到图片文件")
        return []
    
    print(f"📷 找到 {len(image_paths)} 张校准图片")
    if len(image_paths) <= 5:
        for path in image_paths:
            print(f"   - {os.path.basename(path)}")
    else:
        for i, path in enumerate(image_paths[:3]):
            print(f"   - {os.path.basename(path)}")
        print(f"   ... 还有 {len(image_paths) - 3} 张图片")
    
    return image_paths

class MultiHeadDetect(nn.Module):
    """多头检测层 - 替代标准的单输出检测层"""
    
    def __init__(self, original_detect):
        super().__init__()
        # 复制关键属性
        for attr in ['nc', 'nl', 'reg_max', 'no', 'stride', 'f', 'i', 'type', 'cv2', 'cv3']:
            if hasattr(original_detect, attr):
                setattr(self, attr, getattr(original_detect, attr))
        
        if hasattr(original_detect, 'dfl'):
            self.dfl = original_detect.dfl
    
    def forward(self, x):
        """前向传播 - 返回分离的P3/P4/P5输出"""
        outputs = []
        for i in range(self.nl):
            bbox_out = self.cv2[i](x[i])
            class_out = self.cv3[i](x[i])
            outputs.append(torch.cat([bbox_out, class_out], dim=1))
        return tuple(outputs)

def convert_pytorch_to_onnx(pytorch_path, onnx_path, img_size=640):
    """
    将PyTorch模型转换为ONNX格式
    
    Args:
        pytorch_path (str): PyTorch模型路径
        onnx_path (str): 输出ONNX模型路径
        img_size (int): 图像大小
    
    Returns:
        bool: 转换是否成功
    """
    print(f"=== PyTorch -> ONNX 转换 ===")
    print(f"输入文件: {pytorch_path}")
    print(f"输出文件: {onnx_path}")
    print(f"图像大小: {img_size}x{img_size}")
    
    if not os.path.exists(pytorch_path):
        print(f"❌ 错误: PyTorch文件不存在: {pytorch_path}")
        return False
    
    try:
        print("正在加载PyTorch模型...")
        start_time = time.time()
        
        # 加载YOLO模型
        model = YOLO(pytorch_path)
        
        # 设置多头检测模式
        print("🔧 配置检测头...")
        original_detect = model.model.model[-1]
        multi_head_detect = MultiHeadDetect(original_detect)
        model.model.model[-1] = multi_head_detect
        
        # 验证输出
        test_input = torch.randn(1, 3, img_size, img_size)
        with torch.no_grad():
            outputs = model.model(test_input)
        
        expected_shapes = [(1, 144, img_size//8, img_size//8), 
                         (1, 144, img_size//16, img_size//16), 
                         (1, 144, img_size//32, img_size//32)]
        
        print(f"📋 检测头输出验证:")
        for i, (output, expected) in enumerate(zip(outputs, expected_shapes)):
            match = "✅" if output.shape == expected else "❌"
            print(f"  P{i+3}: {output.shape} {match}")
        
        # 导出ONNX
        print("正在导出ONNX模型...")
        onnx_file = model.export(
            format='onnx',
            imgsz=img_size,
            opset=12,
            simplify=True,
            dynamic=False,
        )
        
        # 移动文件到指定路径
        if str(onnx_file) != onnx_path:
            shutil.move(str(onnx_file), onnx_path)
        
        convert_time = time.time() - start_time
        file_size = os.path.getsize(onnx_path) / (1024 * 1024)  # MB
        
        print(f"✅ ONNX转换成功!")
        print(f"   转换耗时: {convert_time:.2f}秒")
        print(f"   输出文件大小: {file_size:.1f}MB")
        return True
        
    except Exception as e:
        print(f"❌ ONNX转换失败: {e}")
        return False

def convert_onnx_to_tflite(onnx_path, tflite_path, calibration_dataset=None):
    """
    将ONNX模型转换为TensorFlow Lite格式
    
    Args:
        onnx_path (str): ONNX模型路径
        tflite_path (str): 输出TFLite模型路径
        calibration_dataset (str): 校准数据集路径（用于INT8量化）
    
    Returns:
        bool: 转换是否成功
    """
    print(f"\n=== ONNX -> TensorFlow Lite 转换 ===")
    print(f"输入文件: {onnx_path}")
    print(f"输出文件: {tflite_path}")
    
    if not os.path.exists(onnx_path):
        print(f"❌ 错误: ONNX文件不存在: {onnx_path}")
        return False
    
    try:
        import onnx2tf
        
        print("正在转换...")
        start_time = time.time()
        
        # 创建临时目录
        temp_dir = os.path.splitext(tflite_path)[0] + "_saved_model"
        
        # 清理可能存在的临时目录
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        
        print(f"  🐍 使用onnx2tf转换 (FP32精度)...")
        
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=temp_dir,
            copy_onnx_input_output_names_to_tflite=True,
            output_h5=False,
            output_tfv1_pb=False,
            output_dynamic_range_quantized_tflite=False,  # 不生成动态量化版本
            output_integer_quantized_tflite=False,        # 不生成INT8量化版本
            quant_type='per-channel',
            non_verbose=False,
            not_use_onnxsim=True  # 禁用onnxsim优化，避免复杂模型失败
        )
        
        print(f"  ✅ onnx2tf转换完成")
        
        # 查找TFLite文件
        tflite_files = list(Path(temp_dir).glob("*.tflite"))
        if not tflite_files:
            print("❌ 转换失败: 未找到TFLite文件")
            return False
        
        # 选择float32版本或第一个文件
        source_tflite = next(
            (f for f in tflite_files if "float32" in f.name),
            tflite_files[0]
        )
        
        # 复制到目标路径
        shutil.copy2(str(source_tflite), tflite_path)
        
        convert_time = time.time() - start_time
        file_size = os.path.getsize(tflite_path) / (1024 * 1024)  # MB
        precision = "FP32" if "float32" in source_tflite.name else "未知精度"
        
        print(f"✅ TensorFlow Lite转换成功!")
        print(f"   转换耗时: {convert_time:.2f}秒")
        print(f"   输出文件大小: {file_size:.1f}MB")
        print(f"   精度: {precision}")
        
        # 保留中间文件用于调试
        print(f"  📂 保留中间文件用于调试: {temp_dir}")
        
        return True
        
    except ImportError:
        print("❌ 错误: onnx2tf 未安装")
        print("请运行: pip install onnx2tf")
        return False
    except Exception as e:
        print(f"❌ TensorFlow Lite转换失败: {e}")
        return False

# 添加TensorRT校准器基类支持
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    class Int8TRTCalibrator(trt.IInt8EntropyCalibrator2):
        """TensorRT INT8 校准器 - 支持多张图片"""
        
        def __init__(self, calibration_dataset_path, cache_file="calibration.cache", max_images=50, img_size=640):
            trt.IInt8EntropyCalibrator2.__init__(self)
            self.calibration_dataset_path = calibration_dataset_path
            self.cache_file = cache_file
            self.batch_size = 1
            self.current_index = 0
            self.max_images = max_images
            self.img_size = img_size
            
            # 获取校准图像列表
            self.image_paths = get_calibration_images(calibration_dataset_path, max_images)
            if not self.image_paths:
                raise ValueError(f"未找到校准图像: {calibration_dataset_path}")
            
            print(f"📊 TensorRT校准将使用 {len(self.image_paths)} 张图片")
            
            # 预处理所有校准图像
            self.calibration_data_list = self._preprocess_calibration_images()
            
            # 分配GPU内存 (基于第一张图片的大小)
            if self.calibration_data_list:
                self.device_input = cuda.mem_alloc(self.calibration_data_list[0].nbytes)
            
        def _preprocess_calibration_images(self):
            """预处理多张校准图像 (CHW格式，YOLOv8标准化)"""
            print(f"📷 正在预处理 {len(self.image_paths)} 张校准图像...")
            
            calibration_data_list = []
            
            from PIL import Image
            import numpy as np
            
            for i, image_path in enumerate(self.image_paths):
                try:
                    img = Image.open(image_path).convert('RGB').resize((self.img_size, self.img_size))
                    img = np.array(img).astype(np.float32)
                    
                    # 使用YOLOv8标准化 [0, 1] 范围
                    img = img / 255.0
                    
                    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
                    img = np.expand_dims(img, axis=0)  # 添加batch维度
                    
                    calibration_data = np.ascontiguousarray(img, dtype=np.float32)
                    calibration_data_list.append(calibration_data)
                    
                    if (i + 1) % 10 == 0 or i == 0:
                        print(f"   已处理: {i + 1}/{len(self.image_paths)}")
                        
                except Exception as e:
                    print(f"⚠️  跳过损坏的图片 {image_path}: {e}")
                    continue
            
            if not calibration_data_list:
                raise ValueError("所有校准图像都无法处理")
                
            print(f"✅ 成功预处理 {len(calibration_data_list)} 张校准图像")
            return calibration_data_list
        
        def get_batch_size(self):
            return self.batch_size
        
        def get_batch(self, names):
            if self.current_index < len(self.calibration_data_list):
                # 将当前图像数据拷贝到GPU
                current_data = self.calibration_data_list[self.current_index]
                cuda.memcpy_htod(self.device_input, current_data)
                
                if (self.current_index + 1) % 10 == 0 or self.current_index == 0:
                    print(f"   校准进度: {self.current_index + 1}/{len(self.calibration_data_list)}")
                    
                self.current_index += 1
                return [int(self.device_input)]
            else:
                print(f"✅ TensorRT校准完成，共使用 {len(self.calibration_data_list)} 张图片")
                return None
        
        def read_calibration_cache(self):
            # 读取缓存文件
            if os.path.exists(self.cache_file):
                with open(self.cache_file, "rb") as f:
                    return f.read()
            return None
        
        def write_calibration_cache(self, cache):
            # 写入缓存文件
            with open(self.cache_file, "wb") as f:
                f.write(cache)
            print(f"✅ 校准缓存已保存: {self.cache_file}")

except ImportError:
    # 如果TensorRT未安装，创建虚拟类
    class Int8TRTCalibrator:
        def __init__(self, *args, **kwargs):
            pass

def convert_onnx_to_tensorrt(onnx_path, trt_path, max_workspace_size=1, precision="fp32", calibration_dataset=None, img_size=640):
    """
    将ONNX模型转换为TensorRT引擎
    
    Args:
        onnx_path (str): ONNX模型路径
        trt_path (str): 输出TensorRT引擎路径
        max_workspace_size (int): 最大工作空间大小(GB)
        precision (str): 精度模式 ("fp32", "fp16", "int8")
        calibration_dataset (str): INT8校准数据集路径（图片文件或目录）
        img_size (int): 图像大小
    
    Returns:
        bool: 转换是否成功
    """
    print(f"\n=== ONNX -> TensorRT 转换 ===")
    print(f"输入文件: {onnx_path}")
    print(f"输出文件: {trt_path}")
    print(f"工作空间: {max_workspace_size}GB")
    print(f"精度模式: {precision.upper()}")
    
    if not os.path.exists(onnx_path):
        print(f"❌ 错误: ONNX文件不存在: {onnx_path}")
        return False
    
    try:
        import tensorrt as trt
        
        print("正在创建TensorRT引擎...")
        start_time = time.time()
        
        # 创建builder和配置
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(TRT_LOGGER)
        config = builder.create_builder_config()
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        
        # 解析ONNX
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        print("正在解析ONNX模型...")
        with open(onnx_path, "rb") as model:
            if not parser.parse(model.read()):
                print("❌ ONNX解析失败:")
                for error in range(parser.num_errors):
                    print(f"  {parser.get_error(error)}")
                return False
        
        # 配置builder
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, max_workspace_size << 30)
        
        # 设置精度模式
        if precision.lower() == "fp16":
            config.set_flag(trt.BuilderFlag.FP16)
            print("✅ 启用FP16混合精度")
        elif precision.lower() == "int8":
            config.set_flag(trt.BuilderFlag.INT8)
            print("✅ 启用INT8量化")
            
            if calibration_dataset:
                # 使用提供的校准数据集
                cache_file = os.path.join(os.path.dirname(trt_path), "calibration.cache")
                try:
                    calibrator = Int8TRTCalibrator(calibration_dataset, cache_file, img_size=img_size)
                    config.int8_calibrator = calibrator
                    print(f"📊 使用校准数据集: {calibration_dataset}")
                except ValueError as e:
                    print(f"❌ 校准数据集错误: {e}")
                    return False
            else:
                print("⚠️  警告：INT8量化未提供校准数据，可能精度下降")
                return False
        else:
            print("✅ 使用FP32精度（默认）")
        
        print("正在构建TensorRT引擎（需要几分钟）...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("❌ 引擎构建失败")
            return False
        
        # 保存引擎
        with open(trt_path, "wb") as f:
            f.write(serialized_engine)
        
        convert_time = time.time() - start_time
        file_size = os.path.getsize(trt_path) / (1024 * 1024)  # MB
        
        print(f"✅ TensorRT引擎创建成功!")
        print(f"   构建耗时: {convert_time:.2f}秒")
        print(f"   引擎文件大小: {file_size:.1f}MB")
        return True
        
    except ImportError:
        print("❌ 错误: TensorRT 未安装")
        print("请运行: pip install tensorrt pycuda")
        return False
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        return False

def convert_onnx_to_ncnn(onnx_path, ncnn_param_path, ncnn_bin_path):
    """
    将ONNX模型转换为NCNN格式
    
    Args:
        onnx_path (str): ONNX模型路径
        ncnn_param_path (str): 输出NCNN参数文件路径
        ncnn_bin_path (str): 输出NCNN权重文件路径
    
    Returns:
        bool: 转换是否成功
    """
    print(f"\n=== ONNX -> NCNN 转换 ===")
    print(f"输入文件: {onnx_path}")
    print(f"参数文件: {ncnn_param_path}")
    print(f"权重文件: {ncnn_bin_path}")
    
    if not os.path.exists(onnx_path):
        print(f"❌ 错误: ONNX文件不存在: {onnx_path}")
        return False
    
    try:
        import subprocess
        
        print("正在转换... (onnx2ncnn)")
        start_time = time.time()
        
        # 执行转换
        cmd = ['onnx2ncnn', onnx_path, ncnn_param_path, ncnn_bin_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        convert_time = time.time() - start_time
        
        if result.returncode == 0:
            if os.path.exists(ncnn_param_path) and os.path.exists(ncnn_bin_path):
                param_size = os.path.getsize(ncnn_param_path) / 1024  # KB
                bin_size = os.path.getsize(ncnn_bin_path) / (1024 * 1024)  # MB
                
                print(f"✅ NCNN转换成功!")
                print(f"   转换耗时: {convert_time:.2f}秒")
                print(f"   参数文件大小: {param_size:.1f}KB")
                print(f"   权重文件大小: {bin_size:.1f}MB")
                return True
            else:
                print("❌ 转换失败: 输出文件未生成")
                return False
        else:
            print(f"❌ 转换失败:")
            if result.stderr:
                print(f"错误信息: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 转换超时")
        return False
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        return False

def quantize_ncnn_to_int8(ncnn_param_path, ncnn_bin_path, int8_param_path, int8_bin_path, calibration_dataset_path, img_size=640):
    """
    将NCNN模型量化为INT8格式
    
    Args:
        ncnn_param_path (str): NCNN参数文件路径
        ncnn_bin_path (str): NCNN权重文件路径
        int8_param_path (str): 输出INT8参数文件路径
        int8_bin_path (str): 输出INT8权重文件路径
        calibration_dataset_path (str): 校准数据集路径（图片文件或目录）
        img_size (int): 图像大小
    
    Returns:
        bool: 量化是否成功
    """
    print(f"\n=== NCNN INT8 量化 ===")
    print(f"输入参数文件: {ncnn_param_path}")
    print(f"输入权重文件: {ncnn_bin_path}")
    print(f"输出参数文件: {int8_param_path}")
    print(f"输出权重文件: {int8_bin_path}")
    print(f"校准数据集: {calibration_dataset_path}")
    print(f"图像大小: {img_size}x{img_size}")
    
    if not os.path.exists(ncnn_param_path):
        print(f"❌ 错误: NCNN参数文件不存在: {ncnn_param_path}")
        return False
    
    if not os.path.exists(ncnn_bin_path):
        print(f"❌ 错误: NCNN权重文件不存在: {ncnn_bin_path}")
        return False
        
    # 获取校准图像列表
    calibration_images = get_calibration_images(calibration_dataset_path, max_images=50)
    if not calibration_images:
        print(f"❌ 错误: 无法获取校准图像: {calibration_dataset_path}")
        return False
    
    print(f"📊 NCNN量化将使用 {len(calibration_images)} 张图片")
    
    try:
        import subprocess
        import time
        
        print("正在进行NCNN INT8量化...")
        start_time = time.time()
        
        # 1. 先优化模型
        print("🔄 步骤1: 模型优化 (ncnnoptimize)")
        opt_param_path = ncnn_param_path.replace('.param', '-opt.param')
        opt_bin_path = ncnn_bin_path.replace('.bin', '-opt.bin')
        
        cmd = ['ncnnoptimize', ncnn_param_path, ncnn_bin_path, opt_param_path, opt_bin_path, '0']
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode != 0:
            print(f"❌ 模型优化失败: {result.stderr}")
            return False
        print("✅ 模型优化完成")
        
        # 2. 生成校准表
        print("🔄 步骤2: 生成校准表 (ncnn2table)")
        table_path = ncnn_param_path.replace('.param', '.table')
        imagelist_path = os.path.join(os.path.dirname(ncnn_param_path), 'imagelist_ncnn.txt')
        
        # 创建图像列表文件（包含多张图片）
        print(f"📝 创建图像列表文件: {imagelist_path}")
        with open(imagelist_path, 'w') as f:
            for img_path in calibration_images:
                f.write(img_path + '\n')
        
        # YOLOv8使用 [0, 1] 范围的归一化，不同于MobileNetV2的 [-1, 1] 范围
        cmd = [
            'ncnn2table', opt_param_path, opt_bin_path, imagelist_path, table_path,
            'mean=[0,0,0]', 'norm=[0.003921569,0.003921569,0.003921569]',  # 1/255
            f'shape=[{img_size},{img_size},3]', 'pixel=RGB', 'thread=4', 'method=kl'
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode != 0:
            print(f"❌ 校准表生成失败: {result.stderr}")
            return False
        print("✅ 校准表生成完成")
        
        # 3. 转换INT8模型
        print("🔄 步骤3: INT8转换 (ncnn2int8)")
        cmd = ['ncnn2int8', opt_param_path, opt_bin_path, int8_param_path, int8_bin_path, table_path]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode != 0:
            print(f"❌ INT8转换失败: {result.stderr}")
            return False
        
        # 检查输出文件
        if os.path.exists(int8_param_path) and os.path.exists(int8_bin_path):
            convert_time = time.time() - start_time
            param_size = os.path.getsize(int8_param_path) / 1024  # KB
            bin_size = os.path.getsize(int8_bin_path) / (1024 * 1024)  # MB
            original_bin_size = os.path.getsize(ncnn_bin_path) / (1024 * 1024)  # MB
            compression_ratio = (1 - bin_size / original_bin_size) * 100
            
            print(f"✅ NCNN INT8量化成功!")
            print(f"   转换耗时: {convert_time:.2f}秒")
            print(f"   参数文件大小: {param_size:.1f}KB")
            print(f"   权重文件大小: {bin_size:.1f}MB")
            print(f"   压缩率: {compression_ratio:.1f}% (原始: {original_bin_size:.1f}MB)")
            
            # 清理中间文件
            for temp_file in [opt_param_path, opt_bin_path, table_path, imagelist_path]:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            
            return True
        else:
            print("❌ 量化失败: 输出文件未生成")
            return False
            
    except subprocess.TimeoutExpired:
        print("❌ 量化超时")
        return False
    except Exception as e:
        print(f"❌ 量化失败: {e}")
        return False

def convert_onnx_to_mnn(onnx_path, mnn_path):
    """
    将ONNX模型转换为MNN格式
    """
    print(f"\n=== ONNX -> MNN 转换 ===")
    print(f"输入文件: {onnx_path}")
    print(f"输出文件: {mnn_path}")

    if not os.path.exists(onnx_path):
        print(f"❌ 错误: ONNX文件不存在: {onnx_path}")
        return False

    try:
        cmd = [
            'MNNConvert',
            '-f', 'ONNX',
            '--modelFile', onnx_path,
            '--MNNModel', mnn_path,
            '--bizCode', 'MNN'
        ]
        print("正在转换... (MNNConvert)")
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        convert_time = time.time() - start_time

        if result.returncode == 0 and os.path.exists(mnn_path):
            file_size = os.path.getsize(mnn_path) / (1024 * 1024)
            print(f"✅ MNN转换成功!")
            print(f"   转换耗时: {convert_time:.2f}秒")
            print(f"   模型大小: {file_size:.1f}MB")
            return True

        print("❌ 转换失败")
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr)
        return False

    except subprocess.TimeoutExpired:
        print("❌ 转换超时")
        return False
    except FileNotFoundError:
        print("❌ 错误: 未检测到MNNConvert工具")
        return False
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        return False

def quantize_mnn_to_int8(mnn_path, int8_mnn_path, calibration_dataset_path, img_size=640):
    """
    使用quantized.out对MNN模型进行INT8量化
    """
    print(f"\n=== MNN INT8 量化 ===")
    print(f"输入模型: {mnn_path}")
    print(f"输出模型: {int8_mnn_path}")
    print(f"校准数据集: {calibration_dataset_path}")
    print(f"图像大小: {img_size}x{img_size}")

    if not os.path.exists(mnn_path):
        print(f"❌ 错误: MNN模型不存在: {mnn_path}")
        return False

    image_paths = get_calibration_images(calibration_dataset_path, max_images=100)
    if not image_paths:
        print("❌ 错误: 未找到用于MNN量化的校准图像")
        return False

    print(f"📊 MNN量化将使用 {len(image_paths)} 张图片")

    temp_dir = None
    config_path = None

    try:
        temp_dir = tempfile.mkdtemp(prefix="mnn_calib_")
        print("🔄 步骤1: 复制校准图片到临时目录")
        for idx, img_path in enumerate(image_paths):
            ext = os.path.splitext(img_path)[1].lower() or '.jpg'
            target = os.path.join(temp_dir, f"image_{idx:04d}{ext}")
            shutil.copy(img_path, target)

        config = {
            "format": "RGB",
            "mean": [0.0, 0.0, 0.0],
            "normal": [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0],
            "center_crop_h": 1.0,
            "center_crop_w": 1.0,
            "width": img_size,
            "height": img_size,
            "path": temp_dir,
            "used_sample_num": len(image_paths),
            "feature_quantize_method": "EMA",
            "weight_quantize_method": "MAX_ABS",
            "feature_clamp_value": 127,
            "weight_clamp_value": 127,
            "batch_size": min(16, len(image_paths)),
            "quant_bits": 8,
            "skip_quant_op_names": [],
            "input_type": "image",
            "debug": False
        }

        config_path = os.path.join(temp_dir, "imageInputConfig.json")
        print(f"🔄 步骤2: 生成量化配置 ({config_path})")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4)

        print("🔄 步骤3: 执行量化 (quantized.out)")
        for tool in ['quantized.out', 'MNNQuantTool']:
            cmd = [tool, mnn_path, int8_mnn_path, config_path]
            try:
                start = time.time()
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                quant_time = time.time() - start
            except FileNotFoundError:
                continue

            if result.returncode != 0:
                print("❌ 量化失败")
                if result.stdout:
                    print(result.stdout.strip())
                if result.stderr:
                    print(result.stderr.strip())
                return False

            if os.path.exists(int8_mnn_path):
                file_size = os.path.getsize(int8_mnn_path) / (1024 * 1024)
                original_size = os.path.getsize(mnn_path) / (1024 * 1024)
                compression = (1 - file_size / original_size) * 100 if original_size > 0 else 0
                print(f"✅ MNN INT8量化成功!")
                print(f"   量化耗时: {quant_time:.2f}秒")
                print(f"   模型大小: {file_size:.1f}MB (原始 {original_size:.1f}MB, 压缩 {compression:.1f}%)")
                json_path = int8_mnn_path + ".json"
                if os.path.exists(json_path):
                    os.remove(json_path)
                return True

            if result.stdout:
                print(result.stdout.strip())
            if result.stderr:
                print(result.stderr.strip())
            return False

        print("❌ 量化失败: 未找到quantized.out或MNNQuantTool")
        return False

    except subprocess.TimeoutExpired:
        print("❌ 量化超时")
        return False
    except Exception as e:
        print(f"❌ 量化失败: {e}")
        return False
    finally:
        if config_path and os.path.exists(config_path):
            os.remove(config_path)
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)

def main():
    parser = argparse.ArgumentParser(description="模型转换工具: PyTorch -> ONNX -> TensorFlow Lite/TensorRT/NCNN/MNN")
    parser.add_argument("--pytorch", "-p", required=True, help="输入PyTorch模型路径 (yolov8*.pt)")
    parser.add_argument("--onnx", action="store_true", help="生成ONNX模型")
    parser.add_argument("--tflite", "-t", action="store_true", help="生成TensorFlow Lite模型")
    parser.add_argument("--tensorrt-fp32", action="store_true", help="生成TensorRT FP32引擎")
    parser.add_argument("--tensorrt-fp16", action="store_true", help="生成TensorRT FP16引擎")
    parser.add_argument("--tensorrt-int8", action="store_true", help="生成TensorRT INT8引擎")
    parser.add_argument("--ncnn", "-n", action="store_true", help="生成NCNN模型")
    parser.add_argument("--ncnn-int8", action="store_true", help="生成NCNN INT8量化模型")
    parser.add_argument("--mnn", action="store_true", help="生成MNN模型")
    parser.add_argument("--mnn-int8", action="store_true", help="生成MNN INT8量化模型")
    parser.add_argument("--img-size", type=int, default=640, help="图像大小 (默认: 640)")
    parser.add_argument("--calibration-dataset", "-c", help="INT8量化校准数据集路径（支持：单个图片文件、图片目录、imagelist.txt文件）")
    
    args = parser.parse_args()
    
    # 生成默认输出路径
    base_name = os.path.splitext(args.pytorch)[0]
    onnx_path = f"{base_name}.onnx"
    
    # 检查INT8模式是否提供校准数据集
    if (args.tensorrt_int8 and not args.calibration_dataset) or \
       (args.ncnn_int8 and not args.calibration_dataset) or \
       (args.mnn_int8 and not args.calibration_dataset):
        print("❌ 错误: INT8量化需要校准数据集")
        print("请使用 --calibration-dataset 参数指定校准数据集路径（图片文件或目录）")
        return 1
    
    print("=== 模型转换工具 ===")
    print(f"输入: {args.pytorch}")
    if args.onnx: print(f"输出ONNX: {onnx_path}")
    if args.tflite: print(f"输出TensorFlow Lite: {base_name}.tflite")
    if args.tensorrt_fp32: print(f"输出TensorRT FP32: {base_name}_fp32.trt")
    if args.tensorrt_fp16: print(f"输出TensorRT FP16: {base_name}_fp16.trt") 
    if args.tensorrt_int8: print(f"输出TensorRT INT8: {base_name}_int8.trt")
    if args.ncnn: print(f"输出NCNN: {base_name}.param/.bin")
    if args.ncnn_int8: print(f"输出NCNN INT8: {base_name}-int8.param/.bin")
    if args.mnn: print(f"输出MNN: {base_name}.mnn")
    if args.mnn_int8: print(f"输出MNN INT8: {base_name}_int8.mnn")
    
    
    # 步骤1: PyTorch -> ONNX
    if args.tensorrt_fp32 or args.tensorrt_fp16 or args.tensorrt_int8 or args.tflite or args.ncnn or args.ncnn_int8 or args.onnx:
        print("\n🔄 步骤1: 转换 PyTorch -> ONNX")
        if convert_pytorch_to_onnx(args.pytorch, onnx_path, args.img_size):
            print(f"   ✅ ONNX: {onnx_path}")
        else:
            print(f"   ❌ ONNX 生成失败")
            return 1
    
    # 步骤2: ONNX -> TensorFlow Lite
    if args.tflite:
        print("\n🔄 步骤2: 转换 ONNX -> TensorFlow Lite")
        tflite_path = f"{base_name}.tflite"
        if convert_onnx_to_tflite(onnx_path, tflite_path, args.calibration_dataset):
            print(f"   ✅ TFLite: {tflite_path}")
        else:
            print(f"   ❌ TFLite 生成失败")
            return 1
    
    # 步骤3: ONNX -> TensorRT
    tensorrt_modes = []
    if args.tensorrt_fp32:
        tensorrt_modes.append(("fp32", f"{base_name}_fp32.trt"))
    if args.tensorrt_fp16:
        tensorrt_modes.append(("fp16", f"{base_name}_fp16.trt"))
    if args.tensorrt_int8:
        tensorrt_modes.append(("int8", f"{base_name}_int8.trt"))
    
    for precision, trt_path in tensorrt_modes:
        print(f"\n🔄 步骤3: 转换 ONNX -> TensorRT ({precision.upper()})")
        calibration_data = args.calibration_dataset if precision == "int8" else None
        if convert_onnx_to_tensorrt(onnx_path, trt_path, 1, precision, calibration_data, args.img_size):
            print(f"   ✅ TensorRT {precision.upper()}: {trt_path}")
        else:
            print(f"   ❌ TensorRT {precision.upper()} 生成失败")
            return 1
    
    # 步骤4: ONNX -> NCNN
    ncnn_param_path = None
    ncnn_bin_path = None
    
    if args.ncnn or args.ncnn_int8:
        print(f"\n🔄 步骤4: 转换 ONNX -> NCNN")
        ncnn_param_path = f"{base_name}.param"
        ncnn_bin_path = f"{base_name}.bin"
        if convert_onnx_to_ncnn(onnx_path, ncnn_param_path, ncnn_bin_path):
            print(f"   ✅ NCNN: {ncnn_param_path}, {ncnn_bin_path}")
        else:
            print(f"   ❌ NCNN 生成失败")
            return 1
    
    # 步骤5: NCNN INT8 量化
    if args.ncnn_int8:
        print(f"\n🔄 步骤5: NCNN INT8 量化")
        int8_param_path = f"{base_name}-int8.param"
        int8_bin_path = f"{base_name}-int8.bin"
        if quantize_ncnn_to_int8(ncnn_param_path, ncnn_bin_path, int8_param_path, int8_bin_path, args.calibration_dataset, args.img_size):
            print(f"   ✅ NCNN INT8: {int8_param_path}, {int8_bin_path}")
        else:
            print(f"   ❌ NCNN INT8 量化失败")
            return 1

    # 步骤6: ONNX -> MNN
    mnn_path = None
    if args.mnn or args.mnn_int8:
        print(f"\n🔄 步骤6: 转换 ONNX -> MNN")
        mnn_path = f"{base_name}.mnn"
        if convert_onnx_to_mnn(onnx_path, mnn_path):
            print(f"   ✅ MNN: {mnn_path}")
        else:
            print(f"   ❌ MNN 生成失败")
            return 1

    # 步骤7: MNN INT8 量化
    if args.mnn_int8:
        print(f"\n🔄 步骤7: MNN INT8 量化")
        int8_mnn_path = f"{base_name}_int8.mnn"
        if quantize_mnn_to_int8(mnn_path, int8_mnn_path, args.calibration_dataset, args.img_size):
            print(f"   ✅ MNN INT8: {int8_mnn_path}")
        else:
            print(f"   ❌ MNN INT8 量化失败")
            return 1
    
    # 检查是否指定了任何输出格式
    if not args.onnx and not args.tflite and not args.tensorrt_fp32 and not args.tensorrt_fp16 and not args.tensorrt_int8 and not args.ncnn and not args.ncnn_int8 and not args.mnn and not args.mnn_int8:
        print("\n❌ 错误: 请指定输出格式: --onnx, --tflite, --tensorrt-fp32, --tensorrt-fp16, --tensorrt-int8, --ncnn, --ncnn-int8, --mnn, --mnn-int8")
        return 1
    
    print("\n🎉 转换完成!")
    
    return 0

if __name__ == "__main__":
    exit(main())
