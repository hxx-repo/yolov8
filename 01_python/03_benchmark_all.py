#!/usr/bin/env python3
"""
03. 多后端性能测试：ONNX、TensorFlow Lite、TensorRT、NCNN、MNN全面对比
第三步执行：对比所有推理后端的性能表现
运行前确保: 01_check_deps.py 和 02_convert_model.py 成功完成
"""

import argparse
import os
import time
import numpy as np
import cv2

class InferenceBackend:
    """推理后端基类"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.input_name = None
        self.output_names = []
        self.input_shape = None
        self.output_shapes = []
        self.input_dtype = None
        self.output_dtypes = []
        
    def load_model(self):
        """加载模型"""
        raise NotImplementedError
        
    def preprocess(self, image_path):
        """预处理图像"""
        raise NotImplementedError
        
    def inference(self, input_data):
        """执行推理"""
        raise NotImplementedError
        
    def postprocess(self, output_data, conf_threshold=0.25, iou_threshold=0.45, format_type="NCHW", strides=[8, 16, 32]):
        """后处理输出"""
        raise NotImplementedError
    
    def cleanup(self):
        """清理资源"""
        raise NotImplementedError
    
    def _letterbox_opencv(self, img, new_shape=(640, 640), color=(114, 114, 114)):
        """LetterBox缩放，保持宽高比 - OpenCV实现"""
        shape = img.shape[:2]  # [height, width]
        
        # 计算缩放比例
        scale = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        
        # 计算新的尺寸（未填充）
        new_unpad = (int(round(shape[1] * scale)), int(round(shape[0] * scale)))
        
        # 计算填充
        pad_w = (new_shape[1] - new_unpad[0]) / 2
        pad_h = (new_shape[0] - new_unpad[1]) / 2
        
        if shape[::-1] != new_unpad:  # 需要缩放
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        
        # 添加填充
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        
        return img, scale, (left, top)
    
    def _apply_nms(self, outputs, scale, pad, conf_threshold=0.25, iou_threshold=0.45, format_type="NCHW", strides=[8, 16, 32]):
        """YOLOv8多头输出后处理 - 支持ONNX(NCHW)和TFLite(NHWC)格式"""
        all_boxes = []
        all_scores = []
        all_class_ids = []
        
        for scale_idx, output in enumerate(outputs):
            stride = strides[scale_idx]
            
            if format_type == "NCHW":
                # ONNX格式: (1, 144, H, W) → (H, W, 144)
                batch_size, channels, height, width = output.shape
                output_reshaped = output.transpose(0, 2, 3, 1).reshape(-1, channels)  # (H*W, 144)
            elif format_type == "NHWC":
                # TFLite格式: (1, H, W, 144) → (H*W, 144)
                batch_size, height, width, channels = output.shape
                output_reshaped = output.reshape(-1, channels)
            else:
                raise ValueError(f"不支持的格式类型: {format_type}，只支持 'NCHW' 或 'NHWC'")
            
            # 分离DFL和分类: 144 = 64(DFL) + 80(Classes)
            dfl_predictions = output_reshaped[:, :64]
            class_predictions = output_reshaped[:, 64:]
            
            # 类别分数sigmoid激活
            class_scores = 1.0 / (1.0 + np.exp(-class_predictions))
            max_class_scores = np.max(class_scores, axis=1)
            class_ids = np.argmax(class_scores, axis=1)
            
            # DFL解码获得边界框
            def dfl_decode(dfl_pred, stride, anchor_point):
                """DFL解码边界框"""
                dfl_pred = dfl_pred.reshape(-1, 4, 16)  # (N, 4, 16)
                
                # Softmax每个方向的16个值
                dfl_softmax = np.exp(dfl_pred) / np.sum(np.exp(dfl_pred), axis=-1, keepdims=True)
                
                # 计算期望值 (0*p0 + 1*p1 + ... + 15*p15)
                conv_weight = np.arange(16).reshape(1, 1, 16)
                dfl_decoded = np.sum(dfl_softmax * conv_weight, axis=-1)  # (N, 4)
                
                # 转换为边界框坐标
                x1 = anchor_point[:, 0] - dfl_decoded[:, 0] * stride
                y1 = anchor_point[:, 1] - dfl_decoded[:, 1] * stride  
                x2 = anchor_point[:, 0] + dfl_decoded[:, 2] * stride
                y2 = anchor_point[:, 1] + dfl_decoded[:, 3] * stride
                
                return np.column_stack([x1, y1, x2, y2])
            
            # 生成anchor points
            anchor_x, anchor_y = np.meshgrid(np.arange(width), np.arange(height))
            anchor_points = np.column_stack([
                (anchor_x.ravel() + 0.5) * stride,
                (anchor_y.ravel() + 0.5) * stride
            ])
            
            # 解码边界框
            boxes = dfl_decode(dfl_predictions, stride, anchor_points)
            
            all_boxes.append(boxes)
            all_scores.append(max_class_scores)
            all_class_ids.append(class_ids)
        
        # 合并所有尺度
        final_boxes = np.concatenate(all_boxes, axis=0)
        final_scores = np.concatenate(all_scores, axis=0)
        final_class_ids = np.concatenate(all_class_ids, axis=0)
        
        # 置信度过滤
        valid_mask = final_scores > conf_threshold
        if not np.any(valid_mask):
            return []
        
        valid_boxes = final_boxes[valid_mask]
        valid_scores = final_scores[valid_mask]
        valid_class_ids = final_class_ids[valid_mask]
        
        # 坐标映射回原始图像
        pad_x, pad_y = pad
        valid_boxes[:, [0, 2]] = (valid_boxes[:, [0, 2]] - pad_x) / scale
        valid_boxes[:, [1, 3]] = (valid_boxes[:, [1, 3]] - pad_y) / scale
        valid_boxes = np.maximum(valid_boxes, 0)
        
        # NMS
        if len(valid_boxes) > 0:
            nms_indices = cv2.dnn.NMSBoxes(
                valid_boxes.tolist(), valid_scores.tolist(), conf_threshold, iou_threshold
            )
            
            if len(nms_indices) > 0:
                nms_indices = nms_indices.flatten()
                detections = []
                class_names = self._get_class_names()
                
                for idx in nms_indices:
                    x1, y1, x2, y2 = valid_boxes[idx]
                    confidence = valid_scores[idx]
                    class_id = valid_class_ids[idx]
                    
                    detections.append({
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': float(confidence),
                        'class_id': int(class_id),
                        'class_name': class_names.get(int(class_id), f'class_{class_id}')
                    })
                
                return detections
        
        return []
    
    def _get_class_names(self):
        """获取COCO数据集的类别名称"""
        return {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
            5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
            10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird',
            15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
            20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
            25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
            30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
            35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
            40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
            45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
            50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
            55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
            60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
            65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven',
            70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
            75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
        }

class ONNXBackend(InferenceBackend):
    """ONNX Runtime后端"""
    
    def load_model(self):
        try:
            import onnxruntime as ort
            
            print(f"加载ONNX模型: {self.model_path}")
            print("💻 使用CPU优化执行")
            
            # 仅使用CPU执行提供程序
            providers = ['CPUExecutionProvider']
            
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            
            # 获取模型信息
            self.input_details = self.session.get_inputs()
            self.output_details = self.session.get_outputs()
            
            self.input_name = self.input_details[0].name
            self.output_names = [output.name for output in self.output_details]
            self.input_shape = self.input_details[0].shape
            self.output_shapes = [output.shape for output in self.output_details]
            self.input_dtype = self.input_details[0].type
            self.output_dtypes = [output.type for output in self.output_details]
            
            print(f"✅ ONNX模型加载成功")
            print(f"   输入名称: {self.input_name}")
            print(f"   输入形状: {self.input_shape}")
            print(f"   输入数据类型: {self.input_dtype}")
            print(f"   输出数量: {len(self.output_names)}")
            for i, (name, shape, dtype) in enumerate(zip(self.output_names, self.output_shapes, self.output_dtypes)):
                print(f"   输出{i+1}: {name}, {shape}, {dtype}")
            print(f"   执行提供程序: {self.session.get_providers()}")
            return True
            
        except Exception as e:
            print(f"❌ ONNX模型加载失败: {e}")
            return False
    
    def preprocess(self, image_path):
        """ONNX预处理 - YOLOv8标准化 (CHW格式) - 使用OpenCV实现"""
        # 读取图像
        original_img = cv2.imread(str(image_path))
        if original_img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # LetterBox缩放
        processed_img, scale, pad = self._letterbox_opencv(original_img, (640, 640))
        
        # BGR -> RGB
        rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        # 归一化 [0,255] -> [0,1]
        normalized_img = rgb_img.astype(np.float32) / 255.0
        
        # HWC -> CHW -> BCHW
        input_tensor = np.transpose(normalized_img, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)
        
        # 保存变换参数
        self.scale = scale
        self.pad = pad
        
        return input_tensor
    
    def inference(self, input_data):
        """ONNX推理"""
        outputs = self.session.run(self.output_names, {self.input_name: input_data})
        return outputs
    
    def postprocess(self, outputs, conf_threshold=0.25, iou_threshold=0.45, format_type="NCHW", strides=[8, 16, 32]):
        """ONNX后处理：解析检测结果并应用NMS"""
        return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type, strides)
    
    def cleanup(self):
        """ONNX清理资源：释放会话"""
        if hasattr(self, 'session') and self.session is not None:
            self.session = None

class TFLiteBackend(InferenceBackend):
    """TensorFlow Lite后端"""
    
    def load_model(self):
        try:
            import tensorflow as tf
            
            print(f"加载TFLite模型: {self.model_path}")
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            self.input_name = self.input_details[0]['name']
            self.output_names = [output['name'] for output in self.output_details]
            self.input_shape = self.input_details[0]['shape']
            self.output_shapes = [output['shape'] for output in self.output_details]
            self.input_dtype = self.input_details[0]['dtype']
            self.output_dtypes = [output['dtype'] for output in self.output_details]
            
            print(f"✅ TFLite模型加载成功")
            print(f"   输入名称: {self.input_name}")
            print(f"   输入形状: {self.input_shape}")
            print(f"   输入数据类型: {self.input_dtype}")
            print(f"   输出数量: {len(self.output_names)}")
            for i, (name, shape, dtype) in enumerate(zip(self.output_names, self.output_shapes, self.output_dtypes)):
                print(f"   输出{i+1}: {name}, {shape}, {dtype}")
            return True
            
        except Exception as e:
            print(f"❌ TFLite模型加载失败: {e}")
            return False
    
    def preprocess(self, image_path):
        """TFLite预处理 - YOLOv8标准化 (HWC格式) - 使用OpenCV实现"""
        # 读取图像
        original_img = cv2.imread(str(image_path))
        if original_img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # LetterBox缩放
        processed_img, scale, pad = self._letterbox_opencv(original_img, (640, 640))
        
        # BGR -> RGB
        rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        # 归一化 [0,255] -> [0,1]
        normalized_img = rgb_img.astype(np.float32) / 255.0
        
        # 保持HWC格式给TFLite
        input_tensor = np.expand_dims(normalized_img, axis=0)
        
        # 保存变换参数
        self.scale = scale
        self.pad = pad
        
        return input_tensor
    
    def inference(self, input_data):
        """TFLite推理"""
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        outputs = []
        for output_detail in self.output_details:
            output = self.interpreter.get_tensor(output_detail['index'])
            outputs.append(output)
        
        return outputs
    
    def postprocess(self, outputs, conf_threshold=0.25, iou_threshold=0.45, format_type="NHWC", strides=[8, 16, 32]):
        """TFLite后处理：解析检测结果并应用NMS"""
        return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type, strides)
    
    def cleanup(self):
        """TFLite清理资源：释放解释器"""
        if hasattr(self, 'interpreter') and self.interpreter is not None:
            self.interpreter = None

class TensorRTBackend(InferenceBackend):
    """TensorRT后端"""
    
    def load_model(self):
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            print(f"加载TensorRT引擎: {self.model_path}")
            
            # 加载引擎
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            with open(self.model_path, "rb") as f:
                runtime = trt.Runtime(TRT_LOGGER)
                self.engine = runtime.deserialize_cuda_engine(f.read())
            
            if self.engine is None:
                raise RuntimeError("引擎加载失败")
            
            self.context = self.engine.create_execution_context()
            
            # YOLOv8有多个输出，获取绑定信息
            self.num_bindings = self.engine.num_io_tensors
            
            # 存储输入输出信息
            input_binding = None
            output_bindings = []
            
            for i in range(self.num_bindings):
                tensor_name = self.engine.get_tensor_name(i)
                tensor_shape = self.engine.get_tensor_shape(tensor_name)
                tensor_dtype = self.engine.get_tensor_dtype(tensor_name)
                
                if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                    input_binding = (tensor_name, tensor_shape, tensor_dtype)
                    self.input_name = tensor_name
                    self.input_shape = tensor_shape
                    self.input_dtype = tensor_dtype
                else:
                    output_bindings.append((tensor_name, tensor_shape, tensor_dtype))
                    self.output_names.append(tensor_name)
                    self.output_shapes.append(tensor_shape)
                    self.output_dtypes.append(tensor_dtype)
            
            if input_binding is None:
                raise RuntimeError("未找到输入绑定")
            if not output_bindings:
                raise RuntimeError("未找到输出绑定")
            
            self.output_bindings = output_bindings
            
            # 分配GPU内存
            input_size = int(np.prod(self.input_shape) * np.dtype(np.float32).itemsize)
            self.d_input = cuda.mem_alloc(input_size)
            
            # 为每个输出分配内存
            self.d_outputs = []
            for _, output_shape, _ in output_bindings:
                output_size = int(np.prod(output_shape) * np.dtype(np.float32).itemsize)
                d_output = cuda.mem_alloc(output_size)
                self.d_outputs.append(d_output)
            
            print(f"✅ TensorRT引擎加载成功")
            print(f"   输入名称: {self.input_name}")
            print(f"   输入形状: {self.input_shape}")
            print(f"   输入数据类型: {self.input_dtype}")
            print(f"   输出数量: {len(self.output_bindings)}")
            for i, (name, shape, dtype) in enumerate(self.output_bindings):
                print(f"   输出{i+1}: {name}, {shape}, {dtype}")
            print(f"   GPU内存: 输入{input_size//1024}KB, 输出{sum(int(np.prod(s[1])) for s in self.output_bindings)*4//1024}KB")
            return True
            
        except Exception as e:
            print(f"❌ TensorRT引擎加载失败: {e}")
            return False
    
    def preprocess(self, image_path):
        """TensorRT预处理 (CHW格式) - YOLOv8标准化"""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # LetterBox缩放
        processed_img, scale, pad = self._letterbox_opencv(img, new_shape=(640, 640))
        
        # BGR -> RGB
        rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        # 归一化 [0,255] -> [0,1]
        normalized_img = rgb_img.astype(np.float32) / 255.0
        
        # HWC -> CHW -> BCHW
        input_tensor = np.transpose(normalized_img, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)
        
        # 保存变换参数
        self.scale = scale
        self.pad = pad
        
        return input_tensor
    
    def inference(self, input_data):
        """TensorRT推理"""
        import pycuda.driver as cuda
        
        # 拷贝输入到GPU
        input_host = np.ascontiguousarray(input_data.ravel()).astype(np.float32)
        cuda.memcpy_htod(self.d_input, input_host)
        
        # 执行推理 (使用传统的binding方式)
        bindings = [int(self.d_input)] + [int(d_output) for d_output in self.d_outputs]
        self.context.execute_v2(bindings)
        
        # 拷贝输出回CPU
        outputs = []
        for i, (d_output, (_, output_shape, _)) in enumerate(zip(self.d_outputs, self.output_bindings)):
            output_host = np.empty(output_shape, dtype=np.float32)
            cuda.memcpy_dtoh(output_host, d_output)
            outputs.append(output_host)
        
        return outputs
    
    def postprocess(self, outputs, conf_threshold=0.25, iou_threshold=0.45, format_type="NCHW", strides=[8, 16, 32]):
        """TensorRT后处理：解析检测结果并应用NMS"""
        return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type, strides)
    
    def cleanup(self):
        """TensorRT清理资源：释放GPU内存"""
        try:
            if hasattr(self, 'd_input') and self.d_input is not None:
                self.d_input.free()
                self.d_input = None
            
            if hasattr(self, 'd_outputs'):
                for d_output in self.d_outputs:
                    if d_output is not None:
                        d_output.free()
                self.d_outputs = []
            
            if hasattr(self, 'context') and self.context is not None:
                # TensorRT上下文会自动管理，但显式清理更安全
                self.context = None
            
            if hasattr(self, 'engine') and self.engine is not None:
                # 引擎会自动管理，但显式清理更安全
                self.engine = None
                
        except Exception as e:
            print(f"⚠️ TensorRT资源清理警告: {e}")

class NCNNBackend(InferenceBackend):
    """NCNN后端"""
    
    def load_model(self):
        try:
            import ncnn
            
            print(f"加载NCNN模型: {self.model_path}")
            
            # 检查是否是.param文件，如果是目录则寻找.param文件
            if os.path.isdir(self.model_path):
                param_files = [f for f in os.listdir(self.model_path) if f.endswith('.param')]
                if not param_files:
                    raise FileNotFoundError(f"目录中找不到.param文件: {self.model_path}")
                param_path = os.path.join(self.model_path, param_files[0])
                bin_path = param_path.replace('.param', '.bin')
            elif self.model_path.endswith('.param'):
                param_path = self.model_path
                bin_path = self.model_path.replace('.param', '.bin')
            else:
                # 假设传入的是前缀
                param_path = self.model_path + '.param'
                bin_path = self.model_path + '.bin'
            
            # 检查文件存在性
            if not os.path.exists(param_path):
                raise FileNotFoundError(f"参数文件不存在: {param_path}")
            if not os.path.exists(bin_path):
                raise FileNotFoundError(f"权重文件不存在: {bin_path}")
            
            # 创建网络
            self.net = ncnn.Net()
            
            # 启用优化选项
            self.net.opt.use_vulkan_compute = False  # CPU模式
            self.net.opt.use_fp16_packed = True      # 启用FP16优化
            self.net.opt.use_fp16_storage = True     # 启用FP16存储
            
            # 加载模型文件
            ret_param = self.net.load_param(param_path)
            ret_model = self.net.load_model(bin_path)
            
            if ret_param != 0:
                raise RuntimeError(f"参数文件加载失败: {ret_param}")
            if ret_model != 0:
                raise RuntimeError(f"模型文件加载失败: {ret_model}")
            
            # 通过API获取：输入输出名称
            input_names = self.net.input_names()
            output_names = self.net.output_names()
            
            self.input_name = input_names[0] if input_names else "input"
            self.output_names = output_names if output_names else ["output"]
            
            # YOLOv8 NCNN模型信息 (基于转换得到的模型结构)
            self.input_shape = (1, 3, 640, 640)      # YOLOv8标准输入
            self.input_dtype = "float32"              # NCNN几乎总是float32
            
            # YOLOv8多头输出 (P3, P4, P5) - NCNN返回CHW格式，不包含batch维度
            self.output_shapes = [
                (144, 80, 80),   # P3: 80x80 = 6400 anchors
                (144, 40, 40),   # P4: 40x40 = 1600 anchors  
                (144, 20, 20)    # P5: 20x20 = 400 anchors
            ]
            self.output_dtypes = ["float32"] * 3      # NCNN几乎总是float32
            
            print(f"✅ NCNN模型加载成功")
            print(f"   输入名称: {self.input_name}")
            print(f"   输入形状: {self.input_shape}")
            print(f"   输入数据类型: {self.input_dtype}")
            print(f"   输出数量: {len(self.output_names)}")
            for i, (name, shape, dtype) in enumerate(zip(self.output_names, self.output_shapes, self.output_dtypes)):
                print(f"   输出{i+1}: {name}, {shape}, {dtype}")
            print(f"   模型文件: {os.path.basename(param_path)}, {os.path.basename(bin_path)}")
            return True
            
        except ImportError:
            print("❌ NCNN Python绑定未安装")
            print("   请运行: pip install ncnn")
            return False
        except Exception as e:
            print(f"❌ NCNN模型加载失败: {e}")
            return False
    
    def preprocess(self, image_path):
        """NCNN预处理 (CHW格式) - YOLOv8标准化"""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # LetterBox缩放
        processed_img, scale, pad = self._letterbox_opencv(img, new_shape=(640, 640))
        
        # BGR -> RGB
        rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        # 归一化 [0,255] -> [0,1] (YOLOv8标准化)
        normalized_img = rgb_img.astype(np.float32) / 255.0
        
        # HWC -> CHW (NCNN需要CHW格式)
        input_tensor = np.transpose(normalized_img, (2, 0, 1))
        
        # 保存变换参数
        self.scale = scale
        self.pad = pad
        
        return input_tensor
    
    def inference(self, input_data):
        """NCNN推理 - 使用预处理好的CHW数据"""
        try:
            import ncnn
            
            # input_data是预处理好的float32 CHW数据 [0, 1]
            # 创建ncnn.Mat，确保数据是连续的
            input_data_contiguous = np.ascontiguousarray(input_data)
            mat_in = ncnn.Mat(input_data_contiguous)
            
            # 创建提取器
            ex = self.net.create_extractor()
            ex.input(self.input_name, mat_in)
            
            # 提取多个输出（YOLOv8多头输出）
            outputs = []
            for output_name in self.output_names:
                mat_out = ncnn.Mat()
                ex.extract(output_name, mat_out)
                # 转换为 numpy 数组
                output = np.array(mat_out)
                # NCNN输出是CHW格式，需要添加batch维度变成BCHW格式以匹配其他后端
                output = np.expand_dims(output, axis=0)  # (C,H,W) -> (1,C,H,W)
                outputs.append(output)
            
            return outputs
            
        except Exception as e:
            raise RuntimeError(f"NCNN推理失败: {e}")
    
    def postprocess(self, outputs, conf_threshold=0.25, iou_threshold=0.45, format_type="NCHW", strides=[8, 16, 32]):
        """NCNN后处理：解析检测结果并应用NMS"""
        return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type, strides)
    
    def cleanup(self):
        """NCNN清理资源：释放网络"""
        if hasattr(self, 'net') and self.net is not None:
            # NCNN网络会自动管理内存
            self.net = None

class MNNBackend(InferenceBackend):
    """MNN后端"""

    def load_model(self):
        try:
            import MNN

            print(f"加载MNN模型: {self.model_path}")

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

            self.MNN = MNN
            self.interpreter = MNN.Interpreter(self.model_path)
            self.session = self.interpreter.createSession()
            def _format_dtype(dtype):
                mapping = {
                    getattr(MNN, "Halide_Type_Float", None): "float32",
                    getattr(MNN, "Halide_Type_Double", None): "float64",
                    getattr(MNN, "Halide_Type_Int", None): "int32",
                    getattr(MNN, "Halide_Type_Int64", None): "int64",
                    getattr(MNN, "Halide_Type_Uint8", None): "uint8",
                    getattr(MNN, "Halide_Type_Int8", None): "int8",
                }
                for key, name in mapping.items():
                    if key is not None and dtype is key:
                        return name
                return str(dtype)

            inputs_map = self.interpreter.getSessionInputAll(self.session)
            input_entry = next(iter(inputs_map.items()))
            self.input_name = input_entry[0]
            self.input_tensor = input_entry[1]

            self.input_shape = tuple(self.input_tensor.getShape())
            self.input_dtype = self.input_tensor.getDataType()
            self.input_dimension = self.input_tensor.getDimensionType()
            self.input_dtype_name = _format_dtype(self.input_dtype)

            self.output_tensors = []
            self.output_dimensions = []
            self.output_dtype_names = []
            outputs_map = self.interpreter.getSessionOutputAll(self.session)
            for name, tensor in outputs_map.items():
                self.output_names.append(name)
                self.output_tensors.append(tensor)
                
                self.output_shapes.append(tuple(tensor.getShape()))  
                self.output_dtypes.append(tensor.getDataType())
                self.output_dimensions.append(tensor.getDimensionType())
                self.output_dtype_names.append(_format_dtype(tensor.getDataType()))

            if self.output_shapes: # MNN 的输出 map 返回次序不固定，我们按特征图大小（shape 的最后一维）降序排列，这样输出顺序固定成 80×80、40×40、20×20
                order = sorted(
                    range(len(self.output_shapes)),
                    key=lambda idx: self.output_shapes[idx][-1] if len(self.output_shapes[idx]) >= 3 else 0,
                    reverse=True
                )
                self.output_names = [self.output_names[i] for i in order]
                self.output_tensors = [self.output_tensors[i] for i in order]
                self.output_shapes = [self.output_shapes[i] for i in order]
                self.output_dtypes = [self.output_dtypes[i] for i in order]
                self.output_dimensions = [self.output_dimensions[i] for i in order]
                self.output_dtype_names = [self.output_dtype_names[i] for i in order]

            print(f"✅ MNN模型加载成功")
            print(f"   输入名称: {self.input_name}")
            print(f"   输入形状: {self.input_shape}")
            print(f"   输入数据类型: {self.input_dtype_name}")
            print(f"   输出数量: {len(self.output_names)}")
            for idx, (name, shape, dtype_name) in enumerate(zip(self.output_names, self.output_shapes, self.output_dtype_names), start=1):
                print(f"   输出{idx}: {name}, {shape}, {dtype_name}")
            return True

        except Exception as e:
            print(f"❌ MNN模型加载失败: {e}")
            return False

    def preprocess(self, image_path):
        """MNN预处理 (CHW格式) - YOLOv8标准化"""
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # LetterBox缩放
        processed_img, scale, pad = self._letterbox_opencv(img, new_shape=(640, 640))
        
        # BGR -> RGB
        rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        # 归一化 [0,255] -> [0,1] (YOLOv8标准化)
        normalized_img = rgb_img.astype(np.float32) / 255.0
        
        # HWC -> CHW (MNN需要CHW格式)
        input_tensor = np.transpose(normalized_img, (2, 0, 1))
        input_tensor = np.expand_dims(input_tensor, axis=0)
        
        # 保存变换参数
        self.scale = scale
        self.pad = pad
        
        return input_tensor

    def inference(self, input_data):
        """MNN推理"""
        try:
            MNN = self.MNN
            input_tensor = self.input_tensor

            input_array = np.ascontiguousarray(input_data.astype(np.float32))
            tmp_input = MNN.Tensor(self.input_shape, self.input_dtype, input_array, self.input_dimension)
            input_tensor.copyFrom(tmp_input)

            self.interpreter.runSession(self.session)

            outputs = []
            for tensor, shape, dtype, dim_type in zip(
                self.output_tensors, self.output_shapes, self.output_dtypes, self.output_dimensions
            ):
                host_tensor = MNN.Tensor(shape, dtype, dim_type)
                tensor.copyToHostTensor(host_tensor)
                output_data = np.array(host_tensor.getData(), dtype=np.float32)
                outputs.append(output_data.reshape(shape))

            return outputs

        except Exception as e:
            raise RuntimeError(f"MNN推理失败: {e}")

    def postprocess(self, outputs, conf_threshold=0.25, iou_threshold=0.45, format_type="NCHW", strides=[8, 16, 32]):
        """MNN后处理：解析检测结果并应用NMS"""
        return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type, strides)

    def cleanup(self):
        """MNN清理资源"""
        if hasattr(self, 'interpreter') and self.interpreter is not None:
            self.interpreter = None
        if hasattr(self, 'session') and self.session is not None:
            self.session = None
        if hasattr(self, 'input_tensor') and self.input_tensor is not None:
            self.input_tensor = None
        if hasattr(self, 'output_tensors') and self.output_tensors is not None:
            self.output_tensors = []
        if hasattr(self, 'MNN') and self.MNN is not None:
            self.MNN = None

def get_class_color(class_id):
    """根据类别ID获取颜色"""
    import colorsys
    hue = (class_id * 137.508) % 360  # 使用黄金角分割获得均匀分布的色调
    rgb = colorsys.hsv_to_rgb(hue/360.0, 0.8, 0.9)
    bgr = (int(rgb[2]*255), int(rgb[1]*255), int(rgb[0]*255))  # BGR格式
    return bgr

def draw_detections(img_path, detections, backend_name, output_dir="result"):
    """绘制检测结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取原图
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ 无法读取图像: {img_path}")
        return None
    
    result_img = img.copy()
    
    for det in detections:
        x1, y1, x2, y2 = [int(coord) for coord in det['bbox']]
        confidence = det['confidence']
        class_name = det['class_name']
        class_id = det['class_id']
        
        # 获取类别对应的颜色
        color = get_class_color(class_id)
        
        # 绘制边界框
        cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签
        label = f"{class_name}: {confidence:.2f}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(result_img, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        # 根据背景颜色调整文字颜色
        text_color = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
        cv2.putText(result_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)
    
    # 保存结果
    image_name = os.path.splitext(os.path.basename(img_path))[0]
    # 生成文件名：保留括号内精度信息
    if '(' in backend_name and ')' in backend_name:
        base_name = backend_name.split('(')[0].strip().lower().replace(' ', '_')
        precision = backend_name.split('(')[1].replace(')', '').lower()
        clean_name = f"{base_name}_{precision}"
    else:
        clean_name = backend_name.lower().replace(' ', '_')
    output_path = os.path.join(output_dir, f"{image_name}_{clean_name}_result.jpg")
    cv2.imwrite(output_path, result_img)
    
    return output_path

def print_detections(detections, backend_name):
    """打印检测结果详情"""
    if not detections:
        print(f"   {backend_name}: 未检测到目标")
        return
    
    print(f"   {backend_name}: 检测到 {len(detections)} 个目标")
    for i, det in enumerate(detections, 1):
        x1, y1, x2, y2 = det['bbox']
        print(f"     {i}. {det['class_name']}: {det['confidence']:.3f} - [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")

def benchmark_model(backend, image_path, test_runs=20):
    """性能测试"""
    print(f"\n=== 性能测试 ===")
    print(f"测试次数: {test_runs}")
    
    # 加载模型
    if not backend.load_model():
        return None, None
    
    try:
        # 预处理图像
        print("正在预处理图像...")
        preprocess_start = time.time()
        input_data = backend.preprocess(image_path)
        preprocess_time = time.time() - preprocess_start
        
        # 性能测试
        print("正在执行性能测试...")
        inference_times = []
        postprocess_time = None
        detections = None
        
        for i in range(test_runs):
            try:
                start = time.time()
                output = backend.inference(input_data)
                inference_time = time.time() - start
                inference_times.append(inference_time)
                
                if i == 0:
                    postprocess_start = time.time()
                    detections = backend.postprocess(output)
                    postprocess_time = time.time() - postprocess_start
                    print("首次推理完成")
                    
            except Exception as e:
                print(f"推理失败 (第{i+1}次): {e}")
                return None, None
                
    finally:
        # 清理资源
        backend.cleanup()
    
    # 计算统计数据
    avg_time = np.mean(inference_times)
    min_time = np.min(inference_times)
    max_time = np.max(inference_times)
    std_time = np.std(inference_times)
    
    print(f"\n📊 性能统计:")
    print(f"   预处理耗时: {preprocess_time:.4f}秒")
    print(f"   平均推理耗时: {avg_time:.4f}秒 ({1/avg_time:.1f} FPS)")
    print(f"   最快推理耗时: {min_time:.4f}秒 ({1/min_time:.1f} FPS)")
    print(f"   最慢推理耗时: {max_time:.4f}秒 ({1/max_time:.1f} FPS)")
    print(f"   标准差: {std_time:.4f}秒")
    if postprocess_time is not None:
        print(f"   后处理耗时: {postprocess_time:.4f}秒")
    
    return avg_time, detections

def main():
    parser = argparse.ArgumentParser(description="推理性能测试工具")
    parser.add_argument("--onnx", help="ONNX模型路径")
    parser.add_argument("--tflite", help="TFLite模型路径")
    parser.add_argument("--tensorrt-fp32", help="TensorRT FP32引擎路径")
    parser.add_argument("--tensorrt-fp16", help="TensorRT FP16引擎路径") 
    parser.add_argument("--tensorrt-int8", help="TensorRT INT8引擎路径")
    parser.add_argument("--ncnn", help="NCNN模型路径 (可以是.param文件或目录)")
    parser.add_argument("--ncnn-int8", help="NCNN INT8量化模型路径 (可以是.param文件或目录)")
    parser.add_argument("--mnn", help="MNN模型路径 (.mnn)")
    parser.add_argument("--mnn-int8", help="MNN INT8量化模型路径 (.mnn)")
    parser.add_argument("--image", "-i", required=True, help="输入图像路径")
    parser.add_argument("--runs", type=int, default=20, help="测试次数 (默认: 20)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image):
        print(f"❌ 图像文件不存在: {args.image}")
        return 1
    
    print("=== 推理性能测试工具 ===")
    print(f"输入图像: {args.image}")
    
    results = {}
    all_detections = {}
    
    # 测试ONNX
    if args.onnx and os.path.exists(args.onnx):
        print(f"\n🟠 === ONNX Runtime 测试 ===")
        backend = ONNXBackend(args.onnx)
        avg_time, detections = benchmark_model(backend, args.image, args.runs)
        if avg_time is not None:
            results['ONNX'] = avg_time
            all_detections['ONNX'] = detections
    
    # 测试TFLite
    if args.tflite and os.path.exists(args.tflite):
        print(f"\n🔵 === TensorFlow Lite 测试 ===")
        backend = TFLiteBackend(args.tflite)
        avg_time, detections = benchmark_model(backend, args.image, args.runs)
        if avg_time is not None:
            results['TensorFlow Lite'] = avg_time
            all_detections['TensorFlow Lite'] = detections

    # 测试TensorRT各精度模式
    tensorrt_configs = [
        (args.tensorrt_fp32, "TensorRT (FP32)", "🔴"),
        (args.tensorrt_fp16, "TensorRT (FP16)", "🟠"), 
        (args.tensorrt_int8, "TensorRT (INT8)", "🟡")
    ]
    
    for trt_path, name, emoji in tensorrt_configs:
        if trt_path and os.path.exists(trt_path):
            print(f"\n{emoji} === {name} 测试 ===")
            backend = TensorRTBackend(trt_path)
            avg_time, detections = benchmark_model(backend, args.image, args.runs)
            if avg_time is not None:
                results[name] = avg_time
                all_detections[name] = detections
    
    # 测试NCNN各模式
    ncnn_configs = [
        (args.ncnn, "NCNN", "🟢"),
        (args.ncnn_int8, "NCNN (INT8)", "🟫")
    ]
    
    for ncnn_path, name, emoji in ncnn_configs:
        if ncnn_path and os.path.exists(ncnn_path):
            print(f"\n{emoji} === {name} 测试 ===")
            backend = NCNNBackend(ncnn_path)
            avg_time, detections = benchmark_model(backend, args.image, args.runs)
            if avg_time is not None:
                results[name] = avg_time
                all_detections[name] = detections

    # 测试MNN各模式
    mnn_configs = [
        (args.mnn, "MNN", "🟣"),
        (args.mnn_int8, "MNN (INT8)", "🟤")
    ]

    for mnn_path, name, emoji in mnn_configs:
        if mnn_path and os.path.exists(mnn_path):
            print(f"\n{emoji} === {name} 测试 ===")
            backend = MNNBackend(mnn_path)
            avg_time, detections = benchmark_model(backend, args.image, args.runs)
            if avg_time is not None:
                results[name] = avg_time
                all_detections[name] = detections
    
    # 显示对比结果
    if results:
        print(f"\n🏆 === 性能对比结果 ===")
        fastest_time = min(results.values())
        
        for backend, avg_time in sorted(results.items(), key=lambda x: x[1]):
            fps = 1 / avg_time
            if avg_time == fastest_time:
                print(f"{backend:20}: {avg_time:.4f}秒 ({fps:6.1f} FPS) 🥇 [最快]")
            else:
                speedup = avg_time / fastest_time
                print(f"{backend:20}: {avg_time:.4f}秒 ({fps:6.1f} FPS) [{speedup:.1f}x slower]")
        
        # 显示检测结果
        print(f"\n🔍 === 检测结果对比 ===")
        for backend_name, detections in all_detections.items():
            print_detections(detections, backend_name)
            # 绘制并保存可视化结果
            if detections:
                output_path = draw_detections(args.image, detections, backend_name)
                if output_path:
                    print(f"   🖼️ 可视化结果保存: {output_path}")
        
        print(f"\n📁 所有结果图片保存在: ./result/")
    else:
        print("❌ 没有成功的测试结果")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
