#!/usr/bin/env python3
"""
YOLOv8l PyTorch Inference Script
================================
功能: PyTorch模型推理，使用自定义预处理和后处理
流程: 导入模型 → 数据预处理 → 推理模型 → 数据后处理 → 保存结果

作者: YOLOv8学习笔记  
版本: v8.2.103 Simplified
"""

import cv2
import numpy as np
import time
from pathlib import Path
import torch
from ultralytics import YOLO


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """LetterBox缩放，保持宽高比"""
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


def preprocess(img_path, img_size=640):
    """预处理图像"""
    # 读取图像
    original_img = cv2.imread(str(img_path))
    if original_img is None:
        raise ValueError(f"无法读取图像: {img_path}")
    
    # LetterBox缩放
    processed_img, scale, pad = letterbox(original_img, (img_size, img_size))
    
    # BGR -> RGB
    rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
    
    # 归一化 [0,255] -> [0,1]
    normalized_img = rgb_img.astype(np.float32) / 255.0
    
    # HWC -> CHW -> BCHW
    input_tensor = np.transpose(normalized_img, (2, 0, 1))
    input_tensor = np.expand_dims(input_tensor, axis=0)
    
    return input_tensor, original_img, scale, pad


def postprocess(outputs, scale, pad, conf_threshold=0.25, iou_threshold=0.45):
    """后处理推理结果"""
    # YOLOv8输出格式: [batch, 84, 8400]
    predictions = outputs[0] if isinstance(outputs, list) else outputs
    predictions = predictions[0]  # [84, 8400]
    predictions = predictions.T  # [8400, 84] 转置到 (anchors, classes+4)
    
    # 分离box和类别预测
    boxes = predictions[:, :4]  # [8400, 4] - (cx, cy, w, h) 
    class_scores = predictions[:, 4:]  # [8400, 80] - 80个类别分数
    
    # 找到每行的最大置信度和对应类别
    max_scores = np.max(class_scores, axis=1)  # [8400]
    class_ids = np.argmax(class_scores, axis=1)  # [8400] 
    
    # 置信度过滤
    valid_mask = max_scores > conf_threshold
    if not np.any(valid_mask):
        return []
        
    # 过滤后的有效检测
    valid_boxes = boxes[valid_mask]  # [N, 4]
    valid_scores = max_scores[valid_mask]  # [N]
    valid_classes = class_ids[valid_mask]  # [N]
    
    # 坐标转换: (cx, cy, w, h) -> (x1, y1, x2, y2)
    x_center, y_center, w, h = valid_boxes.T
    x1 = x_center - w / 2
    y1 = y_center - h / 2  
    x2 = x_center + w / 2
    y2 = y_center + h / 2
    xyxy_boxes = np.stack([x1, y1, x2, y2], axis=1)
    
    # 坐标映射回原图
    xyxy_boxes[:, [0, 2]] = (xyxy_boxes[:, [0, 2]] - pad[0]) / scale  # x坐标
    xyxy_boxes[:, [1, 3]] = (xyxy_boxes[:, [1, 3]] - pad[1]) / scale  # y坐标
    xyxy_boxes = np.maximum(xyxy_boxes, 0)
    
    # NMS
    keep_indices = []
    if len(xyxy_boxes) > 0:
        nms_indices = cv2.dnn.NMSBoxes(
            xyxy_boxes.tolist(),
            valid_scores.tolist(), 
            conf_threshold,
            iou_threshold
        )
        if len(nms_indices) > 0:
            keep_indices = nms_indices.flatten()
    
    # 构建最终检测结果
    detections = []
    # COCO完整类别名称
    class_names = {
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
    
    for i in keep_indices:
        x1, y1, x2, y2 = xyxy_boxes[i]
        confidence = valid_scores[i]
        class_id = valid_classes[i]
        
        detections.append({
            'bbox': [float(x1), float(y1), float(x2), float(y2)],
            'confidence': float(confidence),
            'class_id': int(class_id),
            'class_name': class_names.get(int(class_id), f'class_{class_id}')
        })
    
    return detections


def get_class_color(class_id):
    """根据类别ID获取颜色"""
    # 使用HSV颜色空间生成不同颜色
    import colorsys
    hue = (class_id * 137.508) % 360  # 使用黄金角分割获得均匀分布的色调
    rgb = colorsys.hsv_to_rgb(hue/360.0, 0.8, 0.9)
    bgr = (int(rgb[2]*255), int(rgb[1]*255), int(rgb[0]*255))  # BGR格式
    return bgr


def draw_detections(img, detections, save_path):
    """绘制检测结果"""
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
    
    cv2.imwrite(str(save_path), result_img)
    return result_img


def main():
    """主函数"""
    print("🎯 YOLOv8l PyTorch推理工具")
    
    # 1. 导入模型
    model = YOLO("../model/yolov8l.pt")
    print("✅ 模型加载成功")
    
    # 测试图像
    test_images = [
        "../input/bus.jpg",
        "../input/zidane.jpg"
    ]
    
    # 输出目录
    output_dir = Path("result")
    output_dir.mkdir(exist_ok=True)
    
    print("📸 开始推理测试")
    print("=" * 50)
    
    for img_path in test_images:
        if not Path(img_path).exists():
            print(f"❌ 图像不存在: {img_path}")
            continue
            
        print(f"\n🖼️ 测试图像: {img_path}")
        img_name = Path(img_path).stem
        
        # 2. 数据预处理
        input_tensor, original_img, scale, pad = preprocess(img_path)
        
        # 转换为torch tensor
        input_torch = torch.from_numpy(input_tensor)
        
        # 3. 推理模型
        start_time = time.time()
        with torch.no_grad():
            outputs = model.model(input_torch)  # 调用底层模型
        inference_time = (time.time() - start_time) * 1000
        
        # 转换为numpy用于后处理
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        outputs_np = outputs.cpu().numpy()
        
        # 4. 数据后处理
        detections = postprocess(outputs_np, scale, pad)
        
        # 5. 保存结果
        save_path = output_dir / f"{img_name}_pytorch_result.jpg"
        draw_detections(original_img, detections, save_path)
        
        print(f"  ✅ 推理成功，检测到 {len(detections)} 个目标")
        print(f"  ⏱️ 推理耗时: {inference_time:.2f}ms")
        print(f"  💾 结果已保存: {save_path}")
    
    print(f"\n🎉 PyTorch推理完成!")


if __name__ == "__main__":
    main()