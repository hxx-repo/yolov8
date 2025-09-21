import numpy as np
import cv2
from rknn.api import RKNN
import os
import colorsys

def _letterbox_opencv(img, new_shape=(640, 640), color=(114, 114, 114)):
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

def preprocess(img_path, input_size=(640, 640)):
    """预处理函数"""
    img_orig = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
    img_resized, scale, pad = _letterbox_opencv(img_rgb, input_size)
    img_input = np.expand_dims(img_resized, 0)
    return img_orig, img_input, scale, pad

def _apply_nms(outputs, scale, pad, conf_threshold=0.25, iou_threshold=0.45, format_type="NCHW", strides=[8, 16, 32]):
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
            class_names = get_coco_class_names()
            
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

def postprocess(outputs, scale, pad, conf_threshold=0.25, iou_threshold=0.45, format_type="NHWC", strides=[8, 16, 32]):
    """后处理函数"""
    return _apply_nms(outputs, scale, pad, conf_threshold, iou_threshold, format_type, strides)

def get_coco_class_names():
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

def get_class_color(class_id):
    """根据类别ID获取颜色"""
    hue = (class_id * 137.508) % 360
    rgb = colorsys.hsv_to_rgb(hue/360.0, 0.8, 0.9)
    bgr = (int(rgb[2]*255), int(rgb[1]*255), int(rgb[0]*255))
    return bgr

def draw_detections(img_orig, detections, output_path):
    """绘制检测结果"""
    result_img = img_orig.copy()
    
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
    
    cv2.imwrite(output_path, result_img)
    return output_path


if __name__ == '__main__':
    # Create RKNN object
    rknn = RKNN(verbose=False)

    # Pre-process config
    print('--> Config model')
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform='rk3588')
    print('done')

    # Load model
    print('--> Loading model')
    ret = rknn.load_onnx(model='../model/yolov8l.onnx')
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model
    print('--> Building model')
    ret = rknn.build(do_quantization=True, dataset='../input/dataset.txt')
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export rknn model
    print('--> Export rknn model')
    ret = rknn.export_rknn('../model/yolov8l.rknn')
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # Init runtime environment
    print('--> Init runtime environment')
    ret = rknn.init_runtime(perf_debug=True, eval_mem=True)
    if ret != 0:
        print('Init runtime environment failed!')
        exit(ret)
    print('done')

    # Preprocess
    img_orig, img_input, scale, pad = preprocess('../input/bus.jpg')

    # Inference
    print('--> Running model')
    outputs = rknn.inference(inputs=[img_input])

    # 调试信息：打印所有输出
    print(f"总共输出数量: {len(outputs)}")
    for i, output in enumerate(outputs):
        print(f"输出[{i}]形状: {output.shape}")
        print(f"输出[{i}]数据类型: {output.dtype}")
        print(f"输出[{i}]范围: [{output.min():.4f}, {output.max():.4f}]")
    
    # Postprocess
    print('--> PostProcess')
    # RKNN实际输出NCHW格式
    detections = postprocess(outputs, scale, pad, format_type="NCHW")
    
    print(f'-----检测结果 (共{len(detections)}个目标)-----')
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        confidence = det['confidence']
        cls_id = det['class_id']
        cls_name = det['class_name']
        print(f'  {cls_name}: {confidence:.3f} at ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})')
    
    # 绘制结果并保存
    result_dir = 'result'
    os.makedirs(result_dir, exist_ok=True)
    image_name = os.path.splitext(os.path.basename('../input/bus.jpg'))[0]
    output_path = os.path.join(result_dir, f"{image_name}_rknn_result.jpg")
    
    draw_detections(img_orig, detections, output_path)
    print(f'结果已保存到: {output_path}')
    print('done')

    # Accuracy analysis
    print('--> Accuracy analysis')
    ret = rknn.accuracy_analysis(inputs=['../input/bus.jpg'])
    if ret != 0:
        print('Accuracy analysis failed!')
        exit(ret)
    print('done')

    # Release
    rknn.release()