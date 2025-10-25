#include "yolo_inference.hpp"
#ifdef ENABLE_TFLITE
#include "tflite_backend.hpp"
#endif
#ifdef ENABLE_ONNXRUNTIME
#include "onnx_backend.hpp"
#endif
#ifdef ENABLE_TENSORRT
#include "tensorrt_backend.hpp"
#endif
#ifdef ENABLE_NCNN
#include "ncnn_backend.hpp"
#endif
#ifdef ENABLE_MNN
#include "mnn_backend.hpp"
#endif
#include <iostream>
#include <chrono>
#include <numeric>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cfloat>
#include <opencv2/dnn.hpp>

namespace yolov8_inference {

// 工厂方法实现 - 完全对齐mobilenetv2的BackendFactory
std::unique_ptr<InferenceBackend> BackendFactory::CreateBackend(BackendType backend_type, const std::string& model_path) {
    switch (backend_type) {
        case BackendType::TFLITE:
#ifdef ENABLE_TFLITE
            return std::make_unique<TFLiteBackend>(model_path);
#else
            std::cerr << "TensorFlow Lite支持未编译进此版本" << std::endl;
            return nullptr;
#endif
            
        case BackendType::ONNX_RUNTIME:
#ifdef ENABLE_ONNXRUNTIME
            return std::make_unique<ONNXBackend>(model_path);
#else
            std::cerr << "ONNX Runtime支持未编译进此版本" << std::endl;
            return nullptr;
#endif
            
        case BackendType::TENSORRT_FP32:
        case BackendType::TENSORRT_FP16:
        case BackendType::TENSORRT_INT8:
#ifdef ENABLE_TENSORRT
            return std::make_unique<TensorRTBackend>(model_path);
#else
            std::cerr << "TensorRT支持未编译进此版本" << std::endl;
            return nullptr;
#endif
            
        case BackendType::NCNN:
        case BackendType::NCNN_INT8_QUANT:
#ifdef ENABLE_NCNN
            return std::make_unique<NCNNBackend>(model_path);
#else
            std::cerr << "NCNN支持未编译进此版本" << std::endl;
            return nullptr;
#endif
        
        case BackendType::MNN:
        case BackendType::MNN_INT8:
#ifdef ENABLE_MNN
            return std::make_unique<MNNBackend>(model_path);
#else
            std::cerr << "MNN支持未编译进此版本" << std::endl;
            return nullptr;
#endif
            
        default:
            std::cerr << "未知的后端类型" << std::endl;
            return nullptr;
    }
}

std::string BackendFactory::BackendTypeToString(BackendType backend_type) {
    switch (backend_type) {
        case BackendType::TFLITE:           return "TensorFlow Lite";
        case BackendType::ONNX_RUNTIME:     return "ONNX Runtime";
        case BackendType::TENSORRT_FP32:    return "TensorRT (FP32)";
        case BackendType::TENSORRT_FP16:    return "TensorRT (FP16)";
        case BackendType::TENSORRT_INT8:    return "TensorRT (INT8)";
        case BackendType::NCNN:             return "NCNN";
        case BackendType::NCNN_INT8_QUANT:  return "NCNN (INT8)";
        case BackendType::MNN:              return "MNN";
        case BackendType::MNN_INT8:         return "MNN (INT8)";
        default:                            return "未知后端";
    }
}

// 对齐Python的_letterbox_opencv方法
std::tuple<cv::Mat, float, std::pair<int, int>> InferenceBackend::_letterbox_opencv(const cv::Mat& img, 
                                                                                   std::pair<int, int> new_shape,
                                                                                   cv::Scalar color) {
    // 完全对齐Python实现
    cv::Size shape = img.size();  // [width, height] in OpenCV
    int height = shape.height, width = shape.width;
    
    // 计算缩放比例
    float scale = std::min(static_cast<float>(new_shape.first) / height, 
                          static_cast<float>(new_shape.second) / width);
    
    // 计算新的尺寸（未填充）
    int new_unpad_width = static_cast<int>(std::round(width * scale));
    int new_unpad_height = static_cast<int>(std::round(height * scale));
    
    // 计算填充
    float pad_w = (new_shape.second - new_unpad_width) / 2.0f;
    float pad_h = (new_shape.first - new_unpad_height) / 2.0f;
    
    cv::Mat img_resized = img.clone();
    
    // 需要缩放
    if (height != new_unpad_height || width != new_unpad_width) {
        cv::resize(img, img_resized, cv::Size(new_unpad_width, new_unpad_height), 0, 0, cv::INTER_LINEAR);
    }
    
    // 添加填充 - 对齐Python的计算方式
    int top = static_cast<int>(std::round(pad_h - 0.1));
    int bottom = static_cast<int>(std::round(pad_h + 0.1));
    int left = static_cast<int>(std::round(pad_w - 0.1));
    int right = static_cast<int>(std::round(pad_w + 0.1));
    
    cv::Mat img_padded;
    cv::copyMakeBorder(img_resized, img_padded, top, bottom, left, right, cv::BORDER_CONSTANT, color);
    
    return std::make_tuple(img_padded, scale, std::make_pair(left, top));
}

// 对齐Python的_get_class_names方法
std::map<int, std::string> InferenceBackend::_get_class_names() {
    // 完全对齐Python的COCO类别定义
    return {
        {0, "person"}, {1, "bicycle"}, {2, "car"}, {3, "motorcycle"}, {4, "airplane"},
        {5, "bus"}, {6, "train"}, {7, "truck"}, {8, "boat"}, {9, "traffic light"},
        {10, "fire hydrant"}, {11, "stop sign"}, {12, "parking meter"}, {13, "bench"}, {14, "bird"},
        {15, "cat"}, {16, "dog"}, {17, "horse"}, {18, "sheep"}, {19, "cow"},
        {20, "elephant"}, {21, "bear"}, {22, "zebra"}, {23, "giraffe"}, {24, "backpack"},
        {25, "umbrella"}, {26, "handbag"}, {27, "tie"}, {28, "suitcase"}, {29, "frisbee"},
        {30, "skis"}, {31, "snowboard"}, {32, "sports ball"}, {33, "kite"}, {34, "baseball bat"},
        {35, "baseball glove"}, {36, "skateboard"}, {37, "surfboard"}, {38, "tennis racket"}, {39, "bottle"},
        {40, "wine glass"}, {41, "cup"}, {42, "fork"}, {43, "knife"}, {44, "spoon"},
        {45, "bowl"}, {46, "banana"}, {47, "apple"}, {48, "sandwich"}, {49, "orange"},
        {50, "broccoli"}, {51, "carrot"}, {52, "hot dog"}, {53, "pizza"}, {54, "donut"},
        {55, "cake"}, {56, "chair"}, {57, "couch"}, {58, "potted plant"}, {59, "bed"},
        {60, "dining table"}, {61, "toilet"}, {62, "tv"}, {63, "laptop"}, {64, "mouse"},
        {65, "remote"}, {66, "keyboard"}, {67, "cell phone"}, {68, "microwave"}, {69, "oven"},
        {70, "toaster"}, {71, "sink"}, {72, "refrigerator"}, {73, "book"}, {74, "clock"},
        {75, "vase"}, {76, "scissors"}, {77, "teddy bear"}, {78, "hair drier"}, {79, "toothbrush"}
    };
}

// 对齐Python的_apply_nms方法 - 完全复制Python逻辑
std::vector<Detection> InferenceBackend::_apply_nms(const std::vector<std::vector<float>>& outputs, 
                                                   float scale, 
                                                   std::pair<int, int> pad,
                                                   float conf_threshold, 
                                                   float iou_threshold,
                                                   std::string format_type,
                                                   std::vector<int> strides) {
    std::vector<std::vector<float>> all_boxes;
    std::vector<float> all_scores;
    std::vector<int> all_class_ids;
    std::map<int, std::string> class_names = _get_class_names();
    
    for (size_t scale_idx = 0; scale_idx < outputs.size(); ++scale_idx) {
        int stride = strides[scale_idx];
        const std::vector<float>& output = outputs[scale_idx];
        
        // 根据format_type处理不同格式的输出 - 完全对齐Python逻辑
        std::vector<float> output_reshaped;
        int height, width, num_anchors;
        
        if (format_type == "NCHW") {
            // ONNX/TensorRT/NCNN格式: (1, 144, H, W) → (H*W, 144)
            // 根据stride推断特征图尺寸
            if (stride == 8) { height = width = 80; }
            else if (stride == 16) { height = width = 40; }
            else if (stride == 32) { height = width = 20; }
            else { throw std::runtime_error("不支持的stride: " + std::to_string(stride)); }
            
            // 验证输出大小是否匹配：应该是 1 * 144 * H * W
            size_t expected_size = 1 * 144 * height * width;
            if (output.size() != expected_size) {
                throw std::runtime_error("NCHW输出大小不匹配，期望: " + std::to_string(expected_size) + 
                                       "，实际: " + std::to_string(output.size()));
            }
            
            // 转置: (1, 144, H, W) → (H*W, 144) - 对齐Python的transpose操作
            output_reshaped.reserve(height * width * 144);
            for (int h = 0; h < height; ++h) {
                for (int w = 0; w < width; ++w) {
                    for (int c = 0; c < 144; ++c) {
                        // NCHW索引: [batch=0][channel=c][height=h][width=w]
                        int nchw_idx = c * height * width + h * width + w;
                        output_reshaped.push_back(output[nchw_idx]);
                    }
                }
            }
            num_anchors = height * width;
            
        } else if (format_type == "NHWC") {
            // TFLite格式: (1, H, W, 144) → (H*W, 144) - 完全对齐Python的reshape逻辑
            if (output.size() % 144 != 0) {
                throw std::runtime_error("NHWC输出大小不是144的倍数，实际: " + std::to_string(output.size()));
            }
            
            size_t hw_size = output.size() / 144;  // H * W
            // 根据stride推断特征图尺寸 - 和NCHW保持一致的逻辑
            if (stride == 8) { height = width = 80; }
            else if (stride == 16) { height = width = 40; }
            else if (stride == 32) { height = width = 20; }
            else { throw std::runtime_error("不支持的stride: " + std::to_string(stride)); }
            
            // 验证输出大小是否匹配：应该是 1 * H * W * 144
            size_t expected_size = 1 * height * width * 144;
            if (output.size() != expected_size) {
                throw std::runtime_error("NHWC输出大小不匹配，期望: " + std::to_string(expected_size) + 
                                       "，实际: " + std::to_string(output.size()));
            }
            
            
            // TFLite格式: (1, H, W, 144) - 直接使用，不需要重新排列
            // Python的reshape(-1, 144)在TFLite的内存布局下就是直接拉平
            output_reshaped = output;
            num_anchors = height * width;
            
        } else {
            throw std::runtime_error("不支持的格式类型: " + format_type + "，只支持 'NCHW' 或 'NHWC'");
        }
        
        std::vector<std::vector<float>> dfl_predictions(num_anchors, std::vector<float>(64));
        std::vector<std::vector<float>> class_predictions(num_anchors, std::vector<float>(80));
        
        // 分离DFL和分类: 144 = 64(DFL) + 80(Classes) - 使用重新排列后的数据
        for (int i = 0; i < num_anchors; ++i) {
            for (int j = 0; j < 64; ++j) {
                dfl_predictions[i][j] = output_reshaped[i * 144 + j];
            }
            for (int j = 0; j < 80; ++j) {
                class_predictions[i][j] = output_reshaped[i * 144 + 64 + j];
            }
        }
        
        // 类别分数sigmoid激活
        std::vector<float> max_class_scores(num_anchors);
        std::vector<int> class_ids(num_anchors);
        
        for (int i = 0; i < num_anchors; ++i) {
            float max_score = -FLT_MAX;
            int max_id = 0;
            
            for (int j = 0; j < 80; ++j) {
                float score = 1.0f / (1.0f + std::exp(-class_predictions[i][j])); // sigmoid
                if (score > max_score) {
                    max_score = score;
                    max_id = j;
                }
            }
            
            max_class_scores[i] = max_score;
            class_ids[i] = max_id;
        }
        
        // DFL解码获得边界框 - 对齐Python的dfl_decode函数
        auto dfl_decode = [](const std::vector<std::vector<float>>& dfl_pred, int stride, 
                            const std::vector<std::pair<float, float>>& anchor_points) {
            std::vector<std::vector<float>> boxes;
            
            for (size_t i = 0; i < dfl_pred.size(); ++i) {
                // dfl_pred[i] is (64,) reshape to (4, 16)
                std::vector<std::vector<float>> reshaped(4, std::vector<float>(16));
                for (int j = 0; j < 4; ++j) {
                    for (int k = 0; k < 16; ++k) {
                        reshaped[j][k] = dfl_pred[i][j * 16 + k];
                    }
                }
                
                // Softmax每个方向的16个值
                std::vector<float> dfl_decoded(4);
                for (int j = 0; j < 4; ++j) {
                    // Softmax
                    float sum_exp = 0.0f;
                    std::vector<float> exp_vals(16);
                    for (int k = 0; k < 16; ++k) {
                        exp_vals[k] = std::exp(reshaped[j][k]);
                        sum_exp += exp_vals[k];
                    }
                    
                    // 计算期望值 (0*p0 + 1*p1 + ... + 15*p15)
                    float expected = 0.0f;
                    for (int k = 0; k < 16; ++k) {
                        expected += k * (exp_vals[k] / sum_exp);
                    }
                    dfl_decoded[j] = expected;
                }
                
                // 转换为边界框坐标
                float anchor_x = anchor_points[i].first;
                float anchor_y = anchor_points[i].second;
                
                float x1 = anchor_x - dfl_decoded[0] * stride;
                float y1 = anchor_y - dfl_decoded[1] * stride;
                float x2 = anchor_x + dfl_decoded[2] * stride;
                float y2 = anchor_y + dfl_decoded[3] * stride;
                
                boxes.push_back({x1, y1, x2, y2});
            }
            
            return boxes;
        };
        
        // 生成anchor points - 使用上面计算得到的height和width
        
        std::vector<std::pair<float, float>> anchor_points;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                anchor_points.push_back({
                    (x + 0.5f) * stride,
                    (y + 0.5f) * stride
                });
            }
        }
        
        // 解码边界框
        std::vector<std::vector<float>> boxes = dfl_decode(dfl_predictions, stride, anchor_points);
        
        // 添加到总集合
        all_boxes.insert(all_boxes.end(), boxes.begin(), boxes.end());
        all_scores.insert(all_scores.end(), max_class_scores.begin(), max_class_scores.end());
        all_class_ids.insert(all_class_ids.end(), class_ids.begin(), class_ids.end());
    }
    
    // 置信度过滤
    std::vector<std::vector<float>> valid_boxes;
    std::vector<float> valid_scores;
    std::vector<int> valid_class_ids;
    
    for (size_t i = 0; i < all_scores.size(); ++i) {
        if (all_scores[i] > conf_threshold) {
            valid_boxes.push_back(all_boxes[i]);
            valid_scores.push_back(all_scores[i]);
            valid_class_ids.push_back(all_class_ids[i]);
        }
    }
    
    if (valid_boxes.empty()) {
        return {};
    }
    
    // 坐标映射回原始图像
    int pad_x = pad.first, pad_y = pad.second;
    for (auto& box : valid_boxes) {
        box[0] = (box[0] - pad_x) / scale; // x1
        box[1] = (box[1] - pad_y) / scale; // y1
        box[2] = (box[2] - pad_x) / scale; // x2
        box[3] = (box[3] - pad_y) / scale; // y2
        
        // 确保坐标非负
        for (float& coord : box) {
            coord = std::max(coord, 0.0f);
        }
    }
    
    // NMS - 使用OpenCV的NMSBoxes (需要整数类型的Rect)
    std::vector<cv::Rect> cv_boxes;
    for (const auto& box : valid_boxes) {
        cv_boxes.push_back(cv::Rect(
            static_cast<int>(box[0]), 
            static_cast<int>(box[1]), 
            static_cast<int>(box[2] - box[0]), 
            static_cast<int>(box[3] - box[1])
        ));
    }
    
    std::vector<int> nms_indices;
    cv::dnn::NMSBoxes(cv_boxes, valid_scores, conf_threshold, iou_threshold, nms_indices);
    
    std::vector<Detection> detections;
    for (int idx : nms_indices) {
        Detection det;
        det.x1 = valid_boxes[idx][0];
        det.y1 = valid_boxes[idx][1];
        det.x2 = valid_boxes[idx][2];
        det.y2 = valid_boxes[idx][3];
        det.confidence = valid_scores[idx];
        det.class_id = valid_class_ids[idx];
        det.class_name = class_names[det.class_id];
        detections.push_back(det);
    }
    
    return detections;
}

// 对齐Python的benchmark_model函数 - 完全对齐mobilenetv2实现
BenchmarkResult benchmark_model(InferenceBackend& backend,
                               const std::string& image_path,
                               int test_runs) {
    // 完全对齐mobilenetv2的benchmark_model函数逻辑
    std::cout << "\n=== YOLOv8 性能测试 ===" << std::endl;
    std::cout << "测试次数: " << test_runs << std::endl;
    
    BenchmarkResult result;
    result.postprocess_time = 0.0; // 初始化
    
    // 加载模型 - 对齐mobilenetv2: if (!backend.load_model()): return result
    if (!backend.load_model()) {
        std::cout << "模型加载失败" << std::endl;
        return result;
    }
    
    try {
        // 预处理图像 - 对齐mobilenetv2: input_data = backend.preprocess(image_path)
        std::cout << "正在预处理图像..." << std::endl;
        auto preprocess_start = std::chrono::high_resolution_clock::now();
        std::vector<float> input_data = backend.preprocess(image_path);
        auto preprocess_end = std::chrono::high_resolution_clock::now();
        
        result.preprocess_time = std::chrono::duration<double>(
            preprocess_end - preprocess_start).count(); // 秒
        
        // 性能测试 - 对齐mobilenetv2: 没有热身，直接测试
        std::cout << "正在执行性能测试..." << std::endl;
        result.inference_times.reserve(test_runs);
        
        for (int i = 0; i < test_runs; ++i) {
            try {
                auto start = std::chrono::high_resolution_clock::now();
                std::vector<std::vector<float>> outputs = backend.inference(input_data);
                auto end = std::chrono::high_resolution_clock::now();
                
                double inference_time = std::chrono::duration<double>(
                    end - start).count(); // 秒
                result.inference_times.push_back(inference_time);
                
                // 首次推理时测量后处理时间
                if (i == 0) {
                    auto postprocess_start = std::chrono::high_resolution_clock::now();
                    // 根据后端类型使用正确的format_type - 对齐Python
                    std::string format_type = "NCHW";  // TensorRT/NCNN/ONNX默认
                    // 检查是否为TFLite后端，需要使用NHWC格式
                    if (typeid(backend) == typeid(TFLiteBackend)) {
                        format_type = "NHWC";
                    }
                    result.detections = backend.postprocess(outputs, 0.25f, 0.45f, format_type);
                    auto postprocess_end = std::chrono::high_resolution_clock::now();
                    
                    result.postprocess_time = std::chrono::duration<double>(
                        postprocess_end - postprocess_start).count(); // 秒
                    
                    std::cout << "首次推理完成，检测到 " << result.detections.size() << " 个目标" << std::endl;
                }
                
            } catch (const std::exception& e) {
                std::cout << "推理失败 (第" << (i+1) << "次): " << e.what() << std::endl;
                return result; // 对齐mobilenetv2：返回部分结果
            }
        }
    } catch (const std::exception& e) {
        std::cout << "预处理失败: " << e.what() << std::endl;
    }
    
    // finally块 - 对齐mobilenetv2: 清理资源
    backend.cleanup();
    
    return result;
}

} // namespace yolov8_inference
