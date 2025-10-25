#include "yolo_inference.hpp"
#include <iostream>
#include <iomanip>
#include <numeric>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <vector>
#include <string>
#include <chrono>
#include <filesystem>
#include <opencv2/opencv.hpp>

using namespace yolov8_inference;

// 根据类别ID生成颜色 - 对齐Python的get_class_color函数
cv::Scalar get_class_color(int class_id) {
    // 使用黄金角分割获得均匀分布的色调 - 对齐Python算法
    double hue = fmod(class_id * 137.508, 360.0);  // 黄金角分割
    double sat = 0.8;  // 饱和度
    double val = 0.9;  // 亮度
    
    // HSV to RGB conversion
    double c = val * sat;
    double x = c * (1.0 - abs(fmod(hue / 60.0, 2.0) - 1.0));
    double m = val - c;
    
    double r, g, b;
    if (hue < 60) { r = c; g = x; b = 0; }
    else if (hue < 120) { r = x; g = c; b = 0; }
    else if (hue < 180) { r = 0; g = c; b = x; }
    else if (hue < 240) { r = 0; g = x; b = c; }
    else if (hue < 300) { r = x; g = 0; b = c; }
    else { r = c; g = 0; b = x; }
    
    // 转换为BGR格式 (OpenCV使用BGR)
    return cv::Scalar(
        static_cast<int>((b + m) * 255),
        static_cast<int>((g + m) * 255),
        static_cast<int>((r + m) * 255)
    );
}

// 绘制检测结果 - 对齐Python的draw_detections函数
std::string draw_detections(const std::string& img_path, const std::vector<Detection>& detections, 
                           const std::string& backend_name, const std::string& output_dir = "result") {
    // 创建输出目录
    std::filesystem::create_directories(output_dir);
    
    // 读取原图
    cv::Mat img = cv::imread(img_path);
    if (img.empty()) {
        std::cerr << "❌ 无法读取图像: " << img_path << std::endl;
        return "";
    }
    
    cv::Mat result_img = img.clone();
    
    for (const auto& det : detections) {
        int x1 = static_cast<int>(det.x1);
        int y1 = static_cast<int>(det.y1);
        int x2 = static_cast<int>(det.x2);
        int y2 = static_cast<int>(det.y2);
        
        // 获取类别对应的颜色
        cv::Scalar color = get_class_color(det.class_id);
        
        // 绘制边界框
        cv::rectangle(result_img, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
        
        // 绘制标签
        std::string label = det.class_name + ": " + std::to_string(det.confidence).substr(0, 4);
        
        // 获取文本尺寸
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, &baseline);
        
        // 绘制标签背景
        cv::rectangle(result_img, 
                      cv::Point(x1, y1 - text_size.height - 10),
                      cv::Point(x1 + text_size.width, y1),
                      color, -1);
        
        // 根据背景颜色调整文字颜色 - 对齐Python算法
        int color_sum = static_cast<int>(color[0]) + static_cast<int>(color[1]) + static_cast<int>(color[2]);
        cv::Scalar text_color = (color_sum < 400) ? cv::Scalar(255, 255, 255) : cv::Scalar(0, 0, 0);
        
        // 绘制文字
        cv::putText(result_img, label, cv::Point(x1, y1 - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1);
    }
    
    // 生成输出文件名 - 对齐Python的命名规则
    std::string image_name = std::filesystem::path(img_path).stem().string();
    std::string clean_name;
    
    // 处理后端名称：保留括号内精度信息
    if (backend_name.find('(') != std::string::npos && backend_name.find(')') != std::string::npos) {
        size_t paren_pos = backend_name.find('(');
        std::string base_name = backend_name.substr(0, paren_pos);
        std::string precision = backend_name.substr(paren_pos + 1);
        precision = precision.substr(0, precision.find(')'));
        
        // 转换为小写并替换空格
        std::transform(base_name.begin(), base_name.end(), base_name.begin(), ::tolower);
        std::transform(precision.begin(), precision.end(), precision.begin(), ::tolower);
        std::replace(base_name.begin(), base_name.end(), ' ', '_');
        
        clean_name = base_name + "_" + precision;
    } else {
        clean_name = backend_name;
        std::transform(clean_name.begin(), clean_name.end(), clean_name.begin(), ::tolower);
        std::replace(clean_name.begin(), clean_name.end(), ' ', '_');
    }
    
    std::string output_path = output_dir + "/" + image_name + "_" + clean_name + "_result.jpg";
    
    // 保存结果图片
    if (cv::imwrite(output_path, result_img)) {
        return output_path;
    } else {
        std::cerr << "❌ 无法保存结果图片: " << output_path << std::endl;
        return "";
    }
}

// 辅助函数：计算统计信息 - 完全对齐mobilenetv2输出格式
void print_benchmark_stats(const BenchmarkResult& result) {
    if (result.inference_times.empty()) {
        std::cout << "没有有效的推理时间数据" << std::endl;
        return;
    }
    
    // 计算统计数据 - 对齐mobilenetv2的计算逻辑
    double avg_time = std::accumulate(result.inference_times.begin(), result.inference_times.end(), 0.0) / result.inference_times.size();
    double min_time = *std::min_element(result.inference_times.begin(), result.inference_times.end());
    double max_time = *std::max_element(result.inference_times.begin(), result.inference_times.end());
    
    // 计算标准差
    double variance = 0.0;
    for (double time : result.inference_times) {
        variance += (time - avg_time) * (time - avg_time);
    }
    variance /= result.inference_times.size();
    double std_time = std::sqrt(variance);
    
    // 对齐mobilenetv2的性能统计输出格式
    std::cout << "\n📊 性能统计:" << std::endl;
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "   预处理耗时: " << result.preprocess_time << "秒" << std::endl;
    std::cout << "   平均推理耗时: " << avg_time << "秒 (" << (1.0 / avg_time) << " FPS)" << std::endl;
    std::cout << "   最快推理耗时: " << min_time << "秒 (" << (1.0 / min_time) << " FPS)" << std::endl;
    std::cout << "   最慢推理耗时: " << max_time << "秒 (" << (1.0 / max_time) << " FPS)" << std::endl;
    std::cout << "   标准差: " << std_time << "秒" << std::endl;
    if (result.postprocess_time > 0.0) {
        std::cout << "   后处理耗时: " << result.postprocess_time << "秒" << std::endl;
    }
    
    // 输出检测结果 - YOLOv8特有
    if (!result.detections.empty()) {
        std::cout << "\n🔍 检测结果 (共" << result.detections.size() << "个目标):" << std::endl;
        
        for (size_t i = 0; i < std::min(size_t(10), result.detections.size()); ++i) {
            const auto& det = result.detections[i];
            std::string class_name = det.class_name;
            
            std::cout << "  " << (i + 1) << ". " << class_name 
                      << " (" << std::setprecision(1) << (det.confidence * 100) << "%) "
                      << "位置: [" << std::setprecision(1) 
                      << det.x1 << ", " << det.y1 << ", " 
                      << det.x2 << ", " << det.y2 << "]" << std::endl;
        }
        
        if (result.detections.size() > 10) {
            std::cout << "  ... (共" << result.detections.size() << "个目标)" << std::endl;
        }
    } else {
        std::cout << "\n🔍 检测结果: 未检测到目标" << std::endl;
    }
}

// 解析后端类型 - 对齐mobilenetv2的逻辑
BackendFactory::BackendType parse_backend_type(const std::string& model_path) {
    if (model_path.find(".tflite") != std::string::npos) {
        return BackendFactory::BackendType::TFLITE;
    } else if (model_path.find(".onnx") != std::string::npos) {
        return BackendFactory::BackendType::ONNX_RUNTIME;
    } else if (model_path.find(".trt") != std::string::npos) {
        // 根据文件名中的精度标识符区分TensorRT类型
        if (model_path.find("_fp16") != std::string::npos) {
            return BackendFactory::BackendType::TENSORRT_FP16;
        } else if (model_path.find("_int8") != std::string::npos) {
            return BackendFactory::BackendType::TENSORRT_INT8;
        } else {
            return BackendFactory::BackendType::TENSORRT_FP32; // 默认或fp32
        }
    } else if (model_path.find(".param") != std::string::npos) {
        // 区分NCNN的量化版本
        if (model_path.find("-int8") != std::string::npos) {
            return BackendFactory::BackendType::NCNN_INT8_QUANT;
        } else {
            return BackendFactory::BackendType::NCNN;
        }
    } else if (model_path.find(".mnn") != std::string::npos) {
        if (model_path.find("_int8") != std::string::npos || model_path.find("-int8") != std::string::npos) {
            return BackendFactory::BackendType::MNN_INT8;
        } else {
            return BackendFactory::BackendType::MNN;
        }
    }
    
    // 默认尝试ONNX
    return BackendFactory::BackendType::ONNX_RUNTIME;
}



int main(int argc, char* argv[]) {
    // 参数检查 - 对齐mobilenetv2的简化参数方式
    if (argc != 3) {
        std::cout << "用法: " << argv[0] << " <模型文件路径> <图像文件路径>" << std::endl;
        std::cout << "支持的模型格式:" << std::endl;
        std::cout << "  TFLite: *.tflite" << std::endl;
        std::cout << "  ONNX: *.onnx" << std::endl;
        std::cout << "  TensorRT: *.trt" << std::endl;
        std::cout << "  NCNN: *.param" << std::endl;
        std::cout << "  MNN: *.mnn" << std::endl;
        std::cout << "示例: " << argv[0] << " ../model/yolov8l.onnx ../input/bus.jpg" << std::endl;
        return 1;
    }
    
    std::string model_path = argv[1];
    std::string image_path = argv[2];
    
    // 自动检测后端类型 - 对齐mobilenetv2
    BackendFactory::BackendType backend_type = parse_backend_type(model_path);
    std::string backend_name = BackendFactory::BackendTypeToString(backend_type);
    
    std::cout << "YOLOv8 C++ 多后端推理测试 (对齐MobileNetV2版本)" << std::endl;
    std::cout << "=================================================" << std::endl;
    std::cout << "后端类型: " << backend_name << std::endl;
    std::cout << "模型文件: " << model_path << std::endl;
    std::cout << "图像文件: " << image_path << std::endl;
    
    // 检查文件是否存在
    if (!std::ifstream(model_path).good()) {
        std::cerr << "❌ 模型文件不存在: " << model_path << std::endl;
        return 1;
    }
    
    if (!std::ifstream(image_path).good()) {
        std::cerr << "❌ 图像文件不存在: " << image_path << std::endl;
        return 1;
    }
    
    try {
        // 完全对齐mobilenetv2调用方式
        std::cout << "\n创建" << backend_name << "后端..." << std::endl;
        auto backend = BackendFactory::CreateBackend(backend_type, model_path);
        
        if (!backend) {
            std::cerr << "❌ 后端创建失败" << std::endl;
            return 1;
        }
        
        std::cout << "执行性能测试 - 完全对齐MobileNetV2调用方式..." << std::endl;
        BenchmarkResult benchmark_result = benchmark_model(*backend, image_path, 20);
        
        // 输出性能报告 - 对齐Python版本分离的结构
        print_benchmark_stats(benchmark_result);
        
        // 绘制并保存可视化结果 - 对齐Python版本在main中单独调用
        if (!benchmark_result.detections.empty()) {
            std::string output_path = draw_detections(image_path, benchmark_result.detections, backend_name);
            if (!output_path.empty()) {
                std::cout << "\n🖼️ 可视化结果保存: " << output_path << std::endl;
            }
        }
        
        std::cout << "\n✅ 所有测试完成！与MobileNetV2版本行为完全一致。" << std::endl;
        std::cout << "\n📁 可视化结果保存在: ./result/" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "❌ 执行过程中出现异常: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
