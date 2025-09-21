#include "onnx_backend.hpp"
#include <iostream>
#include <opencv2/opencv.hpp>

namespace yolov8_inference {

bool ONNXBackend::load_model() {
    try {
        // 完全对齐mobilenetv2的加载逻辑
        std::cout << "加载ONNX模型: " << model_path_ << std::endl;
        std::cout << "💻 使用CPU优化执行" << std::endl;
        
        // 创建env作为成员变量，确保在session生命周期内存在
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ONNXBackend");
        Ort::SessionOptions session_options;
        
        // 配置会话选项 - 对应Python的providers = ['CPUExecutionProvider']
        session_options.SetIntraOpNumThreads(1);
        session_options.SetInterOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
        
        // 创建推理会话 - 对应Python的ort.InferenceSession(model_path, providers=providers)
        session_ = std::make_unique<Ort::Session>(*env_, model_path_.c_str(), session_options);
        
        // 获取输入输出信息 - 对应Python的session.get_inputs()和get_outputs()
        Ort::AllocatorWithDefaultOptions allocator;
        
        // 获取模型信息并设置基类成员变量
        auto input_name_ptr = session_->GetInputNameAllocated(0, allocator);
        input_name_ = std::string(input_name_ptr.get());
        
        // YOLOv8有三个输出 - 获取所有输出名称
        output_names_.clear();
        size_t num_outputs = session_->GetOutputCount();
        for (size_t i = 0; i < num_outputs; i++) {
            auto output_name_ptr = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(std::string(output_name_ptr.get()));
        }
        
        // 获取输入输出形状和类型信息
        auto input_info = session_->GetInputTypeInfo(0);
        auto input_tensor_info = input_info.GetTensorTypeAndShapeInfo();
        auto input_dims = input_tensor_info.GetShape();
        
        input_shape_.clear();
        output_shapes_.clear();
        
        for (int64_t dim : input_dims) {
            input_shape_.push_back(static_cast<int>(dim));
        }
        
        // 获取所有输出形状
        for (size_t i = 0; i < num_outputs; i++) {
            auto output_info = session_->GetOutputTypeInfo(i);
            auto output_tensor_info = output_info.GetTensorTypeAndShapeInfo();
            auto output_dims = output_tensor_info.GetShape();
            
            std::vector<int> output_shape;
            for (int64_t dim : output_dims) {
                output_shape.push_back(static_cast<int>(dim));
            }
            output_shapes_.push_back(output_shape);
        }
        
        // 获取数据类型 - 对齐TensorRT的简单实现
        auto input_element_type = input_tensor_info.GetElementType();
        input_dtype_ = (input_element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) ? "float32" : "unknown";
        
        output_dtypes_.clear();
        for (size_t i = 0; i < num_outputs; i++) {
            auto output_info = session_->GetOutputTypeInfo(i);
            auto output_tensor_info = output_info.GetTensorTypeAndShapeInfo();
            auto output_element_type = output_tensor_info.GetElementType();
            output_dtypes_.push_back((output_element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) ? "float32" : "unknown");
        }
        
        // 完全对齐mobilenetv2的打印格式
        std::cout << "✅ ONNX模型加载成功" << std::endl;
        std::cout << "   输入名称: " << input_name_ << std::endl;
        std::cout << "   输入形状: [";
        for (size_t i = 0; i < input_shape_.size(); ++i) {
            std::cout << input_shape_[i];
            if (i < input_shape_.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
        std::cout << "   输入数据类型: " << input_dtype_ << std::endl;
        
        for (size_t i = 0; i < output_shapes_.size(); ++i) {
            std::cout << "   输出[" << i << "]名称: " << output_names_[i] << std::endl;
            std::cout << "   输出[" << i << "]形状: [";
            for (size_t j = 0; j < output_shapes_[i].size(); ++j) {
                std::cout << output_shapes_[i][j];
                if (j < output_shapes_[i].size() - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;
            std::cout << "   输出[" << i << "]数据类型: " << output_dtypes_[i] << std::endl;
        }
        
        return true;
        
    } catch (const Ort::Exception& e) {
        std::cerr << "❌ ONNX模型加载异常: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "❌ ONNX模型加载异常: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> ONNXBackend::preprocess(const std::string& image_path) {
    // 对齐Python的YOLOv8 ONNX预处理逻辑:
    // """YOLOv8 ONNX预处理 - LetterBox + 归一化到[0,1]"""
    // processed_img, scale, pad = self._letterbox_opencv(img, (640, 640))
    // rgb_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB) 
    // normalized_img = rgb_img.astype(np.float32) / 255.0
    // input_tensor = np.transpose(normalized_img, (2, 0, 1)) -> (C, H, W)
    // input_tensor = np.expand_dims(input_tensor, axis=0) -> (N, C, H, W)
    
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        throw std::runtime_error("无法加载图像: " + image_path);
    }
    
    // LetterBox缩放 - 调用基类方法，保存scale和pad到成员变量
    auto [processed_img, scale, pad] = _letterbox_opencv(img, {640, 640});
    scale_ = scale;
    pad_ = pad;
    
    // BGR -> RGB
    cv::Mat rgb_img;
    cv::cvtColor(processed_img, rgb_img, cv::COLOR_BGR2RGB);
    
    // 归一化 [0,255] -> [0,1] - 对齐YOLOv8标准化
    cv::Mat normalized_img;
    rgb_img.convertTo(normalized_img, CV_32F, 1.0 / 255.0);
    
    // 转换为vector<float> - NCHW格式：1x3x640x640
    std::vector<float> input_tensor;
    input_tensor.reserve(1 * 3 * 640 * 640);
    
    // 按CHW顺序存储数据 (ONNX用NCHW)
    // C=3通道
    for (int c = 0; c < 3; ++c) {
        // H=640高度
        for (int h = 0; h < 640; ++h) {
            // W=640宽度  
            for (int w = 0; w < 640; ++w) {
                cv::Vec3f pixel = normalized_img.at<cv::Vec3f>(h, w);
                input_tensor.push_back(pixel[c]); // R=0, G=1, B=2
            }
        }
    }
    
    return input_tensor;
}

std::vector<std::vector<float>> ONNXBackend::inference(const std::vector<float>& input_data) {
    // 完全对齐mobilenetv2的ONNX推理逻辑，但适配YOLOv8的三个输出
    try {
        // 创建输入张量 - 完全对齐mobilenetv2
        // 使用基类成员变量 input_shape_ 而不是硬编码
        std::vector<int64_t> input_shape_int64;
        for (int dim : input_shape_) {
            input_shape_int64.push_back(static_cast<int64_t>(dim));
        }
        
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        // 创建输入张量 - 对齐mobilenetv2
        std::vector<Ort::Value> input_tensors;
        input_tensors.push_back(Ort::Value::CreateTensor<float>(
            memory_info, 
            const_cast<float*>(input_data.data()), 
            input_data.size(), 
            input_shape_int64.data(), 
            input_shape_int64.size()
        ));
        
        // 执行推理 - 使用基类成员变量，对齐mobilenetv2
        const char* input_names[] = {input_name_.c_str()};
        
        // YOLOv8有三个输出 - 准备输出名称数组
        std::vector<const char*> output_names_array;
        for (const auto& name : output_names_) {
            output_names_array.push_back(name.c_str());
        }
        
        auto output_tensors = session_->Run(
            Ort::RunOptions{nullptr}, 
            input_names, 
            input_tensors.data(), 
            1, 
            output_names_array.data(), 
            output_names_array.size()
        );
        
        // 提取所有输出数据 - 完全对齐mobilenetv2，但适配YOLOv8三个输出
        std::vector<std::vector<float>> result;
        
        for (size_t i = 0; i < output_tensors.size(); ++i) {
            // 获取输出数据 - 对齐mobilenetv2
            float* output_data = output_tensors[i].GetTensorMutableData<float>();
            auto output_shape = output_tensors[i].GetTensorTypeAndShapeInfo().GetShape();
            
            size_t output_size = 1;
            for (auto dim : output_shape) {
                output_size *= dim;
            }
            
            std::vector<float> single_output(output_data, output_data + output_size);
            result.push_back(single_output);
        }
        
        return result;
        
    } catch (const Ort::Exception& e) {
        throw std::runtime_error("ONNX推理执行失败: " + std::string(e.what()));
    }
}

std::vector<Detection> ONNXBackend::postprocess(const std::vector<std::vector<float>>& output_data, 
                                               float conf_threshold, 
                                               float iou_threshold,
                                               std::string format_type,
                                               std::vector<int> strides) {
    // 对齐Python: """YOLOv8 ONNX后处理：调用基类_apply_nms"""
    // return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type="NCHW")
    
    // 从preprocess中获取的scale和pad信息 - 对齐Python的self.scale和self.pad
    return _apply_nms(output_data, scale_, pad_, conf_threshold, iou_threshold, format_type, strides);
}

void ONNXBackend::cleanup() {
    // 对齐mobilenetv2: """ONNX清理资源：释放会话和环境"""
    if (session_) {
        session_.reset();
    }
    if (env_) {
        env_.reset();
    }
    std::cout << "ONNX资源已清理" << std::endl;
}

} // namespace yolov8_inference