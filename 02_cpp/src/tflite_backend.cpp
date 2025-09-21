#include "tflite_backend.hpp"
#include <iostream>
#include <opencv2/opencv.hpp>

namespace yolov8_inference {

bool TFLiteBackend::load_model() {
    try {
        std::cout << "加载TFLite模型: " << model_path_ << std::endl;
        
        // 从文件加载模型
        model_ = tflite::FlatBufferModel::BuildFromFile(model_path_.c_str());
        if (!model_) {
            std::cerr << "❌ 加载TFLite模型文件失败: " << model_path_ << std::endl;
            return false;
        }
        
        // 创建操作解析器和解释器
        tflite::ops::builtin::BuiltinOpResolver resolver;
        tflite::InterpreterBuilder builder(*model_, resolver);
        builder(&interpreter_);
        
        if (!interpreter_) {
            std::cerr << "❌ 创建TFLite解释器失败" << std::endl;
            return false;
        }
        
        // 分配张量内存
        if (interpreter_->AllocateTensors() != kTfLiteOk) {
            std::cerr << "❌ TFLite张量内存分配失败" << std::endl;
            return false;
        }
        
        // 设置线程数量（CPU优化）
        interpreter_->SetNumThreads(4);
        
        // 获取输入输出details - 对齐Python版本的input_details和output_details
        input_details_ = interpreter_->tensor(interpreter_->inputs()[0]);
        
        // YOLOv8有三个输出 - 获取所有输出tensor
        output_details_.clear();
        for (int i = 0; i < interpreter_->outputs().size(); ++i) {
            output_details_.push_back(interpreter_->tensor(interpreter_->outputs()[i]));
        }
        
        // 对齐Python的成员变量设置 - 从input_details和output_details获取信息
        input_name_ = input_details_->name ? input_details_->name : "input";
        
        output_names_.clear();
        for (size_t i = 0; i < output_details_.size(); ++i) {
            std::string name = output_details_[i]->name ? output_details_[i]->name : ("output_" + std::to_string(i));
            output_names_.push_back(name);
        }
        
        input_shape_.clear();
        output_shapes_.clear();
        
        // 输入形状
        for (int i = 0; i < input_details_->dims->size; ++i) {
            input_shape_.push_back(input_details_->dims->data[i]);
        }
        
        // 输出形状 - 三个输出
        for (const auto* output_detail : output_details_) {
            std::vector<int> shape;
            for (int i = 0; i < output_detail->dims->size; ++i) {
                shape.push_back(output_detail->dims->data[i]);
            }
            output_shapes_.push_back(shape);
        }
        
        // 获取数据类型 - 对齐TensorRT的简单实现
        input_dtype_ = (input_details_->type == kTfLiteFloat32) ? "float32" : "unknown";
        
        output_dtypes_.clear();
        for (const auto* output_detail : output_details_) {
            output_dtypes_.push_back((output_detail->type == kTfLiteFloat32) ? "float32" : "unknown");
        }
        
        // 完全对齐mobilenetv2的打印格式
        std::cout << "✅ TFLite模型加载成功" << std::endl;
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
        
    } catch (const std::exception& e) {
        std::cerr << "❌ TFLite模型加载异常: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> TFLiteBackend::preprocess(const std::string& image_path) {
    // 对齐Python的YOLOv8 TFLite预处理逻辑:
    // """YOLOv8 TFLite预处理 - LetterBox + 归一化到[0,1]"""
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
    
    // 转换为vector<float> - 根据TFLite模型格式
    // TFLite通常是NHWC格式：1x640x640x3
    std::vector<float> input_tensor;
    input_tensor.reserve(1 * 640 * 640 * 3);  // NHWC: 1x640x640x3
    
    // 按HWC顺序存储数据 (TFLite用HWC)
    for (int h = 0; h < 640; ++h) {
        for (int w = 0; w < 640; ++w) {
            cv::Vec3f pixel = normalized_img.at<cv::Vec3f>(h, w);
            input_tensor.push_back(pixel[0]); // R
            input_tensor.push_back(pixel[1]); // G  
            input_tensor.push_back(pixel[2]); // B
        }
    }
    
    return input_tensor;
}

std::vector<std::vector<float>> TFLiteBackend::inference(const std::vector<float>& input_data) {
    // 对齐Python的YOLOv8 TFLite推理逻辑:
    // """YOLOv8 TFLite推理 - 三个输出"""
    // self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
    // self.interpreter.invoke()
    // outputs = []
    // for i, output_detail in enumerate(self.output_details):
    //     output = self.interpreter.get_tensor(output_detail['index'])
    //     outputs.append(output)
    // return outputs
    
    // 完全对齐Python的推理逻辑 - 使用input_details_和output_details_的等价方法
    // Python: self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
    float* input_tensor_ptr = interpreter_->typed_input_tensor<float>(0);
    if (!input_tensor_ptr) {
        throw std::runtime_error("获取TFLite输入张量失败");
    }
    
    // 拷贝输入数据 - 对应Python的set_tensor
    std::copy(input_data.begin(), input_data.end(), input_tensor_ptr);
    
    // 执行推理 - 对应 self.interpreter.invoke()
    if (interpreter_->Invoke() != kTfLiteOk) {
        throw std::runtime_error("TFLite推理执行失败");
    }
    
    // 获取所有输出张量 - 对应Python的多输出处理
    std::vector<std::vector<float>> outputs;
    
    for (size_t i = 0; i < output_details_.size(); ++i) {
        const TfLiteTensor* output_tensor = output_details_[i];
        const float* output_tensor_ptr = interpreter_->typed_output_tensor<float>(i);
        
        if (!output_tensor_ptr) {
            throw std::runtime_error("获取TFLite输出张量失败: " + std::to_string(i));
        }
        
        // 计算输出大小 - 对齐mobilenetv2使用成员变量
        size_t output_size = 1;
        for (int dim : output_shapes_[i]) {
            output_size *= static_cast<size_t>(dim);
        }
        
        std::vector<float> output_data(output_tensor_ptr, output_tensor_ptr + output_size);
        outputs.push_back(output_data);
    }
    
    return outputs;
}

std::vector<Detection> TFLiteBackend::postprocess(const std::vector<std::vector<float>>& output_data, 
                                                  float conf_threshold, 
                                                  float iou_threshold,
                                                  std::string format_type,
                                                  std::vector<int> strides) {
    // 对齐Python: """YOLOv8 TFLite后处理：调用基类_apply_nms"""
    // return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type="NHWC")
    
    // 从preprocess中获取的scale和pad信息 - 对齐Python的self.scale和self.pad
    return _apply_nms(output_data, scale_, pad_, conf_threshold, iou_threshold, format_type, strides);
}

void TFLiteBackend::cleanup() {
    // 对齐mobilenetv2: """TFLite清理资源：释放解释器"""
    if (interpreter_) {
        // TensorFlow Lite解释器会自动管理内存
        interpreter_.reset();
    }
    if (model_) {
        model_.reset();
    }
    input_details_ = nullptr;
    output_details_.clear();
    std::cout << "TFLite资源已清理" << std::endl;
}


} // namespace yolov8_inference