#include "tensorrt_backend.hpp"
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <opencv2/opencv.hpp>

namespace yolov8_inference {

// TensorRT Logger实现 - 完全对齐mobilenetv2
void TensorRTLogger::log(Severity severity, const char* msg) noexcept {
    // 只输出Warning和Error级别的日志，避免过多输出
    if (severity <= Severity::kWARNING) {
        switch (severity) {
            case Severity::kINTERNAL_ERROR:
                std::cerr << "[TensorRT INTERNAL_ERROR] " << msg << std::endl;
                break;
            case Severity::kERROR:
                std::cerr << "[TensorRT ERROR] " << msg << std::endl;
                break;
            case Severity::kWARNING:
                std::cout << "[TensorRT WARNING] " << msg << std::endl;
                break;
            default:
                break;
        }
    }
}

// TensorRT后端析构函数 - 对齐mobilenetv2版本简化
TensorRTBackend::~TensorRTBackend() {
    // TensorRT engine会自动管理资源，类似mobilenetv2版本
}

bool TensorRTBackend::load_model() {
    try {
        // 完全对齐mobilenetv2的加载逻辑
        std::cout << "加载TensorRT引擎: " << model_path_ << std::endl;
        std::cout << "🚀 使用GPU加速执行" << std::endl;
        
        // 读取序列化的引擎文件 - 对齐mobilenetv2版本
        std::ifstream file(model_path_, std::ios::binary);
        if (!file.good()) {
            std::cerr << "无法打开TensorRT引擎文件: " << model_path_ << std::endl;
            return false;
        }
        
        file.seekg(0, std::ios::end);
        size_t engine_size = file.tellg();
        file.seekg(0, std::ios::beg);
        std::vector<char> engine_data(engine_size);
        file.read(engine_data.data(), engine_size);
        file.close();
        
        // 创建TensorRT运行时和引擎 - 修复生命周期问题
        static TensorRTLogger logger;
        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger));
        if (!runtime_) {
            std::cerr << "创建TensorRT运行时失败" << std::endl;
            return false;
        }
        
        engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
            runtime_->deserializeCudaEngine(engine_data.data(), engine_size, nullptr));
        if (!engine_) {
            std::cerr << "反序列化TensorRT引擎失败" << std::endl;
            return false;
        }
        
        // 获取输入输出信息 - 对齐mobilenetv2的API使用方式
        input_name_ = std::string(engine_->getIOTensorName(0));
        
        // YOLOv8有三个输出 - 获取所有输出名称
        output_names_.clear();
        for (int i = 1; i < engine_->getNbIOTensors(); ++i) {
            output_names_.push_back(std::string(engine_->getIOTensorName(i)));
        }
        
        // 获取输入形状 - 对齐mobilenetv2
        auto input_dims = engine_->getTensorShape(input_name_.c_str());
        input_shape_.clear();
        for (int i = 0; i < input_dims.nbDims; ++i) {
            input_shape_.push_back(input_dims.d[i]);
        }
        
        // 获取所有输出形状 - 适配YOLOv8三个输出
        output_shapes_.clear();
        for (const auto& output_name : output_names_) {
            auto output_dims = engine_->getTensorShape(output_name.c_str());
            std::vector<int> output_shape;
            for (int i = 0; i < output_dims.nbDims; ++i) {
                output_shape.push_back(output_dims.d[i]);
            }
            output_shapes_.push_back(output_shape);
        }
        
        // 获取数据类型 - 对齐mobilenetv2
        auto input_dtype = engine_->getTensorDataType(input_name_.c_str());
        input_dtype_ = (input_dtype == nvinfer1::DataType::kFLOAT) ? "float32" : "unknown";
        
        output_dtypes_.clear();
        for (const auto& output_name : output_names_) {
            auto output_dtype = engine_->getTensorDataType(output_name.c_str());
            output_dtypes_.push_back((output_dtype == nvinfer1::DataType::kFLOAT) ? "float32" : "unknown");
        }
        
        // 创建执行上下文 - 对应Python的self.context = self.engine.create_execution_context()
        context_ = std::unique_ptr<nvinfer1::IExecutionContext>(engine_->createExecutionContext());
        if (!context_) {
            std::cerr << "创建TensorRT执行上下文失败" << std::endl;
            return false;
        }
        
        // 分配GPU内存 - 完全对齐mobilenetv2版本的内存分配逻辑
        size_t input_size = 1;
        for (int dim : input_shape_) {
            input_size *= dim;
        }
        input_size *= sizeof(float);
        
        // 分配输入GPU内存 - 对应Python的self.d_input = cuda.mem_alloc(input_size)
        if (cudaMalloc(&d_input_, input_size) != cudaSuccess) {
            std::cerr << "分配GPU输入缓冲区失败" << std::endl;
            return false;
        }
        
        // 分配所有输出GPU内存 - 适配YOLOv8三个输出
        d_outputs_.clear();
        d_outputs_.resize(output_shapes_.size());
        
        for (size_t i = 0; i < output_shapes_.size(); ++i) {
            size_t output_size = 1;
            for (int dim : output_shapes_[i]) {
                output_size *= dim;
            }
            output_size *= sizeof(float);
            
            if (cudaMalloc(&d_outputs_[i], output_size) != cudaSuccess) {
                // 清理已分配的内存
                for (size_t j = 0; j < i; ++j) {
                    cudaFree(d_outputs_[j]);
                }
                cudaFree(d_input_);
                std::cerr << "分配GPU输出缓冲区失败: " << i << std::endl;
                return false;
            }
        }
        
        // 完全对齐mobilenetv2的打印格式
        std::cout << "✅ TensorRT模型加载成功" << std::endl;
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
        std::cerr << "❌ TensorRT模型加载异常: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> TensorRTBackend::preprocess(const std::string& image_path) {
    // 对齐Python的YOLOv8 TensorRT预处理逻辑:
    // """YOLOv8 TensorRT预处理 - LetterBox + 归一化到[0,1]"""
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
    
    // 按CHW顺序存储数据 (TensorRT用NCHW)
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

std::vector<std::vector<float>> TensorRTBackend::inference(const std::vector<float>& input_data) {
    // 对齐Python的YOLOv8 TensorRT推理逻辑:
    // """YOLOv8 TensorRT推理 - 三个输出"""
    // input_host = np.ascontiguousarray(input_data.ravel()).astype(np.float32)
    // cuda.memcpy_htod(self.d_input, input_host)
    // bindings = [int(self.d_input)] + [int(d_out) for d_out in self.d_outputs]
    // self.context.execute_v2(bindings)
    // outputs = []
    // for i, d_output in enumerate(self.d_outputs):
    //     output_host = np.empty(self.output_shapes[i], dtype=np.float32)
    //     cuda.memcpy_dtoh(output_host, d_output)
    //     outputs.append(output_host)
    // return outputs
    
    try {
        // 完全对齐mobilenetv2版本 - 使用预分配的GPU内存和context
        
        // 输入数据拷贝到GPU - 对应Python的cuda.memcpy_htod(self.d_input, input_host)
        size_t input_size = input_data.size() * sizeof(float);
        if (cudaMemcpy(d_input_, input_data.data(), input_size, cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("输入数据拷贝到GPU失败");
        }
        
        // 准备绑定数组 - 对应Python的bindings = [int(self.d_input)] + [int(d_out) for d_out in self.d_outputs]
        std::vector<void*> bindings;
        bindings.push_back(d_input_);
        for (void* d_output : d_outputs_) {
            bindings.push_back(d_output);
        }
        
        // 执行推理 - 对应Python的self.context.execute_v2(bindings)
        if (!context_->executeV2(bindings.data())) {
            throw std::runtime_error("TensorRT推理执行失败");
        }
        
        // 获取所有输出数据 - 对应Python的多输出处理
        std::vector<std::vector<float>> outputs;
        
        for (size_t i = 0; i < output_shapes_.size(); ++i) {
            size_t output_size = 1;
            for (int dim : output_shapes_[i]) {
                output_size *= dim;
            }
            
            std::vector<float> output_data(output_size);
            size_t output_bytes = output_size * sizeof(float);
            
            // 从GPU拷贝输出数据 - 对应Python的cuda.memcpy_dtoh(output_host, d_output)
            if (cudaMemcpy(output_data.data(), d_outputs_[i], output_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                throw std::runtime_error("输出数据从GPU拷贝失败: " + std::to_string(i));
            }
            
            outputs.push_back(output_data);
        }
        
        return outputs;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("TensorRT推理失败: " + std::string(e.what()));
    }
}

std::vector<Detection> TensorRTBackend::postprocess(const std::vector<std::vector<float>>& output_data, 
                                                     float conf_threshold, 
                                                     float iou_threshold,
                                                     std::string format_type,
                                                     std::vector<int> strides) {
    // 对齐Python: """YOLOv8 TensorRT后处理：调用基类_apply_nms"""
    // return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type="NCHW")
    
    // 从preprocess中获取的scale和pad信息 - 对齐Python的self.scale和self.pad
    return _apply_nms(output_data, scale_, pad_, conf_threshold, iou_threshold, format_type, strides);
}

void TensorRTBackend::cleanup() {
    // 完全对齐mobilenetv2: """TensorRT清理资源：释放GPU内存"""
    // Python cleanup逻辑:
    // if hasattr(self, 'd_input') and self.d_input is not None:
    //     self.d_input.free()
    // for d_output in self.d_outputs:
    //     if d_output is not None:
    //         d_output.free()
    
    if (d_input_ != nullptr) {
        cudaFree(d_input_);
        d_input_ = nullptr;
    }
    
    for (void*& d_output : d_outputs_) {
        if (d_output != nullptr) {
            cudaFree(d_output);
            d_output = nullptr;
        }
    }
    d_outputs_.clear();
    
    // 清理context和engine
    context_.reset();
    engine_.reset();
    runtime_.reset();
    std::cout << "TensorRT资源已清理" << std::endl;
}

} // namespace yolov8_inference