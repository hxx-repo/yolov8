#include "ncnn_backend.hpp"
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <opencv2/opencv.hpp>

namespace yolov8_inference {

NCNNBackend::NCNNBackend(const std::string& model_path) 
    : InferenceBackend(model_path) {
    // 完全对齐mobilenetv2版本 - 构造函数只调用基类，不需要其他操作
}

bool NCNNBackend::load_model() {
    try {
        // 获取param和bin文件路径 - 从基类model_path_推导
        std::string param_path = model_path_;
        std::string bin_path = model_path_.substr(0, model_path_.find(".param")) + ".bin";
        
        // 检查模型文件是否存在
        if (!std::ifstream(param_path).good()) {
            std::cerr << "无法找到NCNN param文件: " << param_path << std::endl;
            return false;
        }
        
        if (!std::ifstream(bin_path).good()) {
            std::cerr << "无法找到NCNN bin文件: " << bin_path << std::endl;
            return false;
        }
        
        // 配置NCNN - 对应Python的优化设置
        net_.opt.use_vulkan_compute = false;  // 关闭Vulkan GPU加速，使用CPU
        net_.opt.num_threads = 4;             // 设置线程数
        
        // 加载NCNN模型 - 对应Python的net.load_param()和net.load_model()
        std::cout << "加载NCNN模型: " << param_path << std::endl;
        std::cout << "💻 使用CPU优化执行" << std::endl;
        
        int ret_param = net_.load_param(param_path.c_str());
        int ret_model = net_.load_model(bin_path.c_str());
        
        if (ret_param != 0) {
            std::cerr << "❌ NCNN param文件加载失败: " << param_path << std::endl;
            return false;
        }
        
        if (ret_model != 0) {
            std::cerr << "❌ NCNN bin文件加载失败: " << bin_path << std::endl;
            return false;
        }
        
        // 获取输入输出名称 - 完全对齐mobilenetv2版本
        auto input_names = net_.input_names();
        auto output_names = net_.output_names();
        
        if (input_names.empty() || output_names.empty()) {
            std::cerr << "❌ 获取NCNN输入输出名称失败" << std::endl;
            return false;
        }
        
        // 设置基类成员变量 - 对齐mobilenetv2版本
        input_name_ = std::string(input_names[0]);     // 第一个输入
        
        // YOLOv8有三个输出 - 获取所有输出名称
        output_names_.clear();
        for (const char* output_name : output_names) {
            output_names_.push_back(std::string(output_name));
        }
        
        // 设置形状和数据类型
        input_shape_ = {1, 3, 640, 640};   // YOLOv8的NCHW格式
        input_dtype_ = "float32";
        
        // YOLOv8三个输出形状（P3, P4, P5）
        output_shapes_ = {
            {1, 144, 80, 80},     // P3: 80x80特征图
            {1, 144, 40, 40},     // P4: 40x40特征图  
            {1, 144, 20, 20}      // P5: 20x20特征图
        };
        
        output_dtypes_.clear();
        for (size_t i = 0; i < output_shapes_.size(); ++i) {
            output_dtypes_.push_back("float32");
        }
        
        // 完全对齐mobilenetv2的打印格式
        std::cout << "✅ NCNN模型加载成功" << std::endl;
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
        std::cerr << "❌ NCNN模型加载异常: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> NCNNBackend::preprocess(const std::string& image_path) {
    // 对齐Python的YOLOv8 NCNN预处理逻辑:
    // """YOLOv8 NCNN预处理 - LetterBox + 归一化到[0,1]"""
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
    
    // 按CHW顺序存储数据 (NCNN用NCHW)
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

std::vector<std::vector<float>> NCNNBackend::inference(const std::vector<float>& input_data) {
    // 对齐Python的YOLOv8 NCNN推理逻辑:
    // """YOLOv8 NCNN推理 - 三个输出"""
    // from_pixels = ncnn.Mat.from_pixels(input_data, ncnn.Mat.PixelType.PIXEL_RGB, 640, 640)
    // input_mat = ncnn.Mat()
    // input_mat.clone_from(from_pixels)
    // ex = self.net.create_extractor()
    // ex.input(self.input_name, input_mat)
    // outputs = []
    // for output_name in self.output_names:
    //     output_mat = ncnn.Mat()
    //     ex.extract(output_name, output_mat)
    //     outputs.append(np.array(output_mat).flatten())
    // return outputs
    
    try {
        // 创建NCNN Mat，CHW格式 - 使用基类成员变量 input_shape_
        // input_shape_ = {1, 3, 640, 640} -> NCNN Mat需要 (w=640, h=640, c=3)
        int batch = input_shape_[0];  // N
        int channels = input_shape_[1];  // C  
        int height = input_shape_[2];    // H
        int width = input_shape_[3];     // W
        ncnn::Mat input_mat(width, height, channels);  // w, h, c
        float* mat_data = input_mat;
        for (size_t i = 0; i < input_data.size(); ++i) {
            mat_data[i] = input_data[i];
        }
        
        // 创建NCNN Extractor - 对应Python的net.create_extractor()
        ncnn::Extractor extractor = net_.create_extractor();
        
        // 输入数据到网络 - 使用基类成员变量 input_name_
        int ret_input = extractor.input(input_name_.c_str(), input_mat);
        if (ret_input != 0) {
            throw std::runtime_error("NCNN输入数据设置失败");
        }
        
        // 获取所有输出数据 - 对应Python的多输出处理
        std::vector<std::vector<float>> outputs;
        
        for (const auto& output_name : output_names_) {
            ncnn::Mat output_mat;
            int ret_output = extractor.extract(output_name.c_str(), output_mat);
            if (ret_output != 0) {
                throw std::runtime_error("NCNN输出数据提取失败: " + output_name);
            }
            
            // 将输出Mat转换为vector - 内联实现
            std::vector<float> output_data;
            output_data.reserve(output_mat.w * output_mat.h * output_mat.c);
            const float* mat_ptr = output_mat;
            for (int i = 0; i < output_mat.total(); ++i) {
                output_data.push_back(mat_ptr[i]);
            }
            
            outputs.push_back(output_data);
        }
        
        return outputs;
        
    } catch (const std::exception& e) {
        throw std::runtime_error("NCNN推理失败: " + std::string(e.what()));
    }
}

std::vector<Detection> NCNNBackend::postprocess(const std::vector<std::vector<float>>& output_data, 
                                                 float conf_threshold, 
                                                 float iou_threshold,
                                                 std::string format_type,
                                                 std::vector<int> strides) {
    // 对齐Python: """YOLOv8 NCNN后处理：调用基类_apply_nms"""
    // return self._apply_nms(outputs, self.scale, self.pad, conf_threshold, iou_threshold, format_type="NCHW")
    
    // 从preprocess中获取的scale和pad信息 - 对齐Python的self.scale和self.pad
    return _apply_nms(output_data, scale_, pad_, conf_threshold, iou_threshold, format_type, strides);
}

void NCNNBackend::cleanup() {
    // 对齐mobilenetv2: """NCNN清理资源：释放网络"""
    // NCNN的ncnn::Net析构函数会自动清理资源
    net_.clear();
    std::cout << "NCNN资源已清理" << std::endl;
}

} // namespace yolov8_inference