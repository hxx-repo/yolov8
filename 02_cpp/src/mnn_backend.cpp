#include "mnn_backend.hpp"
#include <MNN/Tensor.hpp>
#include <MNN/HalideRuntime.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace yolov8_inference {

MNNBackend::MNNBackend(const std::string& model_path)
    : InferenceBackend(model_path) {}

MNNBackend::~MNNBackend() {
    cleanup();
}

std::string MNNBackend::halide_type_to_string(const halide_type_t& type) const {
    if (type.code == halide_type_float && type.bits == 32) {
        return "float32";
    }
    if (type.code == halide_type_float && type.bits == 16) {
        return "float16";
    }
    if (type.code == halide_type_float && type.bits == 64) {
        return "float64";
    }
    if (type.code == halide_type_uint && type.bits == 8) {
        return "uint8";
    }
    if (type.code == halide_type_int && type.bits == 8) {
        return "int8";
    }
    if (type.code == halide_type_int && type.bits == 32) {
        return "int32";
    }
    if (type.code == halide_type_int && type.bits == 64) {
        return "int64";
    }
    return "unknown";
}

bool MNNBackend::load_model() {
    try {
        interpreter_.reset(MNN::Interpreter::createFromFile(model_path_.c_str()));
        if (!interpreter_) {
            std::cerr << "❌ 创建MNN解释器失败: " << model_path_ << std::endl;
            return false;
        }

        schedule_config_.type = MNN_FORWARD_CPU;
        schedule_config_.numThread = 4;
        backend_config_.precision = MNN::BackendConfig::Precision_High;
        backend_config_.power = MNN::BackendConfig::Power_High;
        backend_config_.memory = MNN::BackendConfig::Memory_Normal;
        schedule_config_.backendConfig = &backend_config_;

        session_ = interpreter_->createSession(schedule_config_);
        if (!session_) {
            std::cerr << "❌ 创建MNN会话失败" << std::endl;
            return false;
        }

        auto inputs_map = interpreter_->getSessionInputAll(session_);
        if (inputs_map.empty()) {
            std::cerr << "❌ 无法获取MNN输入Tensor" << std::endl;
            return false;
        }

        input_name_ = inputs_map.begin()->first;
        input_tensor_device_ = inputs_map.begin()->second;

        input_shape_ = input_tensor_device_->shape();
        if (input_shape_.size() == 4 && input_tensor_device_->getDimensionType() == MNN::Tensor::TENSORFLOW) {
            input_shape_ = {input_shape_[0], input_shape_[3], input_shape_[1], input_shape_[2]};
        }

        input_tensor_host_.reset(new MNN::Tensor(input_tensor_device_, input_tensor_device_->getDimensionType()));
        input_dtype_ = halide_type_to_string(input_tensor_device_->getType());

        auto outputs_map = interpreter_->getSessionOutputAll(session_);
        if (outputs_map.empty()) {
            std::cerr << "❌ 无法获取MNN输出Tensor" << std::endl;
            return false;
        }

        struct OutputInfo {
            std::string name;
            MNN::Tensor* tensor_device;
            std::vector<int> shape;
            halide_type_t dtype;
            std::string dtype_str;
            MNN::Tensor::DimensionType dim_type;
        };

        std::vector<OutputInfo> outputs;
        outputs.reserve(outputs_map.size());

        for (const auto& kv : outputs_map) {
            OutputInfo info;
            info.name = kv.first;
            info.tensor_device = kv.second;
            info.shape = kv.second->shape();
            info.dtype = kv.second->getType();
            info.dtype_str = halide_type_to_string(info.dtype);
            info.dim_type = kv.second->getDimensionType();
            if (info.dim_type == MNN::Tensor::TENSORFLOW && info.shape.size() == 4) {
                info.shape = {info.shape[0], info.shape[3], info.shape[1], info.shape[2]};
            }
            outputs.push_back(std::move(info));
        }

        std::sort(outputs.begin(), outputs.end(),
                  [](const OutputInfo& a, const OutputInfo& b) {
                      int last_a = (a.shape.size() >= 3) ? a.shape.back() : 0;
                      int last_b = (b.shape.size() >= 3) ? b.shape.back() : 0;
                      return last_a > last_b;
                  });

        output_names_.clear();
        output_tensors_device_.clear();
        output_shapes_.clear();
        output_dtypes_.clear();
        output_tensors_host_.clear();

        for (const auto& info : outputs) {
            output_names_.push_back(info.name);
            output_tensors_device_.push_back(info.tensor_device);
            output_shapes_.push_back(info.shape);
            output_dtypes_.push_back(info.dtype_str);
            output_tensors_host_.push_back(std::shared_ptr<MNN::Tensor>(
                new MNN::Tensor(info.tensor_device, info.tensor_device->getDimensionType())));
        }

        std::cout << "✅ MNN模型加载成功" << std::endl;
        std::cout << "   输入名称: " << input_name_ << std::endl;
        std::cout << "   输入形状: [";
        for (size_t i = 0; i < input_shape_.size(); ++i) {
            std::cout << input_shape_[i];
            if (i + 1 != input_shape_.size()) {
                std::cout << ", ";
            }
        }
        std::cout << "]" << std::endl;
        std::cout << "   输入数据类型: " << input_dtype_ << std::endl;
        std::cout << "   输出数量: " << output_names_.size() << std::endl;
        for (size_t idx = 0; idx < output_names_.size(); ++idx) {
            std::cout << "   输出" << (idx + 1) << ": " << output_names_[idx] << ", [";
            for (size_t j = 0; j < output_shapes_[idx].size(); ++j) {
                std::cout << output_shapes_[idx][j];
                if (j + 1 != output_shapes_[idx].size()) {
                    std::cout << ", ";
                }
            }
            std::cout << "], " << output_dtypes_[idx] << std::endl;
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "❌ MNN模型加载失败: " << e.what() << std::endl;
        return false;
    }
}

std::vector<float> MNNBackend::preprocess(const std::string& image_path) {
    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        throw std::runtime_error("无法读取图像: " + image_path);
    }

    auto [processed_img, scale, pad] = _letterbox_opencv(img, {640, 640});
    scale_ = scale;
    pad_ = pad;

    cv::Mat rgb_img;
    cv::cvtColor(processed_img, rgb_img, cv::COLOR_BGR2RGB);

    cv::Mat normalized_img;
    rgb_img.convertTo(normalized_img, CV_32F, 1.0 / 255.0);

    std::vector<float> input_tensor;
    input_tensor.reserve(1 * 3 * 640 * 640);

    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < 640; ++h) {
            for (int w = 0; w < 640; ++w) {
                const cv::Vec3f& pixel = normalized_img.at<cv::Vec3f>(h, w);
                input_tensor.push_back(pixel[c]);
            }
        }
    }

    return input_tensor;
}

std::vector<std::vector<float>> MNNBackend::inference(const std::vector<float>& input_data) {
    try {
        if (!interpreter_ || session_ == nullptr) {
            throw std::runtime_error("MNN会话未初始化");
        }

        std::copy(input_data.begin(), input_data.end(), input_tensor_host_->host<float>());
        input_tensor_device_->copyFromHostTensor(input_tensor_host_.get());
        interpreter_->runSession(session_);

        std::vector<std::vector<float>> outputs;
        outputs.reserve(output_tensors_device_.size());

        for (size_t idx = 0; idx < output_tensors_device_.size(); ++idx) {
            auto* device_tensor = output_tensors_device_[idx];
            auto& host_tensor = output_tensors_host_[idx];

            device_tensor->copyToHostTensor(host_tensor.get());

            size_t element_count = static_cast<size_t>(host_tensor->elementSize());
            if (element_count == 0 && idx < output_shapes_.size()) {
                element_count = 1;
                for (int dim : output_shapes_[idx]) {
                    element_count *= static_cast<size_t>(dim);
                }
            }

            const float* data_ptr = host_tensor->host<float>();
            std::vector<float> output_data(data_ptr, data_ptr + element_count);

            outputs.push_back(std::move(output_data));
        }

        return outputs;

    } catch (const std::exception& e) {
        throw std::runtime_error("MNN推理失败: " + std::string(e.what()));
    }
}

std::vector<Detection> MNNBackend::postprocess(const std::vector<std::vector<float>>& output_data,
                                               float conf_threshold,
                                               float iou_threshold,
                                               std::string format_type,
                                               std::vector<int> strides) {
    return _apply_nms(output_data, scale_, pad_, conf_threshold, iou_threshold, format_type, strides);
}

void MNNBackend::cleanup() {
    if (interpreter_ && session_) {
        interpreter_->releaseSession(session_);
        session_ = nullptr;
    }
    interpreter_.reset();
    input_tensor_device_ = nullptr;
    input_tensor_host_.reset();
    output_tensors_device_.clear();
    output_tensors_host_.clear();
    std::cout << "MNN资源已清理" << std::endl;
}

} // namespace yolov8_inference
