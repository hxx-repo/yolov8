#pragma once

#include "yolo_inference.hpp"
#include <onnxruntime_cxx_api.h>

namespace yolov8_inference {

// ONNX Runtime后端 - 完全对齐Python的ONNXBackend
class ONNXBackend : public InferenceBackend {
public:
    ONNXBackend(const std::string& model_path) : InferenceBackend(model_path) {}
    ~ONNXBackend() override = default;
    
    // 完全对齐Python接口
    bool load_model() override;
    std::vector<float> preprocess(const std::string& image_path) override;
    std::vector<std::vector<float>> inference(const std::vector<float>& input_data) override;
    std::vector<Detection> postprocess(const std::vector<std::vector<float>>& output_data, 
                                      float conf_threshold = 0.25f, 
                                      float iou_threshold = 0.45f,
                                      std::string format_type = "NCHW",
                                      std::vector<int> strides = {8, 16, 32}) override;
    void cleanup() override;

private:
    // ONNX Runtime需要env在session生命周期内存在
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
};

} // namespace yolov8_inference