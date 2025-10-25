#pragma once

#include "yolo_inference.hpp"
#include <MNN/Interpreter.hpp>

namespace yolov8_inference {

// MNN后端实现 - 完全对齐Python的MNNBackend
class MNNBackend : public InferenceBackend {
public:
    explicit MNNBackend(const std::string& model_path);
    ~MNNBackend() override;
    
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
    std::string halide_type_to_string(const halide_type_t& type) const;
    
    std::shared_ptr<MNN::Interpreter> interpreter_;
    MNN::Session* session_ = nullptr;
    MNN::Tensor* input_tensor_device_ = nullptr;
    std::shared_ptr<MNN::Tensor> input_tensor_host_;
    std::vector<MNN::Tensor*> output_tensors_device_;
    std::vector<std::shared_ptr<MNN::Tensor>> output_tensors_host_;
    
    MNN::ScheduleConfig schedule_config_;
    MNN::BackendConfig backend_config_;
};

} // namespace yolov8_inference

