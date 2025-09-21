#pragma once

#include "yolo_inference.hpp"
#include <ncnn/net.h>

namespace yolov8_inference {

// NCNN后端实现 - 完全对齐mobilenetv2的NCNNBackend
class NCNNBackend : public InferenceBackend {
public:
    NCNNBackend(const std::string& model_path);
    ~NCNNBackend() override = default;
    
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
    // 完全对齐mobilenetv2版本：只有net一个成员变量
    ncnn::Net net_;
};

} // namespace yolov8_inference