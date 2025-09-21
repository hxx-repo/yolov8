#pragma once

#include "yolo_inference.hpp"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model.h"

namespace yolov8_inference {

// TensorFlow Lite后端 - 完全对齐Python的TFLiteBackend
class TFLiteBackend : public InferenceBackend {
public:
    TFLiteBackend(const std::string& model_path) : InferenceBackend(model_path) {}
    ~TFLiteBackend() override = default;
    
    // 完全对齐Python接口
    bool load_model() override;
    std::vector<float> preprocess(const std::string& image_path) override;
    std::vector<std::vector<float>> inference(const std::vector<float>& input_data) override;
    std::vector<Detection> postprocess(const std::vector<std::vector<float>>& output_data, 
                                      float conf_threshold = 0.25f, 
                                      float iou_threshold = 0.45f,
                                      std::string format_type = "NHWC",
                                      std::vector<int> strides = {8, 16, 32}) override;
    void cleanup() override;

private:
    // 完全对齐Python版本的成员变量 - 使用mobilenetv2风格
    std::unique_ptr<tflite::FlatBufferModel> model_;
    std::unique_ptr<tflite::Interpreter> interpreter_;
    const TfLiteTensor* input_details_ = nullptr;
    std::vector<const TfLiteTensor*> output_details_;  // YOLOv8有三个输出
};

} // namespace yolov8_inference