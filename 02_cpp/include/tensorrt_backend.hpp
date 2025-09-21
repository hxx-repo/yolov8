#pragma once

#include "yolo_inference.hpp"
#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <memory>

namespace yolov8_inference {

// TensorRT后端 - 完全对齐mobilenetv2的TensorRTBackend
class TensorRTBackend : public InferenceBackend {
public:
    TensorRTBackend(const std::string& model_path) : InferenceBackend(model_path) {}
    ~TensorRTBackend() override;
    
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
    // 完全对齐mobilenetv2：engine, context, 和GPU内存缓冲区
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    
    // GPU内存缓冲区 - 适配YOLOv8的三个输出
    void* d_input_ = nullptr;
    std::vector<void*> d_outputs_;  // YOLOv8有三个输出
    
};

// TensorRT Logger - 完全对齐mobilenetv2
class TensorRTLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override;
};

} // namespace yolov8_inference