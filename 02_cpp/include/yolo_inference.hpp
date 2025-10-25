#pragma once

#include <memory>
#include <string>
#include <vector>
#include <map>
#include <opencv2/opencv.hpp>

namespace yolov8_inference {

// 检测结果结构体
struct Detection {
    float x1, y1, x2, y2;      // 边界框坐标
    float confidence;          // 置信度
    int class_id;             // 类别ID
    std::string class_name;   // 类别名称
};

// 推理后端基类 - 完全对齐Python的InferenceBackend
class InferenceBackend {
public:
    InferenceBackend(const std::string& model_path) : model_path_(model_path) {}
    virtual ~InferenceBackend() = default;
    
    // 完全对齐Python接口
    virtual bool load_model() = 0;
    virtual std::vector<float> preprocess(const std::string& image_path) = 0;
    virtual std::vector<std::vector<float>> inference(const std::vector<float>& input_data) = 0;
    virtual std::vector<Detection> postprocess(const std::vector<std::vector<float>>& output_data, 
                                              float conf_threshold = 0.25f, 
                                              float iou_threshold = 0.45f,
                                              std::string format_type = "NCHW",
                                              std::vector<int> strides = {8, 16, 32}) = 0;
    virtual void cleanup() = 0;
    
    // 对齐Python的_letterbox_opencv方法
    std::tuple<cv::Mat, float, std::pair<int, int>> _letterbox_opencv(const cv::Mat& img, 
                                                                     std::pair<int, int> new_shape = {640, 640},
                                                                     cv::Scalar color = cv::Scalar(114, 114, 114));
    
    // 对齐Python的_apply_nms方法
    std::vector<Detection> _apply_nms(const std::vector<std::vector<float>>& outputs, 
                                     float scale, 
                                     std::pair<int, int> pad,
                                     float conf_threshold = 0.25f, 
                                     float iou_threshold = 0.45f,
                                     std::string format_type = "NCHW",
                                     std::vector<int> strides = {8, 16, 32});
    
    // 对齐Python的_get_class_names方法
    std::map<int, std::string> _get_class_names();

protected:
    // 完全对齐Python版本的成员变量 - 使用mobilenetv2风格（下划线结尾）
    std::string model_path_;
    std::string input_name_;
    std::vector<std::string> output_names_;
    std::vector<int> input_shape_;
    std::vector<std::vector<int>> output_shapes_;
    std::string input_dtype_;
    std::vector<std::string> output_dtypes_;
    
    // 对齐Python：保存preprocess的变换参数
    float scale_ = 1.0f;
    std::pair<int, int> pad_ = {0, 0};
};

// 工厂模式创建后端 - 对齐mobilenetv2
class BackendFactory {
public:
    enum class BackendType {
        TFLITE,           
        ONNX_RUNTIME,     
        TENSORRT_FP32,    
        TENSORRT_FP16,    
        TENSORRT_INT8,    
        NCNN,             
        NCNN_INT8_QUANT,
        MNN,
        MNN_INT8
    };
    
    static std::unique_ptr<InferenceBackend> CreateBackend(BackendType backend_type, const std::string& model_path);
    static std::string BackendTypeToString(BackendType backend_type);
};

// Benchmark结果
struct BenchmarkResult {
    std::vector<double> inference_times;
    std::vector<Detection> detections;
    double preprocess_time;
    double postprocess_time;
};

// 对齐Python的benchmark_model函数
BenchmarkResult benchmark_model(InferenceBackend& backend,
                               const std::string& image_path,
                               int test_runs = 20);


} // namespace yolov8_inference
