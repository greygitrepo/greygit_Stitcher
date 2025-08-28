#ifndef __YOLO_HPP__
#define __YOLO_HPP__

#include "onnxruntime/onnxruntime_cxx_api.h"
#include "onnxruntime/cpu_provider_factory.h"
#include <deque>

namespace perception {

enum class YOLO_MODEL_VERSION_OUTPUT_STYLE {
    YOLOV6,
    YOLOV8_V5
};

struct BBox_t
{
    float x1, y1, x2, y2;
    BBox_t()
    {
        x1 = -1; y1 = -1; x2 = -1; y2 = -1;
    }
    BBox_t(float _x1, float _y1, float _x2, float _y2)
    {
        x1 = _x1;
        y1 = _y1;
        x2 = _x2;
        y2 = _y2;
    }
};

struct DetectionInfo_t
{
    int n_object_id = -1;
    BBox_t box_info;
    // // box_info의 center point(tracking point)
    // std::tuple<int, int> center_point;
    // std::deque<std::tuple<int, int>> tracking_points;
    float f_prob;

    DetectionInfo_t()
    {
        n_object_id = -1;
        box_info = BBox_t();
        f_prob = -1.f;
    }

    DetectionInfo_t(int obj_id, BBox_t box, float prob)
    {
        n_object_id = obj_id;
        box_info = box;
        f_prob = prob;
    }
};

struct DetectionInfos_with_bbox_t
{
    std::vector<DetectionInfo_t> detections;
    std::vector<int> bbox;

    void Clear()
    {
        detections.clear();
        bbox.clear();
    }
};

class YoloONNX
{
public:
    YoloONNX();
    virtual ~YoloONNX(); 

public:
    bool Initialize(std::string model_path, float f_confidence_threshold, bool b_use_cuda, size_t gpu_memory_limit = 0, int gpu_id = 0);
    std::vector<DetectionInfo_t> Forward(const cv::Mat& frame);

    bool IsInit();
    void Destroy();

    int GetClassCount();

private:
    bool b_is_init_;
    bool b_use_cuda_;

    float f_confidence_threshold_;
private:
    float *h_input = nullptr;

    // Get input dimension size
    std::string input_binding_name = "images"; // input
    std::string output_name = "classes";
    int inputIndex, outputIndex;
    size_t input_width = 0, input_height = 0, batch_size = 1;
    // Yolov6 1x8400x85 //  85=5+80=cxcy+cwch+obj_conf+cls_conf //https://github.com/DefTruth/lite.ai.toolkit/blob/1267584d5dae6269978e17ffd5ec29da496e503e/lite/ort/cv/yolov6.cpp#L97
    // Yolov8/yolov5 1x84x8400
    size_t out_dim = 8400;
    size_t out_class_number = 80; /*for COCO*/
    size_t out_box_struct_number = 4; // https://github.com/ultralytics/yolov3/issues/750#issuecomment-569783354
    size_t input_tensor_size = 0;
    size_t output_tensor_size = 0;

    const float nms = 0.4;

    YOLO_MODEL_VERSION_OUTPUT_STYLE yolo_model_version;

private:
    Ort::Session* p_session = nullptr;

    std::vector<std::string> input_node_names;
    std::vector<std::string> output_node_names;

    Ort::Env* p_env = nullptr;
};

} // namespace perception

# endif // __YOLO_HPP__