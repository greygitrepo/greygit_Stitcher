#ifndef __YOLO_DETECTION_HPP__
#define __YOLO_DETECTION_HPP__

#include <string>
#include "yolo.hpp"

namespace perception{

class YOLODetection
{
public:
    YOLODetection();
    virtual ~YOLODetection() = default;

public:
    void Initialize(std::string model_path, float f_confidence_threshold, bool b_use_cuda);

    inline int GetClassNum() { return classes_num_; }

    DetectionInfos_with_bbox_t Detection(cv::Mat& frame);
private:
    std::unique_ptr<YoloONNX> yolo_;
    int classes_num_;
};

} // namespace perception

# endif // __YOLO_DETECTION_HPP__