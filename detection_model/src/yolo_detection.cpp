#include <opencv2/opencv.hpp>

#include "yolo_detection.hpp"

namespace perception{
YOLODetection::YOLODetection() :
    yolo_(std::make_unique<YoloONNX>())
{}

void YOLODetection::Initialize(std::string model_path, float f_confidence_threshold, bool b_use_cuda)
{
    bool bInit = yolo_->Initialize(model_path, f_confidence_threshold, b_use_cuda);
    
    classes_num_ = yolo_->GetClassCount();
    
    int dummy_cnt = 10;
    for(int i = 0; i < dummy_cnt; ++i)
    {
        cv::Mat test_mat(100, 100, CV_8UC3, cv::Scalar(0, 0, 0));
        yolo_->Forward(test_mat);
    }
}

DetectionInfos_with_bbox_t YOLODetection::Detection(cv::Mat& frame)
{
    std::vector<DetectionInfo_t> detections = yolo_->Forward(frame);

    // if (!detections.size())
    // {
    //     DetectionInfo_t d_info;
    //     d_info.n_object_id = classes_num_; // None
    //     d_info.box_info = BBox_t(0, 0, frame.cols, frame.rows);

    //     detections.emplace_back(d_info);
    // }

    DetectionInfos_with_bbox_t detections_with_bbox;

    if (!detections.empty()) {
        // std::cout << "detections are not empty" << std::endl;
        std::vector<int> bbox = {(int)detections[0].box_info.x1,
                                 (int)detections[0].box_info.y1,
                                 (int)(detections[0].box_info.x2 - detections[0].box_info.x1),
                                 (int)(detections[0].box_info.y2 - detections[0].box_info.y1)};

        detections_with_bbox.bbox = bbox;
    }
    else {
        // std::cout << "detections are empty" << std::endl;
        detections_with_bbox.bbox = std::vector<int>();
    }
    detections_with_bbox.detections = std::move(detections);

    return detections_with_bbox;
}

} // namespace perception