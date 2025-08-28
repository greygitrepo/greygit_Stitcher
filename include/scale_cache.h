#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/stitching/detail/camera.hpp>
#include <string>
#include <vector>

struct ScaleParams
{
    double work_scale{};
    float seam_work_aspect{};
    float warped_image_scale{};
};

class ScaleCache
{
public:
    explicit ScaleCache(std::string path = "scales.txt");
    bool load(ScaleParams &p) const;
    void save(const ScaleParams &p) const;

    static void prepareImagesAndScales(const std::vector<cv::Mat> &images,
                                       double &work_scale,
                                       float &seam_work_aspect,
                                       std::vector<cv::UMat> &imgs,
                                       std::vector<cv::Size> &full_img_sizes,
                                       double registr_resol,
                                       double seam_est_resol);

    static float estimateFocalScale(const std::vector<cv::detail::CameraParams> &cameras);

private:
    std::string path_;
};