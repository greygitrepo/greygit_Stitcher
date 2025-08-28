#pragma once
#include <opencv2/stitching/detail/warpers.hpp>
#include <opencv2/stitching/detail/camera.hpp>
#include <opencv2/core.hpp>
#include <vector>

class WarpingEngine
{
public:
    static void warpImages(const std::vector<cv::Mat> &images,
                           const std::vector<cv::UMat> &imgs,
                           const std::vector<cv::detail::CameraParams> &cameras,
                           float seam_work_aspect,
                           const cv::Ptr<cv::detail::RotationWarper> &warper,
                           int interp_flags,
                           std::vector<cv::Point> &corners,
                           std::vector<cv::UMat> &images_warped,
                           std::vector<cv::UMat> &masks_warped,
                           std::vector<cv::Size> &sizes,
                           std::vector<cv::UMat> &masks);
};