#pragma once
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/core.hpp>
#include <vector>

class ExposureSeam
{
public:
    static void run(const std::vector<cv::Mat> &images,
                    std::vector<cv::Point> &corners,
                    std::vector<cv::UMat> &images_warped,
                    std::vector<cv::UMat> &masks_warped,
                    cv::Ptr<cv::detail::ExposureCompensator> &compensator);
};