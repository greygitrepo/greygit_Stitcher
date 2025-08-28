#pragma once
#include "config.h"
#include <opencv2/stitching/warpers.hpp>
#include <opencv2/stitching/detail/blenders.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/camera.hpp>
#include <opencv2/core.hpp>
#include <vector>

class Composer
{
public:
    static void composeAndBlendImages(const std::vector<cv::UMat> &imgs,
                                      const std::vector<cv::Size> &full_img_sizes,
                                      const std::vector<cv::detail::CameraParams> &cameras,
                                      std::vector<cv::Point> &corners,
                                      std::vector<cv::Size> &sizes,
                                      cv::Ptr<cv::WarperCreator> warper_creator,
                                      cv::Mat &pano_out,
                                      float warped_image_scale,
                                      double work_scale,
                                      double compose_resol,
                                      int interp_flags,
                                      cv::Ptr<cv::detail::ExposureCompensator> &compensator,
                                      const std::vector<cv::UMat> &masks_warped,
                                      const StitchConfig &cfg);
};