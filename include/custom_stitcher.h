#pragma once
#include "config.h"
#include "scale_cache.h"
#include "data_cache.h"
#include "camera_cache.h"
#include "warping_engine.h"
#include "exposure_seam.h"
#include "composer.h"
#include <opencv2/stitching.hpp>

class CustomStitcher
{
public:
    static cv::Stitcher::Status composePanoramaAccurate(const std::vector<cv::Mat> &images,
                                                        const std::vector<cv::detail::CameraParams> &cameras,
                                                        const StitchConfig &cfg,
                                                        cv::Mat &pano_out);
};