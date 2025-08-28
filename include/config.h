#pragma once
#include <opencv2/stitching.hpp>
#include <opencv2/stitching/warpers.hpp>
#include <opencv2/imgproc.hpp> // cv::InterpolationFlags 정의


struct StitchConfig
{
    cv::Ptr<cv::WarperCreator> warper_creator; // e.g., makePtr<cv::SphericalWarper>()
    int blender_band_count;                    // for MultiBandBlender
    bool use_multiband;                        // true: MultiBand, false: Feather
    double registr_resol;                      // for prepareImagesAndScales
    double seam_resol;                         // for prepareImagesAndScales
    double compose_resol;                      // pixels ~ sqrt(MPx) formula (<=0 means original-ish)
    cv::InterpolationFlags interp_flags;

    static StitchConfig defaultConfig()
    {
        StitchConfig cfg;
        cfg.warper_creator = cv::makePtr<cv::SphericalWarper>();
        cfg.blender_band_count = 5;
        cfg.use_multiband = true;
        cfg.registr_resol = 0.6;
        cfg.seam_resol = 1.0;   // more detail for seam
        cfg.compose_resol = -1; // original
        cfg.interp_flags  = cv::INTER_LINEAR;
        return cfg;
    }
};