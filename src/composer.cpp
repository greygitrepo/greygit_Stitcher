#include "composer.h"
#include "timing.h"
#include <opencv2/imgproc.hpp>

static cv::Ptr<cv::detail::Blender> makeBlenderFromConfig(const StitchConfig &cfg)
{
    if (cfg.use_multiband)
    {
        auto b = cv::makePtr<cv::detail::MultiBandBlender>(false);
        b->setNumBands(std::max(1, cfg.blender_band_count));
        return b;
    }
    else
    {
        auto b = cv::makePtr<cv::detail::FeatherBlender>();
        b->setSharpness(0.02f);
        return b;
    }
}

void Composer::composeAndBlendImages(const std::vector<cv::UMat> &imgs,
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
                                     const StitchConfig &cfg)
{
    Stopwatch sw("compose+blend(detail)");
    cv::UMat img_warped, img_warped_s, dilated_mask, seam_mask, mask, mask_warped;
    double compose_work_aspect = 1.0, compose_scale = 1.0;
    bool is_compose_scale_set = false, blender_prepared = false;
    std::vector<cv::detail::CameraParams> cams_scaled(cameras);
    auto blender = makeBlenderFromConfig(cfg);
    cv::Ptr<cv::detail::RotationWarper> warper;
    double compose_resol_ = (compose_resol > 0) ? compose_resol : 1.0;

    for (size_t img_idx = 0; img_idx < imgs.size(); ++img_idx)
    {
        cv::UMat full_img = imgs[img_idx], img;
        if (!is_compose_scale_set)
        {
            if (compose_resol_ > 0)
                compose_scale = std::min(1.0, std::sqrt(compose_resol_ * 1e6 / full_img.size().area()));
            is_compose_scale_set = true;
            compose_work_aspect = compose_scale / work_scale;
            float warp_scale = static_cast<float>(warped_image_scale * compose_work_aspect);
            warper = warper_creator->create(warp_scale);
            sw.lap("compose-scale + warper-create");
            for (size_t i = 0; i < imgs.size(); ++i)
            {
                cams_scaled[i].ppx *= compose_work_aspect;
                cams_scaled[i].ppy *= compose_work_aspect;
                cams_scaled[i].focal *= compose_work_aspect;
                cv::Size sz = full_img_sizes[i];
                if (std::abs(compose_scale - 1) > 1e-1)
                {
                    sz.width = cvRound(sz.width * compose_scale);
                    sz.height = cvRound(sz.height * compose_scale);
                }
                cv::Mat K;
                cams_scaled[i].K().convertTo(K, CV_32F);
                cv::Rect roi = warper->warpRoi(sz, K, cams_scaled[i].R);
                corners[i] = roi.tl();
                sizes[i] = roi.size();
            }
            sw.lap("ROI compute (all)");
        }
        if (std::abs(compose_scale - 1) > 1e-1)
            cv::resize(full_img, img, cv::Size(), compose_scale, compose_scale, cv::INTER_LINEAR_EXACT);
        else
            img = full_img;
        cv::Size img_size = img.size();
        cv::Mat K;
        cams_scaled[img_idx].K().convertTo(K, CV_32F);
        warper->warp(img, K, cameras[img_idx].R, interp_flags, cv::BORDER_REFLECT, img_warped); sw.lap("warp image "+std::to_string(img_idx));
        mask.create(img_size, CV_8U);
        mask.setTo(cv::Scalar::all(255));
        warper->warp(mask, K, cameras[img_idx].R, cv::INTER_NEAREST, cv::BORDER_CONSTANT, mask_warped); sw.lap("warp mask "+std::to_string(img_idx));
        compensator->apply((int)img_idx, corners[img_idx], img_warped, mask_warped); sw.lap("exposure apply "+std::to_string(img_idx));
        img_warped.convertTo(img_warped_s, CV_16S);
        cv::dilate(masks_warped[img_idx], dilated_mask, cv::Mat());
        cv::resize(dilated_mask, seam_mask, mask_warped.size(), 0, 0, cv::INTER_LINEAR_EXACT);
        cv::bitwise_and(seam_mask, mask_warped, mask_warped); sw.lap("seam refine "+std::to_string(img_idx));
        if (!blender_prepared)
        {
            blender->prepare(corners, sizes);
            blender_prepared = true;
            sw.lap("blender prepare");
        }
        blender->feed(img_warped_s, mask_warped, corners[img_idx]); sw.lap("blender feed "+std::to_string(img_idx));
    }
    cv::UMat result, result_mask;
    blender->blend(result, result_mask); sw.lap("blender blend");
    sw.total();
    result.copyTo(pano_out);
}