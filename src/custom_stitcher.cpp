#include "custom_stitcher.h"
#include "timing.h"

cv::Stitcher::Status CustomStitcher::composePanoramaAccurate(const std::vector<cv::Mat> &images,
                                                             const std::vector<cv::detail::CameraParams> &cameras,
                                                             const StitchConfig &cfg,
                                                             cv::Mat &pano_out)
{
    TIME_BLOCK("composePanoramaAccurate(total)");
    double work_scale = 1.0;
    float seam_work_aspect = 1.0f;
    float warped_image_scale = 1.0f;
    std::vector<cv::UMat> imgs(images.size());
    std::vector<cv::Size> full_img_sizes(images.size());
    std::vector<cv::Point> corners(images.size());
    std::vector<cv::UMat> images_warped(images.size());
    std::vector<cv::UMat> masks_warped(images.size());
    std::vector<cv::Size> sizes(images.size());
    std::vector<cv::UMat> masks(images.size());

    ScaleParams sp;
    ScaleCache scaleCache;
    if (!scaleCache.load(sp))
    {
        ScopedTimer t_scale("prepareImagesAndScales");
        ScaleCache::prepareImagesAndScales(images, work_scale, seam_work_aspect, imgs, full_img_sizes, cfg.registr_resol, cfg.seam_resol);
        warped_image_scale = ScaleCache::estimateFocalScale(cameras);
        sp = {work_scale, seam_work_aspect, warped_image_scale};
        scaleCache.save(sp);
    }
    else
    {
        ScopedTimer t_scale("prepareImagesAndScales(cache-hit)");
        ScaleCache::prepareImagesAndScales(images, work_scale, seam_work_aspect, imgs, full_img_sizes, cfg.registr_resol, cfg.seam_resol);

        work_scale = sp.work_scale;
        seam_work_aspect = sp.seam_work_aspect;
        warped_image_scale = sp.warped_image_scale;
    }

    cv::Ptr<cv::detail::RotationWarper> warper = cfg.warper_creator->create(float(warped_image_scale * seam_work_aspect));
    cv::Ptr<cv::detail::ExposureCompensator> compensator = cv::detail::ExposureCompensator::createDefault(cv::detail::ExposureCompensator::GAIN_BLOCKS);

    DataCache dataCache;
    if (!dataCache.load(corners, images_warped, masks_warped, sizes))
    {
        {
            ScopedTimer t_warp("warpImages");
            WarpingEngine::warpImages(images, imgs, cameras, seam_work_aspect, warper, cfg.interp_flags, corners, images_warped, masks_warped, sizes, masks);
        }
        {
            ScopedTimer t_seam("exposure+seam");
            ExposureSeam::run(images, corners, images_warped, masks_warped, compensator);
        }
        dataCache.save(corners, images_warped, masks_warped, sizes);
    }
    else
    {
        compensator->feed(corners, images_warped, masks_warped);
    }

    {
        ScopedTimer t_comp("compose+blend");
        Composer::composeAndBlendImages(imgs, full_img_sizes, cameras, corners, sizes, cfg.warper_creator, pano_out, warped_image_scale, work_scale, cfg.compose_resol, cfg.interp_flags, compensator, masks_warped, cfg);
    }
    return cv::Stitcher::OK;
}