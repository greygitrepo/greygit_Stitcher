#include "warping_engine.h"
#include "timing.h"

void WarpingEngine::warpImages(const std::vector<cv::Mat> &images,
                               const std::vector<cv::UMat> &imgs,
                               const std::vector<cv::detail::CameraParams> &cameras,
                               float seam_work_aspect,
                               const cv::Ptr<cv::detail::RotationWarper> &warper,
                               int interp_flags,
                               std::vector<cv::Point> &corners,
                               std::vector<cv::UMat> &images_warped,
                               std::vector<cv::UMat> &masks_warped,
                               std::vector<cv::Size> &sizes,
                               std::vector<cv::UMat> &masks)
{
    ScopedTimer t("warpImages(total)");
    for (size_t i = 0; i < images.size(); ++i)
    {
        masks[i].create(images[i].size(), CV_8U);
        masks[i].setTo(cv::Scalar::all(255));
    }
    for (size_t i = 0; i < images.size(); ++i)
    {
        cv::Mat K;
        cameras[i].K().convertTo(K, CV_32F);
        K.at<float>(0, 0) *= seam_work_aspect;
        K.at<float>(1, 1) *= seam_work_aspect;
        K.at<float>(0, 2) *= seam_work_aspect;
        K.at<float>(1, 2) *= seam_work_aspect;
        corners[i] = warper->warp(imgs[i], K, cameras[i].R, interp_flags, cv::BORDER_REFLECT, images_warped[i]); 
        warper->warp(masks[i], K, cameras[i].R, cv::INTER_NEAREST, cv::BORDER_CONSTANT, masks_warped[i]);
        sizes[i] = images_warped[i].size();
    }
}