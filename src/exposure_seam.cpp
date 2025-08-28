#include "exposure_seam.h"
#include "timing.h"

void ExposureSeam::run(const std::vector<cv::Mat> &images,
                       std::vector<cv::Point> &corners,
                       std::vector<cv::UMat> &images_warped,
                       std::vector<cv::UMat> &masks_warped,
                       cv::Ptr<cv::detail::ExposureCompensator> &compensator)
{
    Stopwatch sw("exposure+seam(detail)");
    compensator->feed(corners, images_warped, masks_warped); sw.lap("compensator feed");
    for (size_t i = 0; i < images.size(); ++i)
    { compensator->apply((int)i, corners[i], images_warped[i], masks_warped[i]); sw.lap("compensator apply "+std::to_string(i)); }
    std::vector<cv::UMat> images_warped_f(images.size());
    for (size_t i = 0; i < images.size(); ++i)
    { images_warped[i].convertTo(images_warped_f[i], CV_32F); }
    cv::Ptr<cv::detail::SeamFinder> seam_finder = cv::makePtr<cv::detail::GraphCutSeamFinder>(cv::detail::GraphCutSeamFinderBase::COST_COLOR);
    seam_finder->find(images_warped_f, corners, masks_warped); sw.lap("seam find");
   sw.total();
}