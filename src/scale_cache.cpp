#include "scale_cache.h"
#include "timing.h"
#include <algorithm>
#include <cmath>
#include <fstream>

ScaleCache::ScaleCache(std::string path) : path_(std::move(path)) {}

bool ScaleCache::load(ScaleParams &p) const
{
    std::ifstream ifs(path_);
    if (!ifs)
        return false;
    ifs >> p.work_scale >> p.seam_work_aspect >> p.warped_image_scale;
    return true;
}

void ScaleCache::save(const ScaleParams &p) const
{
    std::ofstream ofs(path_);
    ofs << p.work_scale << " " << p.seam_work_aspect << " " << p.warped_image_scale << " ";
}

void ScaleCache::prepareImagesAndScales(const std::vector<cv::Mat> &images,
                                        double &work_scale,
                                        float &seam_work_aspect,
                                        std::vector<cv::UMat> &imgs,
                                        std::vector<cv::Size> &full_img_sizes,
                                        double registr_resol,
                                        double seam_est_resol)
{
    ScopedTimer t("prepareImagesAndScales(total)");
    bool is_work_scale_set = false, is_seam_scale_set = false;
    double seam_scale = 1.0;
    for (size_t i = 0; i < images.size(); ++i)
    {
        images[i].copyTo(imgs[i]);
        full_img_sizes[i] = images[i].size();
        if (!is_work_scale_set)
        {
            work_scale = std::min(1.0, std::sqrt(registr_resol * 1e6 / full_img_sizes[i].area()));
            is_work_scale_set = true;
        }
        if (!is_seam_scale_set)
        {
            seam_scale = std::min(1.0, std::sqrt(seam_est_resol * 1e6 / full_img_sizes[i].area()));
            seam_work_aspect = static_cast<float>(seam_scale / work_scale);
            is_seam_scale_set = true;
        }
    }
}

float ScaleCache::estimateFocalScale(const std::vector<cv::detail::CameraParams> &cameras)
{
    std::vector<double> focals;
    focals.reserve(cameras.size());
    for (const auto &c : cameras)
        focals.push_back(c.focal);
    std::sort(focals.begin(), focals.end());
    if (focals.empty())
        return 1.f;
    return (focals.size() % 2) ? static_cast<float>(focals[focals.size() / 2])
                               : static_cast<float>((focals[focals.size() / 2 - 1] + focals[focals.size() / 2]) * 0.5);
}