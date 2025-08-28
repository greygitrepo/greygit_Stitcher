#include "camera_cache.h"
#include <opencv2/core.hpp>
#include <filesystem>

CameraCache::CameraCache(std::string path) : path_(std::move(path)) {}

bool CameraCache::load(std::vector<cv::detail::CameraParams> &cams, std::vector<int> &indices) const
{
    if (!std::filesystem::exists(path_))
        return false;
    cv::FileStorage fs(path_, cv::FileStorage::READ);
    int count = 0;
    fs["camera_count"] >> count;
    cams.resize(count);
    for (int i = 0; i < count; ++i)
    {
        fs["camera_" + std::to_string(i) + "_R"] >> cams[i].R;
        fs["camera_" + std::to_string(i) + "_focal"] >> cams[i].focal;
        fs["camera_" + std::to_string(i) + "_ppx"] >> cams[i].ppx;
        fs["camera_" + std::to_string(i) + "_ppy"] >> cams[i].ppy;
        fs["camera_" + std::to_string(i) + "_aspect"] >> cams[i].aspect;
        cv::Mat K;
        fs["camera_" + std::to_string(i) + "_K"] >> K;
        if (!K.empty())
        {
            cams[i].focal = K.at<double>(0, 0);
            cams[i].ppx = K.at<double>(0, 2);
            cams[i].ppy = K.at<double>(1, 2);
        }
    }
    fs["indices"] >> indices;
    return true;
}

void CameraCache::save(const std::vector<cv::detail::CameraParams> &cams, const std::vector<int> &indices) const
{
    cv::FileStorage fs(path_, cv::FileStorage::WRITE);
    fs << "camera_count" << (int)cams.size();
    for (size_t i = 0; i < cams.size(); ++i)
    {
        fs << ("camera_" + std::to_string(i) + "_R") << cams[i].R;
        fs << ("camera_" + std::to_string(i) + "_focal") << cams[i].focal;
        fs << ("camera_" + std::to_string(i) + "_ppx") << cams[i].ppx;
        fs << ("camera_" + std::to_string(i) + "_ppy") << cams[i].ppy;
        fs << ("camera_" + std::to_string(i) + "_aspect") << cams[i].aspect;
        fs << ("camera_" + std::to_string(i) + "_K") << cams[i].K();
    }
    fs << "indices" << indices;
}