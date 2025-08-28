#pragma once
#include <opencv2/stitching/detail/camera.hpp>
#include <string>
#include <vector>

class CameraCache
{
public:
    explicit CameraCache(std::string path = "camera_params.yml");
    bool load(std::vector<cv::detail::CameraParams> &cams, std::vector<int> &indices) const;
    void save(const std::vector<cv::detail::CameraParams> &cams, const std::vector<int> &indices) const;

private:
    std::string path_;
};