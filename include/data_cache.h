#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

class DataCache
{
public:
    explicit DataCache(std::string path = "data.yml");
    void save(const std::vector<cv::Point> &corners,
              const std::vector<cv::UMat> &images_warped,
              const std::vector<cv::UMat> &masks_warped,
              const std::vector<cv::Size> &sizes) const;
    bool load(std::vector<cv::Point> &corners,
              std::vector<cv::UMat> &images_warped,
              std::vector<cv::UMat> &masks_warped,
              std::vector<cv::Size> &sizes) const;

private:
    std::string path_;
};