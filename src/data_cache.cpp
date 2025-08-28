#include "data_cache.h"

DataCache::DataCache(std::string path) : path_(std::move(path)) {}

void DataCache::save(const std::vector<cv::Point> &corners,
                     const std::vector<cv::UMat> &images_warped,
                     const std::vector<cv::UMat> &masks_warped,
                     const std::vector<cv::Size> &sizes) const
{
    cv::FileStorage fs(path_, cv::FileStorage::WRITE);
    fs << "corners" << "[";
    for (const auto &p : corners)
        fs << p;
    fs << "]";
    fs << "sizes" << "[";
    for (const auto &s : sizes)
        fs << s;
    fs << "]";
    fs << "images_warped" << "[";
    for (const auto &u : images_warped)
        fs << u.getMat(cv::ACCESS_READ);
    fs << "]";
    fs << "masks_warped" << "[";
    for (const auto &u : masks_warped)
        fs << u.getMat(cv::ACCESS_READ);
    fs << "]";
}

bool DataCache::load(std::vector<cv::Point> &corners,
                     std::vector<cv::UMat> &images_warped,
                     std::vector<cv::UMat> &masks_warped,
                     std::vector<cv::Size> &sizes) const
{
    cv::FileStorage fs(path_, cv::FileStorage::READ);
    if (!fs.isOpened())
        return false;
    corners.clear();
    sizes.clear();
    images_warped.clear();
    masks_warped.clear();
    cv::FileNode n = fs["corners"];
    if (n.empty())
        return false;
    for (auto it = n.begin(); it != n.end(); ++it)
    {
        cv::Point p;
        *it >> p;
        corners.push_back(p);
    }
    n = fs["sizes"];
    if (n.empty())
        return false;
    for (auto it = n.begin(); it != n.end(); ++it)
    {
        cv::Size s;
        *it >> s;
        sizes.push_back(s);
    }
    n = fs["images_warped"];
    for (auto it = n.begin(); it != n.end(); ++it)
    {
        cv::Mat m;
        *it >> m;
        if (!m.empty())
            images_warped.push_back(m.getUMat(cv::ACCESS_READ));
    }
    n = fs["masks_warped"];
    for (auto it = n.begin(); it != n.end(); ++it)
    {
        cv::Mat m;
        *it >> m;
        if (!m.empty())
            masks_warped.push_back(m.getUMat(cv::ACCESS_READ));
    }
    return true;
}