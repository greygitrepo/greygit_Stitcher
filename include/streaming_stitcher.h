#pragma once
#include "config.h"
#include "scale_cache.h"
#include "data_cache.h"
#include "camera_cache.h"
#include <opencv2/stitching/detail/warpers.hpp>
#include <opencv2/stitching/detail/blenders.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>

// Streaming stitcher: 1회 초기화 후 프레임 반복 처리
class StreamingStitcher {
public:
    struct Options {
        bool   static_seam = true;     // 시임을 첫 키프레임에서만 계산해 고정
        int    keyframe_period = 0;    // 0이면 첫 프레임만 키프레임, >0이면 N프레임마다 키프레임
        bool   static_exposure = true; // 노출 보정 게인도 키프레임에서만 추정
    };

    StreamingStitcher(const std::vector<cv::detail::CameraParams>& cameras,
        const StitchConfig& cfg,
        const Options& opt);

    // 기본 옵션을 쓰고 싶은 경우를 위한 오버로드 추가
    StreamingStitcher(const std::vector<cv::detail::CameraParams>& cameras,
            const StitchConfig& cfg);

    // 첫 프레임으로 초기화 (이미지 크기/맵/ROI/블렌더 준비 및 필요한 경우 시임/노출 계산)
    void init(const std::vector<cv::Mat>& first_frame);

    // 1 프레임 스티칭 (pano를 리턴). init() 이후 매 프레임 호출
    void stitchFrame(const std::vector<cv::Mat>& frame, cv::Mat& pano_out);

private:
    // 고정 자원
    StitchConfig cfg_;
    Options opt_;
    std::vector<cv::detail::CameraParams> cams_;           // 원본 카메라
    std::vector<cv::detail::CameraParams> cams_comp_;      // compose 스케일 적용 카메라
    cv::Ptr<cv::detail::RotationWarper> warper_;
    cv::Ptr<cv::detail::ExposureCompensator> compensator_;
    std::vector<cv::Point> corners_;
    std::vector<cv::Size>  sizes_;

    // 사전 계산된 맵 (compose 해상도용)
    std::vector<cv::UMat> xmaps_, ymaps_;
    std::vector<cv::UMat> seam_masks_comp_;  // 시임 단계에서 얻은 마스크를 compose 해상도로 리사이즈 해 둠

    // 캐시된 스케일
    double work_scale_ = 1.0; float seam_work_aspect_ = 1.0f; float warped_image_scale_ = 1.0f;
    double compose_scale_ = 1.0; double compose_work_aspect_ = 1.0;

    // 상태
    bool initialized_ = false; size_t frame_idx_ = 0;

    // 유틸
    void computeScalesAndWarper_(const std::vector<cv::Size>& full_sizes);
    void prebuildMapsAndRoi_(const std::vector<cv::Size>& full_sizes);
    void computeSeamAndExposure_(const std::vector<cv::Mat>& frame); // 키프레임에서만
};