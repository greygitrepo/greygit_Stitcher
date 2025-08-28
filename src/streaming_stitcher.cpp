// =============================
// src/streaming_stitcher.cpp
// =============================
#include "streaming_stitcher.h"
#include "warping_engine.h"
#include "timing.h"

using namespace cv; using namespace cv::detail;

StreamingStitcher::StreamingStitcher(const std::vector<CameraParams>& cameras,
                                     const StitchConfig& cfg,
                                     const Options& opt)
: cfg_(cfg), opt_(opt), cams_(cameras) {
    compensator_ = ExposureCompensator::createDefault(ExposureCompensator::GAIN_BLOCKS);
}

StreamingStitcher::StreamingStitcher(const std::vector<CameraParams>& cameras,
    const StitchConfig& cfg)
: StreamingStitcher(cameras, cfg, Options{}) {} 

void StreamingStitcher::computeScalesAndWarper_(const std::vector<Size>& full_sizes){
    ScopedTimer t("stream: computeScalesAndWarper");
    // work/seam/warped_image_scale 계산 (첫 프레임 사이즈 사용)
    std::vector<UMat> dummy(full_sizes.size());
    double work=1.0; float seam_aspect=1.0f; std::vector<Mat> dummym(full_sizes.size());
    // dummy Mat 채움
    for(size_t i=0;i<full_sizes.size();++i) dummym[i] = Mat(full_sizes[i], CV_8UC3);
    ScaleCache::prepareImagesAndScales(dummym, work, seam_aspect, dummy, const_cast<std::vector<Size>&>(full_sizes), cfg_.registr_resol, cfg_.seam_resol);
    work_scale_ = work; seam_work_aspect_ = seam_aspect;
    warped_image_scale_ = ScaleCache::estimateFocalScale(cams_);
    // compose 스케일
    compose_scale_ = (cfg_.compose_resol>0) ? std::min(1.0, std::sqrt(cfg_.compose_resol*1e6 / (double)(full_sizes[0].area()))) : 1.0;
    compose_work_aspect_ = compose_scale_ / work_scale_;
    float warp_scale = static_cast<float>(warped_image_scale_ * compose_work_aspect_);
    warper_ = cfg_.warper_creator->create(warp_scale);
}

void StreamingStitcher::prebuildMapsAndRoi_(const std::vector<Size>& full_sizes){
    cams_comp_ = cams_; corners_.resize(cams_.size()); sizes_.resize(cams_.size());
    xmaps_.resize(cams_.size()); ymaps_.resize(cams_.size());

    for(size_t i=0;i<cams_.size();++i){
        cams_comp_[i].ppx   *= compose_work_aspect_;
        cams_comp_[i].ppy   *= compose_work_aspect_;
        cams_comp_[i].focal *= compose_work_aspect_;

        Size sz = full_sizes[i];
        if(std::abs(compose_scale_-1) > 1e-1){ sz.width = cvRound(sz.width*compose_scale_); sz.height = cvRound(sz.height*compose_scale_); }

        Mat K; cams_comp_[i].K().convertTo(K, CV_32F);
        Rect roi = warper_->warpRoi(sz, K, cams_comp_[i].R);
        corners_[i] = roi.tl(); sizes_[i] = roi.size();

        // 맵 생성: buildMaps + remap 사용
        warper_->buildMaps(sz, K, cams_[i].R, xmaps_[i], ymaps_[i]);
    }
}

void StreamingStitcher::computeSeamAndExposure_(const std::vector<Mat>& frame){
    Stopwatch sw("stream: keyframe exposure+seam");
    // 키프레임에서만 노출/시임 계산 → seam 마스크를 compose 해상도로 보관
    std::vector<UMat> warped(frame.size()), masks(frame.size()), warped_f(frame.size());
    for(size_t i=0;i<frame.size();++i){
        // 리사이즈 후 remap
        Mat img = frame[i]; UMat img_u, img_res; img.copyTo(img_u);
        if(std::abs(compose_scale_-1)>1e-1) resize(img_u, img_res, Size(), compose_scale_, compose_scale_, INTER_LINEAR_EXACT); else img_res = img_u;
        UMat w; remap(img_res, w, xmaps_[i], ymaps_[i], cfg_.interp_flags, BORDER_REFLECT); sw.lap("remap "+std::to_string(i));
        warped[i] = w;
        UMat mask(img_res.size(), CV_8U, Scalar::all(255));
        UMat mask_w; remap(mask, mask_w, xmaps_[i], ymaps_[i], INTER_NEAREST, BORDER_CONSTANT);
        masks[i] = mask_w;
    }
    // 노출 보정 추정
    compensator_->feed(corners_, warped, masks); sw.lap("compensator feed");
    for(size_t i=0;i<warped.size();++i){ compensator_->apply((int)i, corners_[i], warped[i], masks[i]); warped[i].convertTo(warped_f[i], CV_32F); }
    sw.lap("compensator apply (all)+to32F");
    // 시임 계산 (그래프 컷)
    Ptr<SeamFinder> seam_finder = makePtr<GraphCutSeamFinder>(GraphCutSeamFinderBase::COST_COLOR);
    seam_finder->find(warped_f, corners_, masks); sw.lap("seam find");
    // compose 해상도 시임 마스크로 보관
    seam_masks_comp_.resize(masks.size());
    for(size_t i=0;i<masks.size();++i) seam_masks_comp_[i] = masks[i];
    sw.total();
}

void StreamingStitcher::init(const std::vector<Mat>& first_frame){
    ScopedTimer t("stream: init(total)");
    std::vector<Size> sizes; sizes.reserve(first_frame.size());
    for(const auto& m : first_frame) sizes.push_back(m.size());
    computeScalesAndWarper_(sizes);
    prebuildMapsAndRoi_(sizes);
    // 키프레임: seam/exposure 계산
    computeSeamAndExposure_(first_frame);
    initialized_ = true; frame_idx_ = 0;
}

void StreamingStitcher::stitchFrame(const std::vector<Mat>& frame, Mat& pano_out){
    ScopedTimer t_total("stream: stitchFrame(total)");
    if(!initialized_) init(frame);
    // 필요시 주기적으로 시임/노출 재계산
    if((opt_.keyframe_period>0) && (frame_idx_ % opt_.keyframe_period == 0)){
        if(!opt_.static_seam || !opt_.static_exposure) computeSeamAndExposure_(frame);
    }

    // 매 프레임 워핑 + 블렌딩 (맵/ROI/블렌더 준비는 재사용)
    Stopwatch sw("stream: per-frame");
    Ptr<Blender> blender = cfg_.use_multiband ? Ptr<Blender>(makePtr<MultiBandBlender>(false))
                                              : Ptr<Blender>(makePtr<FeatherBlender>());
    if(cfg_.use_multiband) static_cast<MultiBandBlender*>(blender.get())->setNumBands(std::max(1, cfg_.blender_band_count));
    else static_cast<FeatherBlender*>(blender.get())->setSharpness(0.02f);
    blender->prepare(corners_, sizes_); sw.lap("blender prepare");

    for(size_t i=0;i<frame.size();++i){
        // 입력 리사이즈
        Mat img = frame[i]; UMat img_u, img_res; img.copyTo(img_u);
        if(std::abs(compose_scale_-1)>1e-1) resize(img_u, img_res, Size(), compose_scale_, compose_scale_, INTER_LINEAR_EXACT); else img_res = img_u;
        // remap
        UMat w; remap(img_res, w, xmaps_[i], ymaps_[i], cfg_.interp_flags, BORDER_REFLECT); sw.lap("remap cam "+std::to_string(i));
        // 마스크
        UMat mask(img_res.size(), CV_8U, Scalar::all(255)), mask_w; remap(mask, mask_w, xmaps_[i], ymaps_[i], INTER_NEAREST, BORDER_CONSTANT);
        // 노출 보정 적용 (게인은 키프레임에서 feed된 상태 재사용)
        compensator_->apply((int)i, corners_[i], w, mask_w);
        // 시임 마스크 적용
        if(!seam_masks_comp_.empty()) bitwise_and(seam_masks_comp_[i], mask_w, mask_w);
        // 블렌더로 피드
        UMat w16; w.convertTo(w16, CV_16S); blender->feed(w16, mask_w, corners_[i]); sw.lap("blender feed cam "+std::to_string(i));
    }
    UMat result, result_mask; blender->blend(result, result_mask); sw.lap("blender blend");
    result.copyTo(pano_out); sw.total();
    frame_idx_++;
}
