// #include "custom_stitcher.h"
// #include "streaming_stitcher.h"
// #include "timing.h"
// #include <opencv2/stitching.hpp>
// #include <iostream>

// static void estimateIfNeeded(const std::vector<cv::Mat> &images, std::vector<cv::detail::CameraParams> &cameras, std::vector<int> &indices, const StitchConfig &cfg)
// {
//     ScopedTimer t("estimateIfNeeded");
//     CameraCache camCache;
//     if (camCache.load(cameras, indices))
//         return;
//     auto stitcher = cv::makePtr<cv::Stitcher>();
//     stitcher->setRegistrationResol(cfg.registr_resol);
//     stitcher->setSeamEstimationResol(0.1);
//     stitcher->setCompositingResol(cv::Stitcher::ORIG_RESOL);
//     stitcher->setPanoConfidenceThresh(1);
//     stitcher->setSeamFinder(cv::makePtr<cv::detail::GraphCutSeamFinder>(cv::detail::GraphCutSeamFinderBase::COST_COLOR));
//     stitcher->setBlender(cv::makePtr<cv::detail::MultiBandBlender>(false));
//     stitcher->setFeaturesFinder(cv::SIFT::create(0, 3, 0.02, 10, 1.6));
//     stitcher->setInterpolationFlags(cfg.interp_flags);
//     stitcher->setEstimator(cv::makePtr<cv::detail::HomographyBasedEstimator>());
//     stitcher->setWaveCorrection(true);
//     stitcher->setWaveCorrectKind(cv::detail::WAVE_CORRECT_HORIZ);
//     stitcher->setFeaturesMatcher(cv::makePtr<cv::detail::BestOf2NearestMatcher>(true, 0.5f));
//     stitcher->setBundleAdjuster(cv::makePtr<cv::detail::BundleAdjusterReproj>());
//     stitcher->setExposureCompensator(cv::makePtr<cv::detail::BlocksGainCompensator>());
//     stitcher->setWarper(cv::makePtr<cv::SphericalWarper>());

//     {
//         Stopwatch sw("estimateTransform");
//         stitcher->estimateTransform(images);
//         sw.total();
//     }

//     cameras = stitcher->cameras();
//     indices = stitcher->component();
//     camCache.save(cameras, indices);
// }

// int main()
// {
//     ScopedTimer t_main("MAIN(total)");
//     std::vector<cv::Mat> images;
//     images.reserve(6);
//     for (int i = 0; i < 6; ++i)
//     {
//         std::string fn = "./test_data/singleFrame/cam_" + std::to_string(i) + ".png";
//         cv::Mat img = cv::imread(fn);
//         if (img.empty())
//         {
//             std::cerr << "이미지 불러오기 실패: " << fn << " ";
//             continue;
//         }

//         images.push_back(img);
//     }
//     if (images.size() < 2)
//     {
//         std::cerr << "2장 이상의 이미지가 필요합니다." << std::endl;
//         return -1;
//     }

//     StitchConfig cfg = StitchConfig::defaultConfig();
//     // cfg.warper_creator = cv::makePtr<cv::CylindricalWarper>();
//     // cfg.blender_band_count = 7; cfg.use_multiband = true;
//     // cfg.compose_resol = 1.0;

//     std::vector<cv::detail::CameraParams> cameras;
//     std::vector<int> indices;
//     estimateIfNeeded(images, cameras, indices, cfg);

//     std::vector<cv::Mat> valid_images;
//     std::vector<cv::detail::CameraParams> valid_cameras;
//     for (int idx : indices)
//     {
//         valid_images.push_back(images[idx]);
//         valid_cameras.push_back(cameras[idx]);
//     }

//     cv::Mat pano;
//     {
//         ScopedTimer t_compose("composePanoramaAccurate(call)");
//         auto status = CustomStitcher::composePanoramaAccurate(valid_images, valid_cameras, cfg, pano);
//         if (status != cv::Stitcher::OK)
//         {
//             std::cerr << "Stitching failed";
//             return -2;
//         }
//     }

//     // cv::imwrite("stitched_result.jpg", pano);
//     {
//         ScopedTimer t_write("imwrite(stitched_result.jpg)");
//         cv::imwrite("stitched_result.jpg", pano);
//     }
//     cv::imshow("Stitched", pano);
//     cv::waitKey(0);
//     cv::destroyAllWindows();
//     return 0;
// }


// // int main(){
// //   // 초기 이미지를 N개 읽어 카메라 추정/로딩
// //   std::vector<cv::Mat> images; /* cam_0.png..cam_5.png */
// //   // (생략) estimateIfNeeded(images, cameras, indices, cfg);
// //   std::vector<cv::Mat> valid_images; std::vector<cv::detail::CameraParams> valid_cameras;
// //   for(int idx: indices){ valid_images.push_back(images[idx]); valid_cameras.push_back(cameras[idx]); }
// //
// //   StreamingStitcher::Options opt; opt.static_seam=true; opt.keyframe_period=0; opt.static_exposure=true;
// //   StreamingStitcher s(valid_cameras, cfg, opt);
// //   s.init(valid_images); // 첫 프레임으로 초기화
// //
// //   for(;;){
// //       std::vector<cv::Mat> frame = /* 카메라/비디오 캡처로부터 6장 수집 */;
// //       if(frame.empty()) break;
// //       cv::Mat pano; s.stitchFrame(frame, pano);
// //       cv::imshow("panorama", pano);
// //       if(cv::waitKey(1)==27) break;
// //   }
// //   return 0;
// // }