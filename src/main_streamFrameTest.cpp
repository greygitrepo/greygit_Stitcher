// #include "custom_stitcher.h"
// #include "streaming_stitcher.h"
// #include "timing.h"

// #include <opencv2/stitching.hpp>
// #include <opencv2/highgui.hpp>
// #include <opencv2/imgcodecs.hpp>

// #include <filesystem>
// #include <iostream>
// #include <vector>
// #include <string>
// #include <algorithm>

// namespace fs = std::filesystem;

// // === 유틸: cam_0을 기준으로 프레임 ID 목록 사전순 수집 ===
// static std::vector<std::string> collect_frame_ids(const fs::path& cam0_images_dir) {
//     std::vector<std::string> ids;
//     if (!fs::exists(cam0_images_dir)) {
//         std::cerr << "[ERR] not exists: " << cam0_images_dir << "\n";
//         return ids;
//     }
//     for (auto& entry : fs::directory_iterator(cam0_images_dir)) {
//         if (!entry.is_regular_file()) continue;
//         auto p = entry.path();
//         if (p.extension() == ".png" || p.extension() == ".jpg" || p.extension() == ".jpeg") {
//             ids.push_back(p.filename().string()); // ex) "0004826.png"
//         }
//     }
//     std::sort(ids.begin(), ids.end()); // zero-padded → 사전순 == 번호순
//     return ids;
// }

// // === 유틸: 주어진 프레임 ID에 대해 6대 카메라 이미지를 로드 ===
// static bool load_frame_images(const std::array<fs::path,6>& cam_dirs,
//                               const std::string& file_name,
//                               std::vector<cv::Mat>& images_out)
// {
//     images_out.clear();
//     images_out.reserve(6);
//     for (int i = 0; i < 6; ++i) {
//         fs::path f = cam_dirs[i] / file_name; // e.g. exp25_cam_3/images/0004826.png
//         cv::Mat img = cv::imread(f.string());
//         if (img.empty()) {
//             std::cerr << "[WARN] missing or unreadable: " << f << "\n";
//             return false; // 6대 모두 있어야 프레임 유효
//         }

//         if (i == 2 || i == 3) {
//             cv::Mat rotated;
//             rotate(img, rotated, cv::ROTATE_180);
//             images_out.push_back(rotated);
//         } else {
//             images_out.push_back(img);
//         }
//     }
//     return true;
// }

// // === 기존 추정 함수 (첫 프레임 1회만) ===
// static void estimateIfNeeded(const std::vector<cv::Mat> &images,
//                              std::vector<cv::detail::CameraParams> &cameras,
//                              std::vector<int> &indices,
//                              const StitchConfig &cfg)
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

// int main(int argc, char** argv)
// {
//     ScopedTimer t_main("MAIN(total)");

//     // --- 디렉터리 설정 ---
//     // 기본값: 현재 디렉터리 하위에 exp25_cam_{0..5}/images
//     // 필요시 인자로 루트 지정: ./panorama <root_dir>
//     fs::path root = "./exp25";
//     if (argc >= 2) root = fs::path(argv[1]);

//     std::array<fs::path,6> cam_images_raw = {
//         root / "exp25_cam_0" / "images",
//         root / "exp25_cam_1" / "images",
//         root / "exp25_cam_2" / "images",
//         root / "exp25_cam_3" / "images",
//         root / "exp25_cam_4" / "images",
//         root / "exp25_cam_5" / "images"
//     };

//     const std::array<int,6> new_order = {4, 1, 5, 0, 3, 2};
//     std::array<fs::path,6> cam_images;
//     for (int i = 0; i < 6; ++i) {
//         cam_images[i] = cam_images_raw[new_order[i]];
//     }

//     std::cout << "[INFO] camera dir order:\n";
//     for (int i = 0; i < 6; ++i) {
//         std::cout << "  [" << i << "] <- raw[" << new_order[i] << "]: "
//                 << cam_images[i] << "\n";
//     }

//     // --- 프레임 ID 수집 (cam_0 기준) ---
//     auto frame_ids = collect_frame_ids(cam_images[0]);
//     if (frame_ids.empty()) {
//         std::cerr << "[ERR] no images in " << cam_images[0] << "\n";
//         return -1;
//     }
//     std::cout << "[INFO] frames to process: " << frame_ids.size() << "\n";

//     // --- 출력 폴더 준비 ---
//     fs::path out_dir = root / "output";
//     fs::create_directories(out_dir);

//     // --- 스티칭 설정 ---
//     StitchConfig cfg = StitchConfig::defaultConfig();
//     // cfg.warper_creator = cv::makePtr<cv::CylindricalWarper>();
//     // cfg.blender_band_count = 7; cfg.use_multiband = true;
//     // cfg.compose_resol = 1.0;

//     // --- 첫 프레임 로드 → 카메라 추정/로드 ---
//     std::vector<cv::Mat> first_images;
//     if (!load_frame_images(cam_images, frame_ids.front(), first_images)) {
//         std::cerr << "[ERR] first frame invalid: " << frame_ids.front() << "\n";
//         return -2;
//     }

//     std::vector<cv::detail::CameraParams> cameras;
//     std::vector<int> indices;
//     estimateIfNeeded(first_images, cameras, indices, cfg);

//     // 유효 뷰만 추출(일반적으로 indices는 0..5일 것이나, 안전하게 필터)
//     auto filter_by_indices = [&](const std::vector<cv::Mat>& in, std::vector<cv::Mat>& out) {
//         out.clear(); out.reserve(indices.size());
//         for (int idx : indices) out.push_back(in[idx]);
//     };
//     std::vector<cv::Mat> valid_first_images;
//     filter_by_indices(first_images, valid_first_images);

//     std::vector<cv::detail::CameraParams> valid_cameras;
//     valid_cameras.reserve(indices.size());
//     for (int idx : indices) valid_cameras.push_back(cameras[idx]);

//     // --- 스트리밍 스티처 초기화 (맵/ROI/시임/노출은 키프레임에서 1회) ---
//     StreamingStitcher::Options opt;
//     opt.static_seam = true;        // seam/노출은 첫 프레임에만 계산(기본)
//     opt.keyframe_period = 0;       // 0 = 첫 프레임만 키프레임
//     opt.static_exposure = true;

//     StreamingStitcher streamer(valid_cameras, cfg, opt);
//     streamer.init(valid_first_images);

//     // --- 프레임 루프 ---
//     size_t processed = 0;
//     for (const auto& fname : frame_ids) {
//         std::vector<cv::Mat> images;
//         if (!load_frame_images(cam_images, fname, images)) {
//             std::cerr << "[WARN] skip incomplete frame: " << fname << "\n";
//             continue;
//         }

//         std::vector<cv::Mat> valid_images;
//         filter_by_indices(images, valid_images);

//         cv::Mat pano;
//         {
//             ScopedTimer t_frame("stitchFrame(call)");
//             streamer.stitchFrame(valid_images, pano);
//         }

//         // 저장
//         fs::path out_path = out_dir / ("stitched_" + fname); // e.g., stitched_0004826.png
//         {
//             ScopedTimer t_write("imwrite(" + out_path.filename().string() + ")");
//             // 확장자는 입력과 동일하게 유지 (png 권장). 필요시 .jpg로 바꿔도 됨.
//             cv::imwrite(out_path.string(), pano);
//         }

//         // (옵션) 미리보기
//         // cv::imshow("Panorama(stream)", pano);
//         // if (cv::waitKey(1) == 27) break;

//         ++processed;
//         if (processed % 50 == 0) {
//             std::cout << "[INFO] processed frames: " << processed << "/" << frame_ids.size() << "\n";
//         }
//     }

//     std::cout << "[INFO] done. total processed: " << processed << "\n";
//     // cv::destroyAllWindows();
//     return 0;
// }
