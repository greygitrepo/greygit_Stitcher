#include <opencv2/opencv.hpp>
#include <string>

#include "yolo.hpp"

namespace perception {


inline int clamp(int val, int min, int max) {
    if (val <= min) return min;
    if (val >= max) return max;
    return val;
}

#define WEIGHTED_NMS

std::vector<DetectionInfo_t> nonMaximumSuppression(const float nmsThresh, std::vector<DetectionInfo_t> binfo) {

    auto overlap1D = [](float x1min, float x1max, float x2min, float x2max) -> float {
        if (x1min > x2min) {
            std::swap(x1min, x2min);
            std::swap(x1max, x2max);
        }
        return x1max < x2min ? 0 : std::min(x1max, x2max) - x2min;
    };

    auto computeIoU = [&overlap1D](BBox_t& bbox1, BBox_t & bbox2) -> float {
        float overlapX = overlap1D(bbox1.x1, bbox1.x2, bbox2.x1, bbox2.x2);
        float overlapY = overlap1D(bbox1.y1, bbox1.y2, bbox2.y1, bbox2.y2);
        float area1 = (bbox1.x2 - bbox1.x1) * (bbox1.y2 - bbox1.y1);
        float area2 = (bbox2.x2 - bbox2.x1) * (bbox2.y2 - bbox2.y1);
        float overlap2D = overlapX * overlapY;
        float u = area1 + area2 - overlap2D;
        return u == 0 ? 0 : overlap2D / u;
    };

    std::stable_sort(binfo.begin(), binfo.end(), [](const DetectionInfo_t& b1, const DetectionInfo_t & b2) {
        return b1.f_prob > b2.f_prob; });

    std::vector<DetectionInfo_t> out;

#if defined(WEIGHTED_NMS)
    std::vector<std::vector <DetectionInfo_t> > weigthed_nms_candidates;
#endif
    for (auto& i : binfo) {
        bool keep = true;

#if defined(WEIGHTED_NMS)
        int j_index = 0;
#endif

        for (auto& j : out) {
            if (keep) {
                float overlap = computeIoU(i.box_info, j.box_info);
                keep = overlap <= nmsThresh;
#if defined(WEIGHTED_NMS)
                if (!keep && fabs(j.f_prob - i.f_prob) < 0.52f) // add label similarity check
                    weigthed_nms_candidates[j_index].push_back(i);
#endif
            } else
                break;

#if defined(WEIGHTED_NMS)  
            j_index++;
#endif

        }
        if (keep) {
            out.push_back(i);
#if defined(WEIGHTED_NMS)
            weigthed_nms_candidates.emplace_back();
            weigthed_nms_candidates.back().clear();
#endif
        }
    }

#if defined(WEIGHTED_NMS)

    for (int i = 0; i < out.size(); i++) {
        // the best confidence
        DetectionInfo_t& best = out[i];
        float sum_tl_x = best.box_info.x1 * best.f_prob;
        float sum_tl_y = best.box_info.y1 * best.f_prob;
        float sum_br_x = best.box_info.x2 * best.f_prob;
        float sum_br_y = best.box_info.y2 * best.f_prob;

        float weight = best.f_prob;
        for (auto& it : weigthed_nms_candidates[i]) {
            sum_tl_x += it.box_info.x1 * it.f_prob;
            sum_tl_y += it.box_info.y1 * it.f_prob;
            sum_br_x += it.box_info.x2 * it.f_prob;
            sum_br_y += it.box_info.y2 * it.f_prob;
            weight += it.f_prob;
        }

        weight = 1.f / weight;
        best.box_info.x1 = sum_tl_x * weight;
        best.box_info.y1 = sum_tl_y * weight;
        best.box_info.x2 = sum_br_x * weight;
        best.box_info.y2 = sum_br_y * weight;
    }

#endif

    return out;
}

void preprocess_img(const cv::Mat& img, float* p_input_arr, int input_w, int input_h) {
    if(!p_input_arr)
    {
        std::cout << "[ERROR] Call Initialize Before Run" << std::endl;
        return;
    }

    size_t frame_s = input_h * input_w;

    int w, h, x, y;
    float r_w = input_w / (img.cols * 1.0);
    float r_h = input_h / (img.rows * 1.0);
    if (r_h > r_w) {
        w = input_w;
        h = r_w * img.rows;
        x = 0;
        y = (input_h - h) / 2;
    } else {
        w = r_h * img.cols;
        h = input_h;
        x = (input_w - w) / 2;
        y = 0;
    }
    cv::Mat cvt_img;

    if(img.channels() == 4)
        cv::cvtColor(img, cvt_img, cv::COLOR_BGRA2RGB);
    else if(img.channels() == 3)
        cv::cvtColor(img, cvt_img, cv::COLOR_BGR2RGB);
    else if(img.channels() == 1)
        cv::cvtColor(img, cvt_img, cv::COLOR_GRAY2RGB);

    cv::Mat re(h, w, CV_8UC3);
    cv::resize(cvt_img, re, re.size(), 0, 0, cv::INTER_LINEAR);
    cv::Mat pr_img(input_h, input_w, CV_8UC3, cv::Scalar(128, 128, 128));
    re.copyTo(pr_img(cv::Rect(x, y, re.cols, re.rows)));

    int i = 0;
    int batch = 0;
    for (int row = 0; row < input_h; ++row) {
        uchar* uc_pixel = pr_img.data + row * pr_img.step;
        for (int col = 0; col < input_w; ++col) {
            p_input_arr[batch * 3 * frame_s + i] = (float) uc_pixel[2] / 255.0;
            p_input_arr[batch * 3 * frame_s + i + frame_s] = (float) uc_pixel[1] / 255.0;
            p_input_arr[batch * 3 * frame_s + i + 2 * frame_s] = (float) uc_pixel[0] / 255.0;
            uc_pixel += 3;
            ++i;
        }
    }
}

YoloONNX::YoloONNX() 
{
    p_env = nullptr;
    p_session = nullptr;

    h_input = nullptr;
}

YoloONNX::~YoloONNX() 
{
    Destroy();
}

bool YoloONNX::Initialize(std::string model_path, float f_confidence_threshold, bool b_use_cuda, size_t gpu_memory_limit, int gpu_id) 
{
    Destroy();

    f_confidence_threshold_ = f_confidence_threshold;
    b_use_cuda_ = b_use_cuda;

    if(p_env || p_session || h_input)
    {
        std::cout << "[Error] Detected memory that was not properly deallocated in YoloONNX::Destroy" << std::endl;
        return false;
    }

    p_env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "YOLO_ONNX");

    Ort::SessionOptions session_options;
    session_options.SetInterOpNumThreads(1);

    if(b_use_cuda_)
    {
        OrtCUDAProviderOptions options;
        options.device_id = gpu_id;
        options.arena_extend_strategy = 0;
        options.gpu_mem_limit = gpu_memory_limit;
        options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearch::OrtCudnnConvAlgoSearchExhaustive;
        options.do_copy_in_default_stream = 1;

        // internal memory optimization
        session_options.EnableMemPattern();
        session_options.AppendExecutionProvider_CUDA(options);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    }
    else
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);


    try{
    // Model path is const wchar_t*
    p_session = new Ort::Session(*p_env, model_path.c_str(), session_options);
    }
    catch (Ort::Exception oe) {
    std::cout << "ONNX exception caught: " << oe.what() << ". Code: " << oe.GetOrtErrorCode() << ".\n";
    return -1;
    }

    if(!p_session)
    {
        std::cout << "[ERROR] Failed to load ONNX model" << std::endl;
        return false;
    }

    input_node_names.clear();
    output_node_names.clear();

    Ort::AllocatorWithDefaultOptions allocator;

    // 입력 및 출력 노드 정보 가져오기
    auto inputNodesNum = p_session->GetInputCount();

    for (int i = 0; i < inputNodesNum; i++) 
    {
        std::shared_ptr<char> p_input_name = p_session->GetInputNameAllocated(i, allocator);
        const char* input_name = p_input_name.get();
        input_node_names.push_back(input_name);
    }

    const std::vector<int64_t> input_shape = p_session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

    input_width = static_cast<int>(input_shape[3]);
    input_height = static_cast<int>(input_shape[2]);

    int output_count = p_session->GetOutputCount();

    for(int i = 0; i < output_count; ++i)
    {
        std::shared_ptr<char> p_output_name = p_session->GetOutputNameAllocated(i, allocator);
        const char* output_name = p_output_name.get();
        output_node_names.push_back(output_name);
    }

    const std::vector<int64_t> output_shape = p_session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

    size_t batch = output_shape[0];

    size_t dim1 = output_shape[1];
    size_t dim2 = output_shape[2];

    if (batch > batch_size) {
        std::cout << "batch > 1 not supported" << std::endl;
        return false;
    }

    if (dim1 > dim2) {
        // Yolov6 1x8400x85 //  85=5+80=cxcy+cwch+obj_conf+cls_conf
        out_dim = dim1;
        out_box_struct_number = 5;
        out_class_number = dim2 - out_box_struct_number;
        yolo_model_version = YOLO_MODEL_VERSION_OUTPUT_STYLE::YOLOV6;
        std::cout << "YOLOV6 format" << std::endl;
    } else {
        // Yolov8 1x84x8400
        out_dim = dim2;
        out_box_struct_number = 4;
        out_class_number = dim1 - out_box_struct_number;
        yolo_model_version = YOLO_MODEL_VERSION_OUTPUT_STYLE::YOLOV8_V5;
        std::cout << "YOLOV8/YOLOV5 format" << std::endl;
    }

    for (int i = 0; i < inputNodesNum; i++)
        std::cout << "INPUT : " << input_node_names[i].c_str() << std::endl;

    for (int i = 0; i < output_count; i++)
        std::cout << "OUTPUT : " << output_node_names[i].c_str() << std::endl;

    std::cout << "Model loaded: Input size: " << input_height << "x" << input_width << std::endl;

    batch_size = 1; // 배치 크기 고정
    input_tensor_size = batch_size * 3 * input_height * input_width;
    output_tensor_size = out_dim * (out_box_struct_number + out_class_number);

    if(!h_input)
        h_input = new float[input_tensor_size];

    b_is_init_ = true;

    return b_is_init_;
}

std::vector<DetectionInfo_t> YoloONNX::Forward(const cv::Mat& frame)
{
    std::vector<DetectionInfo_t> binfo;

    if(!b_is_init_ || !h_input)
    {
        std::cout << "YoloONNX Initialize First" << std::endl;
        return binfo;
    }

    int orig_image_w = frame.cols;
    int orig_image_h = frame.rows;

    preprocess_img(frame, h_input, input_width, input_height);

    // cuda memory info
    Ort::MemoryInfo cuda_mem_info("Cuda", OrtDeviceAllocator, 0, OrtMemTypeDefault);
    // cpu memory info
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    std::vector<int64_t> input_shape = {1, 3, (int64_t)input_height, (int64_t)input_width};
    std::vector<Ort::Value> input_tensor;        // Onnxruntime allowed input

    input_tensor.reserve(1);
    input_tensor.emplace_back(Ort::Value::CreateTensor<float>(memory_info, (float*)h_input, input_tensor_size, input_shape.data(), input_shape.size()));

    const char* input_name = input_node_names[0].c_str();
    const char* output_name = output_node_names[0].c_str();

    std::vector<Ort::Value> output_tensors;

    // 추론 실행
    output_tensors = std::move(p_session->Run(Ort::RunOptions{nullptr}, 
    &input_name, input_tensor.data(), input_tensor.size(), 
    &output_name, 1));

    // 결과 추출
    float* h_output = output_tensors[0].GetTensorMutableData<float>();
    std::vector<int64_t> output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();

    //memcpy(h_output, output_data, sizeof(float) * output_tensor_size * batch_size);

    float scalingFactor = std::min(static_cast<float> (input_width) / orig_image_w, static_cast<float> (input_height) / orig_image_h);
    float xOffset = (input_width - scalingFactor * orig_image_w) * 0.5f;
    float yOffset = (input_height - scalingFactor * orig_image_h) * 0.5f;
    scalingFactor = 1.f / scalingFactor;
    float scalingFactor_x = scalingFactor;
    float scalingFactor_y = scalingFactor;

    switch (yolo_model_version) {
        default:
        case YOLO_MODEL_VERSION_OUTPUT_STYLE::YOLOV8_V5:
        {
            // https://github.com/triple-Mu/YOLOv8-TensorRT/blob/df11cec3abaab7fefb28fb760f1cebbddd5ec826/csrc/detect/normal/include/yolov8.hpp#L343
            auto num_channels = out_class_number + out_box_struct_number;
            auto num_anchors = out_dim;
            auto num_labels = out_class_number;

            auto& dw = xOffset;
            auto& dh = yOffset;

            auto& width = orig_image_w;
            auto& height = orig_image_h;

            cv::Mat output = cv::Mat(
                    num_channels,
                    num_anchors,
                    CV_32F,
                    static_cast<float*> (h_output)
                    );
            output = output.t();
            for (int i = 0; i < num_anchors; i++) {
                auto row_ptr = output.row(i).ptr<float>();
                auto bboxes_ptr = row_ptr;
                auto scores_ptr = row_ptr + out_box_struct_number;
                auto max_s_ptr = std::max_element(scores_ptr, scores_ptr + num_labels);
                float score = *max_s_ptr;
                if (score > f_confidence_threshold_) {
                    int label = max_s_ptr - scores_ptr;

                    DetectionInfo_t bbi;

                    float x = *bboxes_ptr++ - dw;
                    float y = *bboxes_ptr++ - dh;
                    float w = *bboxes_ptr++;
                    float h = *bboxes_ptr;

                    float x0 = clamp((x - 0.5f * w) * scalingFactor_x, 0.f, width);
                    float y0 = clamp((y - 0.5f * h) * scalingFactor_y, 0.f, height);
                    float x1 = clamp((x + 0.5f * w) * scalingFactor_x, 0.f, width);
                    float y1 = clamp((y + 0.5f * h) * scalingFactor_y, 0.f, height);

                    cv::Rect_<float> bbox;
                    bbox.x = x0;
                    bbox.y = y0;
                    bbox.width = x1 - x0;
                    bbox.height = y1 - y0;

                    bbi.box_info.x1 = x0;
                    bbi.box_info.y1 = y0;
                    bbi.box_info.x2 = x1;
                    bbi.box_info.y2 = y1;

                    if ((bbi.box_info.x1 > bbi.box_info.x2) || (bbi.box_info.y1 > bbi.box_info.y2)) break;

                    bbi.n_object_id = label;
                    bbi.f_prob = score;

                    binfo.push_back(bbi);
                }
            }
            break;
        }
        case YOLO_MODEL_VERSION_OUTPUT_STYLE::YOLOV6:
        {
            // https://github.com/DefTruth/lite.ai.toolkit/blob/1267584d5dae6269978e17ffd5ec29da496e503e/lite/ort/cv/yolov6.cpp#L97

            auto& dw_ = xOffset;
            auto& dh_ = yOffset;

            auto& width = orig_image_w;
            auto& height = orig_image_h;

            const unsigned int num_anchors = out_dim; // n = ?
            const unsigned int num_classes = out_class_number; // - out_box_struct_number; // 80

            for (unsigned int i = 0; i < num_anchors; ++i) {
                const float *offset_obj_cls_ptr = h_output + (i * (num_classes + 5)); // row ptr
                float obj_conf = offset_obj_cls_ptr[4]; /*always == 1 for some reasons*/
                float cls_conf = offset_obj_cls_ptr[5];

                // The confidence is remapped because it output basically garbage with conf < ~0.1 and we don't want to clamp it either
                const float conf_offset = 0.1;
                const float input_start = 0;
                const float output_start = input_start;
                const float output_end = 1;
                const float input_end = output_end - conf_offset;

                float conf = (obj_conf * cls_conf) - conf_offset;
                if (conf < 0) conf = 0;
                conf = (conf - input_start) / (input_end - input_start) * (output_end - output_start) + output_start;

                if (conf > f_confidence_threshold_) {

                    unsigned int label = 0;
                    for (unsigned int j = 0; j < num_classes; ++j) {
                        float tmp_conf = offset_obj_cls_ptr[j + 5];
                        if (tmp_conf > cls_conf) {
                            cls_conf = tmp_conf;
                            label = j;
                        }
                    } // argmax

                    DetectionInfo_t bbi;

                    float cx = offset_obj_cls_ptr[0];
                    float cy = offset_obj_cls_ptr[1];
                    float w = offset_obj_cls_ptr[2];
                    float h = offset_obj_cls_ptr[3];
                    float x1 = ((cx - w / 2.f) - (float) dw_) * scalingFactor_x;
                    float y1 = ((cy - h / 2.f) - (float) dh_) * scalingFactor_y;
                    float x2 = ((cx + w / 2.f) - (float) dw_) * scalingFactor_x;
                    float y2 = ((cy + h / 2.f) - (float) dh_) * scalingFactor_y;

                    bbi.box_info.x1 = std::max(0.f, x1);
                    bbi.box_info.y1 = std::max(0.f, y1);
                    bbi.box_info.x2 = std::min(x2, (float) width - 1.f);
                    bbi.box_info.y2 = std::min(y2, (float) height - 1.f);

                    if ((bbi.box_info.x1 > bbi.box_info.x2) || (bbi.box_info.y1 > bbi.box_info.y2)) break;

                    bbi.n_object_id = label;
                    bbi.f_prob = conf;

                    binfo.push_back(bbi);
                }
            }
            break;
        }
    };

    /// NMS
    binfo = nonMaximumSuppression(nms, binfo);

    return binfo;
}

int YoloONNX::GetClassCount()
{
    return out_class_number;
}

bool YoloONNX::IsInit()
{
    return b_is_init_;
}

void YoloONNX::Destroy()
{
    b_is_init_ = false;
    b_use_cuda_ = false;

    f_confidence_threshold_ = 0.0;

    if(p_env)
    {
        delete p_env;
        p_env = nullptr;
    }
    
    if(p_session)
    {
        delete p_session;
        p_session = nullptr;
    }

    if(h_input)
    {
        delete[] h_input;
        h_input = nullptr;
    }

    input_node_names.clear();
    output_node_names.clear();

    input_width = 0;
    input_height = 0;
    batch_size = 1;

    out_dim = 8400;
    out_class_number = 80;
    out_box_struct_number = 4;
    input_tensor_size = 0;
    output_tensor_size = 0;
}

} // namespace perception