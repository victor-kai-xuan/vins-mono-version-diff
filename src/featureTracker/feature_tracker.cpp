/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 *
 * This file is part of VINS.
 *
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *
 * Author: Qin Tong (qintonguav@gmail.com)
 *******************************************************/

#include "feature_tracker.h"

#include <filesystem>

#include "../estimator/parameters.h"
#include "../utility/vins_timing.h"
#include "../utility/async_file_logger.h"

namespace {

void append_feature_statistic(const std::string &line)
{
    if (OUTPUT_FOLDER.empty())
        return;
    try
    {
        std::filesystem::create_directories(OUTPUT_FOLDER);
    }
    catch (...)
    {
    }
    const std::string path = OUTPUT_FOLDER + "/statistic.txt";
    // 前端线程每帧都会调用: 只入队, 由 vins_logw 线程落盘(原来每次 open/append/close 同步写)
    AsyncFileLogger::instance().write(path, line);
}

}  // namespace

std::vector<cv::Point2f> FeatureTracker::convertUMatToPointVector(const cv::UMat &umat)
{
    cv::Mat mat = umat.getMat(cv::ACCESS_READ);
    std::vector<cv::Point2f> result;

    for (int i = 0; i < mat.rows; i++)
    {
        result.emplace_back(mat.at<float>(i, 0), mat.at<float>(i, 1));
    }
    return result;
}

std::vector<uchar> FeatureTracker::convertUMatToVector(const cv::UMat &umat)
{
    cv::Mat mat = umat.getMat(cv::ACCESS_READ);

    // 确保矩阵是连续存储的
    if (!mat.isContinuous())
    {
        mat = mat.clone();
    }

    std::vector<uchar> vec;
    if (mat.total() > 0)
    {
        vec.assign(mat.datastart, mat.dataend);
    }

    return vec;
}

bool FeatureTracker::inBorder(const cv::Point2f &pt)
{
    const int BORDER_SIZE = 1;
    int img_x = cvRound(pt.x);
    int img_y = cvRound(pt.y);
    return BORDER_SIZE <= img_x && img_x < col - BORDER_SIZE && BORDER_SIZE <= img_y && img_y < row - BORDER_SIZE;
}

double distance(cv::Point2f pt1, cv::Point2f pt2)
{
    // printf("pt1: %f %f pt2: %f %f\n", pt1.x, pt1.y, pt2.x, pt2.y);
    double dx = pt1.x - pt2.x;
    double dy = pt1.y - pt2.y;
    return sqrt(dx * dx + dy * dy);
}

void reduceVector(vector<cv::Point2f> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

void reduceVector(vector<int> &v, vector<uchar> status)
{
    int j = 0;
    for (int i = 0; i < int(v.size()); i++)
        if (status[i])
            v[j++] = v[i];
    v.resize(j);
}

FeatureTracker::FeatureTracker()
{
    stereo_cam = 0;
    n_id = 0;
    hasPrediction = false;
}

void FeatureTracker::setMask()
{
    mask = cv::Mat(row, col, CV_8UC1, cv::Scalar(255));

    // prefer to keep features that are tracked for long time
    vector<pair<int, pair<cv::Point2f, int>>> cnt_pts_id;

    for (unsigned int i = 0; i < cur_pts.size(); i++)
        cnt_pts_id.push_back(make_pair(track_cnt[i], make_pair(cur_pts[i], ids[i])));

    sort(cnt_pts_id.begin(), cnt_pts_id.end(), [](const pair<int, pair<cv::Point2f, int>> &a, const pair<int, pair<cv::Point2f, int>> &b)
         { return a.first > b.first; });

    cur_pts.clear();
    ids.clear();
    track_cnt.clear();

    for (auto &it : cnt_pts_id)
    {
        if (mask.at<uchar>(it.second.first) == 255)
        {
            cur_pts.push_back(it.second.first);
            ids.push_back(it.second.second);
            track_cnt.push_back(it.first);
            cv::circle(mask, it.second.first, MIN_DIST, 0, -1);
        }
    }
}

void FeatureTracker::addPoints()
{
    for (auto &p : n_pts)
    {
        cur_pts.push_back(p);
        ids.push_back(n_id++);
        track_cnt.push_back(1);
    }
}

double FeatureTracker::distance(cv::Point2f &pt1, cv::Point2f &pt2)
{
    // printf("pt1: %f %f pt2: %f %f\n", pt1.x, pt1.y, pt2.x, pt2.y);
    double dx = pt1.x - pt2.x;
    double dy = pt1.y - pt2.y;
    return sqrt(dx * dx + dy * dy);
}

map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> FeatureTracker::trackImage(double _cur_time, const cv::Mat &_img, const cv::Mat &_img1)
{
    TicToc t_r;
    cur_time = _cur_time;
    cur_img = _img;
    row = cur_img.rows;
    col = cur_img.cols;
    cv::Mat rightImg = _img1;
    /*
    {
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
        clahe->apply(cur_img, cur_img);
        if(!rightImg.empty())
            clahe->apply(rightImg, rightImg);
    }
    */
    cur_pts.clear();

    if (prev_pts.size() > 0)
    {
        vector<uchar> status;

        if (!USE_GPU_ACC_FLOW)
        {
            TicToc t_o;
            vector<float> err;

            if (hasPrediction)
            {
                cur_pts = predict_pts;
                cv::calcOpticalFlowPyrLK(prev_img, cur_img, prev_pts, cur_pts, status, err, cv::Size(21, 21), 1,
                                         cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01), cv::OPTFLOW_USE_INITIAL_FLOW);

                // std::cout << "status size: " << status.size() << std::endl;
                int succ_num = 0;
                for (size_t i = 0; i < status.size(); i++)
                {
                    // printf("%c",status[i]);
                    if (status[i])
                        succ_num++;
                }
                if (succ_num < 10)
                    cv::calcOpticalFlowPyrLK(prev_img, cur_img, prev_pts, cur_pts, status, err, cv::Size(21, 21), 3);
            }
            else
            {
                TicToc t;
                cv::calcOpticalFlowPyrLK(prev_img, cur_img, prev_pts, cur_pts, status, err, cv::Size(21, 21), 3);
                cpu_count++;
                append_feature_statistic(to_string(cpu_count) + "," + to_string(t.toc()) + "\n");
            }
            // std::cout << "status size: " << status.size() << std::endl;
            // reverse check
            if (FLOW_BACK)
            {
                vector<uchar> reverse_status;
                vector<cv::Point2f> reverse_pts = prev_pts;
                cv::calcOpticalFlowPyrLK(cur_img, prev_img, cur_pts, reverse_pts, reverse_status, err, cv::Size(21, 21), 1,
                                         cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01), cv::OPTFLOW_USE_INITIAL_FLOW);
                // cv::calcOpticalFlowPyrLK(cur_img, prev_img, cur_pts, reverse_pts, reverse_status, err, cv::Size(21, 21), 3);
                for (size_t i = 0; i < status.size(); i++)
                {
                    if (status[i] && reverse_status[i] && distance(prev_pts[i], reverse_pts[i]) <= 0.5)
                    {
                        status[i] = 1;
                    }
                    else
                        status[i] = 0;
                }
            }
            VINS_TIMING_MS("LK temporal cpu", t_o.toc());
        }
#ifdef GPU_MODE
        else
        {
            TicToc t_og;
            vector<float> err;

            cv::UMat prev_umat = prev_img.getUMat(cv::ACCESS_READ);
            cv::UMat cur_umat = cur_img.getUMat(cv::ACCESS_READ);
            cv::Mat prev_pts_mat(prev_pts);
            cv::UMat prev_gpu_pts = prev_pts_mat.getUMat(cv::ACCESS_READ);
            cv::Mat cur_pts_mat(cur_pts);
            cv::UMat cur_gpu_pts = cur_pts_mat.getUMat(cv::ACCESS_READ);
            cv::UMat gpu_status;
            if (hasPrediction)
            {
                cv::Mat mat(predict_pts.size(), 2, CV_32FC1);
                for (size_t i = 0; i < predict_pts.size(); ++i)
                {
                    mat.at<float>(i, 0) = predict_pts[i].x;
                    mat.at<float>(i, 1) = predict_pts[i].y;
                }
                cur_gpu_pts = mat.getUMat(cv::ACCESS_READ);

                cv::calcOpticalFlowPyrLK(
                    prev_umat,
                    cur_umat,
                    prev_gpu_pts,
                    cur_gpu_pts,
                    gpu_status,
                    cv::noArray(),
                    cv::Size(21, 21),
                    1, // 金字塔层数
                    cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
                    cv::OPTFLOW_USE_INITIAL_FLOW);

                vector<cv::Point2f> tmp_cur_pts(cur_gpu_pts.cols);
                tmp_cur_pts = convertUMatToPointVector(cur_gpu_pts);
                cur_pts = tmp_cur_pts;

                vector<uchar> tmp_status(gpu_status.cols);
                tmp_status = convertUMatToVector(gpu_status);
                status = tmp_status;

                int succ_num = 0;
                // std::cout << "status size: " << status.size() << std::endl;
                for (size_t i = 0; i < tmp_status.size(); i++)
                {
                    // printf("%c",status[i]);
                    if (tmp_status[i])
                        succ_num++;
                }
                if (succ_num < 10)
                {
                    cv::calcOpticalFlowPyrLK(
                        prev_umat,
                        cur_umat,
                        prev_gpu_pts,
                        cur_gpu_pts,
                        gpu_status,
                        cv::noArray(),
                        cv::Size(21, 21),
                        3);
                    vector<cv::Point2f> tmp1_cur_pts(cur_gpu_pts.cols);
                    tmp1_cur_pts = convertUMatToPointVector(cur_gpu_pts);
                    cur_pts = tmp1_cur_pts;

                    vector<uchar> tmp1_status(gpu_status.cols);
                    tmp1_status = convertUMatToVector(gpu_status);
                    status = tmp1_status;
                }
            }
            else
            {
                TicToc t;
                cv::calcOpticalFlowPyrLK(
                    prev_umat,        // 前一帧图像
                    cur_umat,         // 当前帧图像
                    prev_gpu_pts,     // 前一帧中的特征点
                    cur_gpu_pts,      // 当前帧中的跟踪点
                    gpu_status,       // 状态向量
                    cv::noArray(),    // 错误度量
                    cv::Size(21, 21), // 窗口大小
                    3);
                gpu_count++;
                append_feature_statistic(to_string(gpu_count) + "," + to_string(t.toc()) + "\n");

                vector<cv::Point2f> tmp1_cur_pts(cur_gpu_pts.cols);
                tmp1_cur_pts = convertUMatToPointVector(cur_gpu_pts);
                cur_pts = tmp1_cur_pts;

                vector<uchar> tmp1_status(gpu_status.cols);
                tmp1_status = convertUMatToVector(gpu_status);
                status = tmp1_status;
            }
            // std::cout << "status size: " << status.size() << std::endl;
            if (FLOW_BACK)
            {
                cv::UMat reverse_gpu_status;
                cv::UMat reverse_gpu_pts = prev_gpu_pts.clone();
                cv::calcOpticalFlowPyrLK(
                    cur_umat,           // 当前帧图像
                    prev_umat,          // 前一帧图像
                    cur_gpu_pts,        // 当前帧中的跟踪点
                    reverse_gpu_pts,    // 前一帧中的反向跟踪点
                    reverse_gpu_status, // 反向状态向量
                    cv::noArray(),      // 错误度量
                    cv::Size(21, 21),   // 窗口大小
                    1,                  // 金字塔层数
                    cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01),
                    cv::OPTFLOW_USE_INITIAL_FLOW // 使用初始估计
                );

                vector<cv::Point2f> reverse_pts(reverse_gpu_pts.cols);
                reverse_pts = convertUMatToPointVector(reverse_gpu_pts);

                vector<uchar> reverse_status(reverse_gpu_status.cols);
                reverse_status = convertUMatToVector(reverse_gpu_status);

                for (size_t i = 0; i < status.size(); i++)
                {
                    if (status[i] && reverse_status[i] && distance(prev_pts[i], reverse_pts[i]) <= 0.5)
                    {
                        status[i] = 1;
                    }
                    else
                        status[i] = 0;
                }
            }
            VINS_TIMING_MS("LK temporal gpu", t_og.toc());
        }
#endif

        for (int i = 0; i < int(cur_pts.size()); i++)
            if (status[i] && !inBorder(cur_pts[i]))
                status[i] = 0;
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        // ROS_DEBUG("temporal optical flow costs: %fms", t_o.toc());

        // printf("track cnt %d\n", (int)ids.size());
    }

    for (auto &n : track_cnt)
        n++;

    if (1)
    {
        // rejectWithF();
        ROS_DEBUG("set mask begins");
        TicToc t_m;
        setMask();
        VINS_TIMING_MS("setMask", t_m.toc());
        ROS_DEBUG("detect feature begins");

        int n_max_cnt = MAX_CNT - static_cast<int>(cur_pts.size());
        if (!USE_GPU)
        {
            if (n_max_cnt > 0)
            {
                TicToc t_t;
                if (mask.empty())
                    cout << "mask is empty " << endl;
                if (mask.type() != CV_8UC1)
                    cout << "mask type wrong " << endl;

                cv::goodFeaturesToTrack(cur_img, n_pts, MAX_CNT - cur_pts.size(), 0.01, MIN_DIST, mask);

                VINS_TIMING_MS("goodFeaturesToTrack cpu", t_t.toc());
                // cpu_corner_meanTime = cpu_corner_meanTime + t_t.toc();
                // statistic_file.appendText(to_string(cpu_count) + "," + to_string(t_t.toc()) + "\n");
                // printf("good feature to track costs: %fms\n", t_t.toc());
                // std::cout << "n_pts size: " << n_pts.size() << std::endl;
            }
            else
                n_pts.clear();
            // sum_n += n_pts.size();
            // printf("total point from non-gpu: %d\n",sum_n);
        }
#ifdef GPU_MODE
        // ROS_DEBUG("detect feature costs: %fms", t_t.toc());
        // printf("good feature to track costs: %fms\n", t_t.toc());
        else
        {
            if (n_max_cnt > 0)
            {
                if (mask.empty())
                    cout << "mask is empty " << endl;
                if (mask.type() != CV_8UC1)
                    cout << "mask type wrong " << endl;
                TicToc t_g;
                cv::UMat cur_umat = cur_img.getUMat(cv::ACCESS_READ);
                cv::UMat mask_umat = mask.getUMat(cv::ACCESS_READ);
                cv::UMat n_pts_gpu;

                cv::goodFeaturesToTrack(
                    cur_umat,                                   // 输入图像
                    n_pts_gpu,                                  // 输出角点
                    MAX_CNT - static_cast<int>(cur_pts.size()), // 最大角点数
                    0.01,                                       // 质量等级
                    MIN_DIST,                                   // 最小距离
                    mask_umat                                   // 掩码
                );

                if (!n_pts_gpu.empty())
                    n_pts = convertUMatToPointVector(n_pts_gpu);
                else
                    n_pts.clear();

                // gpu_count++;
                // statistic_file.appendText(to_string(gpu_count) + "," + to_string(t_g.toc()) + "\n");
                // gpu_corner_meanTime = gpu_corner_meanTime + t_g.toc();
                // std::cout << "gpu count: " << gpu_count << std::endl;
                // std::cout << "gpu corner mean time: " << gpu_corner_meanTime << std::endl;
                // std::cout << "n_pts size: " << n_pts.size() << std::endl;
                // sum_n += n_pts.size();
                // printf("total point from gpu: %d\n",sum_n);
                // printf("gpu good feature to track cost: %fms\n", t_g.toc());
                VINS_TIMING_MS("goodFeaturesToTrack gpu", t_g.toc());
            }
            else
                n_pts.clear();
        }
#endif

        ROS_DEBUG("add feature begins");
        TicToc t_a;
        addPoints();
        VINS_TIMING_MS("addPoints", t_a.toc());
    }

    cur_un_pts = undistortedPts(cur_pts, m_camera[0]);
    pts_velocity = ptsVelocity(ids, cur_un_pts, cur_un_pts_map, prev_un_pts_map);

    if (!_img1.empty() && stereo_cam)
    {
        ids_right.clear();
        cur_right_pts.clear();
        cur_un_right_pts.clear();
        right_pts_velocity.clear();
        cur_un_right_pts_map.clear();
        if (!cur_pts.empty())
        {
            // printf("stereo image; track feature on right image\n");

            vector<cv::Point2f> reverseLeftPts;
            vector<uchar> status, statusRightLeft;
            if (!USE_GPU_ACC_FLOW)
            {
                TicToc t_check;
                vector<float> err;
                // cur left ---- cur right
                cv::calcOpticalFlowPyrLK(cur_img, rightImg, cur_pts, cur_right_pts, status, err, cv::Size(21, 21), 5);
                // reverse check cur right ---- cur left
                if (FLOW_BACK)
                {
                    cv::calcOpticalFlowPyrLK(rightImg, cur_img, cur_right_pts, reverseLeftPts, statusRightLeft, err, cv::Size(21, 21), 5);
                    for (size_t i = 0; i < status.size(); i++)
                    {
                        if (status[i] && statusRightLeft[i] && inBorder(cur_right_pts[i]) && distance(cur_pts[i], reverseLeftPts[i]) <= 0.5)
                            status[i] = 1;
                        else
                            status[i] = 0;
                    }
                }
                VINS_TIMING_MS("LK stereo cpu", t_check.toc());
            }
#ifdef GPU_MODE
            else
            {
                TicToc t_og1;
                vector<float> err;

                cv::UMat cur_umat = cur_img.getUMat(cv::ACCESS_READ);
                cv::UMat right_umat = rightImg.getUMat(cv::ACCESS_READ);
                cv::Mat cur_pts_mat(cur_pts);
                cv::UMat cur_gpu_pts = cur_pts_mat.getUMat(cv::ACCESS_READ);
                cv::UMat cur_right_gpu_pts;
                cv::UMat gpu_status;
                // 使用OpenCL加速的光流计算
                cv::calcOpticalFlowPyrLK(
                    cur_umat,          // 第一幅图像
                    right_umat,        // 第二幅图像
                    cur_gpu_pts,       // 第一幅图像中的特征点
                    cur_right_gpu_pts, // 第二幅图像中的对应点
                    gpu_status,        // 状态向量
                    cv::noArray(),     // 错误度量
                    cv::Size(21, 21),  // 窗口大小
                    5                  // 金字塔层数
                );

                vector<cv::Point2f> tmp_cur_right_pts(cur_right_gpu_pts.cols);
                tmp_cur_right_pts = convertUMatToPointVector(cur_right_gpu_pts);
                cur_right_pts = tmp_cur_right_pts;

                vector<uchar> tmp_status(gpu_status.cols);
                tmp_status = convertUMatToVector(gpu_status);
                status = tmp_status;

                if (FLOW_BACK)
                {
                    cv::UMat reverseLeft_gpu_Pts;
                    cv::UMat status_gpu_RightLeft;
                    cv::calcOpticalFlowPyrLK(
                        right_umat,           // 第一幅图像（右图）
                        cur_umat,             // 第二幅图像（左图）
                        cur_right_gpu_pts,    // 右图中的特征点
                        reverseLeft_gpu_Pts,  // 左图中的对应点
                        status_gpu_RightLeft, // 状态向量
                        cv::noArray(),        // 错误度量
                        cv::Size(21, 21),     // 窗口大小
                        5);

                    vector<cv::Point2f> tmp_reverseLeft_Pts(reverseLeft_gpu_Pts.cols);
                    tmp_reverseLeft_Pts = convertUMatToPointVector(reverseLeft_gpu_Pts);
                    reverseLeftPts = tmp_reverseLeft_Pts;

                    vector<uchar> tmp1_status(status_gpu_RightLeft.cols);
                    tmp1_status = convertUMatToVector(status_gpu_RightLeft);
                    statusRightLeft = tmp1_status;

                    for (size_t i = 0; i < status.size(); i++)
                    {
                        if (status[i] && statusRightLeft[i] && inBorder(cur_right_pts[i]) && distance(cur_pts[i], reverseLeftPts[i]) <= 0.5)
                            status[i] = 1;
                        else
                            status[i] = 0;
                    }
                }
                VINS_TIMING_MS("LK stereo gpu", t_og1.toc());
            }
#endif
            ids_right = ids;
            reduceVector(cur_right_pts, status);
            reduceVector(ids_right, status);
            // only keep left-right pts
            /*
            reduceVector(cur_pts, status);
            reduceVector(ids, status);
            reduceVector(track_cnt, status);
            reduceVector(cur_un_pts, status);
            reduceVector(pts_velocity, status);
            */
            cur_un_right_pts = undistortedPts(cur_right_pts, m_camera[1]);
            right_pts_velocity = ptsVelocity(ids_right, cur_un_right_pts, cur_un_right_pts_map, prev_un_right_pts_map);
        }
        prev_un_right_pts_map = cur_un_right_pts_map;
    }
    if (SHOW_TRACK)
        drawTrack(cur_img, rightImg, ids, cur_pts, cur_right_pts, prevLeftPtsMap);

    prev_img = cur_img;
    prev_pts = cur_pts;
    prev_un_pts = cur_un_pts;
    prev_un_pts_map = cur_un_pts_map;
    prev_time = cur_time;
    hasPrediction = false;

    prevLeftPtsMap.clear();
    for (size_t i = 0; i < cur_pts.size(); i++)
        prevLeftPtsMap[ids[i]] = cur_pts[i];

    map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> featureFrame;
    for (size_t i = 0; i < ids.size(); i++)
    {
        int feature_id = ids[i];
        double x, y, z;
        x = cur_un_pts[i].x;
        y = cur_un_pts[i].y;
        z = 1;
        double p_u, p_v;
        p_u = cur_pts[i].x;
        p_v = cur_pts[i].y;
        int camera_id = 0;
        double velocity_x, velocity_y;
        velocity_x = pts_velocity[i].x;
        velocity_y = pts_velocity[i].y;

        Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
        xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
        featureFrame[feature_id].emplace_back(camera_id, xyz_uv_velocity);
    }

    if (!_img1.empty() && stereo_cam)
    {
        for (size_t i = 0; i < ids_right.size(); i++)
        {
            int feature_id = ids_right[i];
            double x, y, z;
            x = cur_un_right_pts[i].x;
            y = cur_un_right_pts[i].y;
            z = 1;
            double p_u, p_v;
            p_u = cur_right_pts[i].x;
            p_v = cur_right_pts[i].y;
            int camera_id = 1;
            double velocity_x, velocity_y;
            velocity_x = right_pts_velocity[i].x;
            velocity_y = right_pts_velocity[i].y;

            Eigen::Matrix<double, 7, 1> xyz_uv_velocity;
            xyz_uv_velocity << x, y, z, p_u, p_v, velocity_x, velocity_y;
            featureFrame[feature_id].emplace_back(camera_id, xyz_uv_velocity);
        }
    }

    // printf("feature track whole time %f\n", t_r.toc());
    VINS_TIMING_MS("trackImage total", t_r.toc());
    return featureFrame;
}

void FeatureTracker::rejectWithF()
{
    if (cur_pts.size() >= 8)
    {
        ROS_DEBUG("FM ransac begins");
        TicToc t_f;
        vector<cv::Point2f> un_cur_pts(cur_pts.size()), un_prev_pts(prev_pts.size());
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            Eigen::Vector3d tmp_p;
            m_camera[0]->liftProjective(Eigen::Vector2d(cur_pts[i].x, cur_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + col / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + row / 2.0;
            un_cur_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());

            m_camera[0]->liftProjective(Eigen::Vector2d(prev_pts[i].x, prev_pts[i].y), tmp_p);
            tmp_p.x() = FOCAL_LENGTH * tmp_p.x() / tmp_p.z() + col / 2.0;
            tmp_p.y() = FOCAL_LENGTH * tmp_p.y() / tmp_p.z() + row / 2.0;
            un_prev_pts[i] = cv::Point2f(tmp_p.x(), tmp_p.y());
        }

        vector<uchar> status;
        cv::findFundamentalMat(un_cur_pts, un_prev_pts, cv::FM_RANSAC, F_THRESHOLD, 0.99, status);
        int size_a = cur_pts.size();
        reduceVector(prev_pts, status);
        reduceVector(cur_pts, status);
        reduceVector(cur_un_pts, status);
        reduceVector(ids, status);
        reduceVector(track_cnt, status);
        ROS_DEBUG("FM ransac: %d -> %lu: %f", size_a, cur_pts.size(), 1.0 * cur_pts.size() / size_a);
        ROS_DEBUG("FM ransac costs: %fms", t_f.toc());
        VINS_TIMING_MS("FM RANSAC", t_f.toc());
    }
}

void FeatureTracker::readIntrinsicParameter(const vector<string> &calib_file)
{
    for (size_t i = 0; i < calib_file.size(); i++)
    {
        ROS_INFO("reading paramerter of camera %s", calib_file[i].c_str());
        camodocal::CameraPtr camera = CameraFactory::instance()->generateCameraFromYamlFile(calib_file[i]);
        m_camera.push_back(camera);
    }
    if (calib_file.size() == 2)
        stereo_cam = 1;
}

void FeatureTracker::showUndistortion(const string &name)
{
    cv::Mat undistortedImg(row + 600, col + 600, CV_8UC1, cv::Scalar(0));
    vector<Eigen::Vector2d> distortedp, undistortedp;
    for (int i = 0; i < col; i++)
        for (int j = 0; j < row; j++)
        {
            Eigen::Vector2d a(i, j);
            Eigen::Vector3d b;
            m_camera[0]->liftProjective(a, b);
            distortedp.push_back(a);
            undistortedp.push_back(Eigen::Vector2d(b.x() / b.z(), b.y() / b.z()));
            // printf("%f,%f->%f,%f,%f\n)\n", a.x(), a.y(), b.x(), b.y(), b.z());
        }
    for (int i = 0; i < int(undistortedp.size()); i++)
    {
        cv::Mat pp(3, 1, CV_32FC1);
        pp.at<float>(0, 0) = undistortedp[i].x() * FOCAL_LENGTH + col / 2;
        pp.at<float>(1, 0) = undistortedp[i].y() * FOCAL_LENGTH + row / 2;
        pp.at<float>(2, 0) = 1.0;
        // cout << trackerData[0].K << endl;
        // printf("%lf %lf\n", p.at<float>(1, 0), p.at<float>(0, 0));
        // printf("%lf %lf\n", pp.at<float>(1, 0), pp.at<float>(0, 0));
        if (pp.at<float>(1, 0) + 300 >= 0 && pp.at<float>(1, 0) + 300 < row + 600 && pp.at<float>(0, 0) + 300 >= 0 && pp.at<float>(0, 0) + 300 < col + 600)
        {
            undistortedImg.at<uchar>(pp.at<float>(1, 0) + 300, pp.at<float>(0, 0) + 300) = cur_img.at<uchar>(distortedp[i].y(), distortedp[i].x());
        }
        else
        {
            // ROS_ERROR("(%f %f) -> (%f %f)", distortedp[i].y, distortedp[i].x, pp.at<float>(1, 0), pp.at<float>(0, 0));
        }
    }
    // turn the following code on if you need
    // cv::imshow(name, undistortedImg);
    // cv::waitKey(0);
}

vector<cv::Point2f> FeatureTracker::undistortedPts(vector<cv::Point2f> &pts, camodocal::CameraPtr cam)
{
    vector<cv::Point2f> un_pts;
    for (unsigned int i = 0; i < pts.size(); i++)
    {
        Eigen::Vector2d a(pts[i].x, pts[i].y);
        Eigen::Vector3d b;
        cam->liftProjective(a, b);
        un_pts.push_back(cv::Point2f(b.x() / b.z(), b.y() / b.z()));
    }
    return un_pts;
}

vector<cv::Point2f> FeatureTracker::ptsVelocity(vector<int> &ids, vector<cv::Point2f> &pts,
                                                map<int, cv::Point2f> &cur_id_pts, map<int, cv::Point2f> &prev_id_pts)
{
    vector<cv::Point2f> pts_velocity;
    cur_id_pts.clear();
    for (unsigned int i = 0; i < ids.size(); i++)
    {
        cur_id_pts.insert(make_pair(ids[i], pts[i]));
    }

    // caculate points velocity
    if (!prev_id_pts.empty())
    {
        double dt = cur_time - prev_time;

        for (unsigned int i = 0; i < pts.size(); i++)
        {
            std::map<int, cv::Point2f>::iterator it;
            it = prev_id_pts.find(ids[i]);
            if (it != prev_id_pts.end())
            {
                double v_x = (pts[i].x - it->second.x) / dt;
                double v_y = (pts[i].y - it->second.y) / dt;
                pts_velocity.push_back(cv::Point2f(v_x, v_y));
            }
            else
                pts_velocity.push_back(cv::Point2f(0, 0));
        }
    }
    else
    {
        for (unsigned int i = 0; i < cur_pts.size(); i++)
        {
            pts_velocity.push_back(cv::Point2f(0, 0));
        }
    }
    return pts_velocity;
}

void FeatureTracker::drawTrack(const cv::Mat &imLeft, const cv::Mat &imRight,
                               vector<int> &curLeftIds,
                               vector<cv::Point2f> &curLeftPts,
                               vector<cv::Point2f> &curRightPts,
                               map<int, cv::Point2f> &prevLeftPtsMap)
{
    // int rows = imLeft.rows;
    int cols = imLeft.cols;
    if (!imRight.empty() && stereo_cam)
        cv::hconcat(imLeft, imRight, imTrack);
    else
        imTrack = imLeft.clone();
    cv::cvtColor(imTrack, imTrack, cv::COLOR_GRAY2RGB);

    for (size_t j = 0; j < curLeftPts.size(); j++)
    {
        double len = std::min(1.0, 1.0 * track_cnt[j] / 20);
        cv::circle(imTrack, curLeftPts[j], 2, cv::Scalar(255 * (1 - len), 0, 255 * len), 2);
    }
    if (!imRight.empty() && stereo_cam)
    {
        for (size_t i = 0; i < curRightPts.size(); i++)
        {
            cv::Point2f rightPt = curRightPts[i];
            rightPt.x += cols;
            cv::circle(imTrack, rightPt, 2, cv::Scalar(0, 255, 0), 2);
            // cv::Point2f leftPt = curLeftPtsTrackRight[i];
            // cv::line(imTrack, leftPt, rightPt, cv::Scalar(0, 255, 0), 1, 8, 0);
        }
    }

    map<int, cv::Point2f>::iterator mapIt;
    for (size_t i = 0; i < curLeftIds.size(); i++)
    {
        int id = curLeftIds[i];
        mapIt = prevLeftPtsMap.find(id);
        if (mapIt != prevLeftPtsMap.end())
        {
            cv::arrowedLine(imTrack, curLeftPts[i], mapIt->second, cv::Scalar(0, 255, 0), 1, 8, 0, 0.2);
        }
    }

    // draw prediction
    /*
    for(size_t i = 0; i < predict_pts_debug.size(); i++)
    {
        cv::circle(imTrack, predict_pts_debug[i], 2, cv::Scalar(0, 170, 255), 2);
    }
    */
    // printf("predict pts size %d \n", (int)predict_pts_debug.size());

    // cv::Mat imCur2Compress;
    // cv::resize(imCur2, imCur2Compress, cv::Size(cols, rows / 2));
}

void FeatureTracker::setPrediction(map<int, Eigen::Vector3d> &predictPts)
{
    hasPrediction = true;
    predict_pts.clear();
    predict_pts_debug.clear();
    map<int, Eigen::Vector3d>::iterator itPredict;
    for (size_t i = 0; i < ids.size(); i++)
    {
        // printf("prevLeftId size %d prevLeftPts size %d\n",(int)prevLeftIds.size(), (int)prevLeftPts.size());
        int id = ids[i];
        itPredict = predictPts.find(id);
        if (itPredict != predictPts.end())
        {
            Eigen::Vector2d tmp_uv;
            m_camera[0]->spaceToPlane(itPredict->second, tmp_uv);
            predict_pts.push_back(cv::Point2f(tmp_uv.x(), tmp_uv.y()));
            predict_pts_debug.push_back(cv::Point2f(tmp_uv.x(), tmp_uv.y()));
        }
        else
            predict_pts.push_back(prev_pts[i]);
    }
}

void FeatureTracker::removeOutliers(set<int> &removePtsIds)
{
    std::set<int>::iterator itSet;
    vector<uchar> status;
    for (size_t i = 0; i < ids.size(); i++)
    {
        itSet = removePtsIds.find(ids[i]);
        if (itSet != removePtsIds.end())
            status.push_back(0);
        else
            status.push_back(1);
    }

    reduceVector(prev_pts, status);
    reduceVector(ids, status);
    reduceVector(track_cnt, status);
}

cv::Mat FeatureTracker::getTrackImage()
{
    return imTrack;
}
