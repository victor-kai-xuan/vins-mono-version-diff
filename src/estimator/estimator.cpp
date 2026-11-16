/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 *
 * This file is part of VINS.
 *
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "estimator.h"
#include "../utility/visualization.h"
#include "../utility/utility.h"
#include "../utility/vins_timing.h"
#include "../utility/tic_toc.h"
#include "../utility/async_file_logger.h"

#include <chrono>
#include <ctime>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <algorithm>

namespace
{
/* Meyers singleton: global Estimator (rosNodeTest.cpp) may construct before main();
 * namespace-scope mutex + file stream have undefined init order vs. that object.
 * Function-local static is initialized on first use in a thread-safe way (C++11). */
struct DriftLogCtx
{
    std::mutex mu;
    std::string path;
    bool open{false};

    static std::string wall_prefix()
    {
        const auto now = std::chrono::system_clock::now();
        const std::time_t t = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
#if defined(_WIN32)
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        std::ostringstream oss;
        oss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
        oss << '.' << std::setfill('0') << std::setw(3) << ms.count();
        return oss.str();
    }

    void append_line(const std::string &line)
    {
        std::lock_guard<std::mutex> lk(mu);
        if (!open)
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
            const auto now = std::chrono::system_clock::now();
            const std::time_t tt = std::chrono::system_clock::to_time_t(now);
            std::tm tm{};
#if defined(_WIN32)
            localtime_s(&tm, &tt);
#else
            localtime_r(&tt, &tm);
#endif
            std::ostringstream ts;
            ts << std::put_time(&tm, "%Y%m%d_%H%M%S");
            path = OUTPUT_FOLDER + "/result_" + ts.str() + ".txt";
            open = true;
            AsyncFileLogger::instance().write(path, "# VINS drift debug -> " + path + "\n");
        }
        // 只入队, 真正写盘在 vins_logw 线程, 调用方(后端/持锁区)不会被存储阻塞
        AsyncFileLogger::instance().write(path, wall_prefix() + ' ' + line + '\n');
    }

    void close_stream()
    {
        std::lock_guard<std::mutex> lk(mu);
        if (open)
            AsyncFileLogger::instance().close(path);
        open = false;
    }
};

static DriftLogCtx &drift_ctx()
{
    static DriftLogCtx ctx;
    return ctx;
}

void drift_log_line(const std::string &line)
{
    drift_ctx().append_line(line);
}

void drift_log_close()
{
    drift_ctx().close_stream();
}

std::string drift_fmt3(const Eigen::Vector3d &v)
{
    std::ostringstream o;
    o << std::fixed << std::setprecision(9) << v.x() << ' ' << v.y() << ' ' << v.z();
    return o.str();
}

void drift_log_preintegration(const std::string &tag, IntegrationBase *p)
{
    if (!p)
    {
        drift_log_line(std::string("PREINT_") + tag + " null");
        return;
    }
    std::ostringstream os;
    os << std::fixed << std::setprecision(9);
    os << "PREINT_" << tag << " sum_dt=" << p->sum_dt << " dp=" << drift_fmt3(p->delta_p) << " dv=" << drift_fmt3(p->delta_v)
       << " dq_wxyz=" << p->delta_q.w() << ' ' << p->delta_q.x() << ' ' << p->delta_q.y() << ' ' << p->delta_q.z()
       << " ba=" << drift_fmt3(p->linearized_ba) << " bg=" << drift_fmt3(p->linearized_bg) << " n_steps=" << p->dt_buf.size()
       << " cov_trace=" << p->covariance.trace() << " jac_absmax=" << p->jacobian.cwiseAbs().maxCoeff();
    drift_log_line(os.str());
}

void drift_log_sliding_window(Estimator &e, const char *tag)
{
    std::ostringstream os;
    os << std::fixed << std::setprecision(9);
    os << "WINDOW_" << tag << " solver_flag=" << static_cast<int>(e.solver_flag) << " frame_count=" << e.frame_count
       << " marg=" << static_cast<int>(e.marginalization_flag);
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        Eigen::Quaterniond q(e.Rs[i]);
        os << " |i" << i << " t_header=" << e.Headers[i] << " P=" << drift_fmt3(e.Ps[i]) << " V=" << drift_fmt3(e.Vs[i])
           << " ypr_deg=" << drift_fmt3(Utility::R2ypr(e.Rs[i])) << " Ba=" << drift_fmt3(e.Bas[i]) << " Bg=" << drift_fmt3(e.Bgs[i])
           << " q_wxyz=" << q.w() << ',' << q.x() << ',' << q.y() << ',' << q.z();
    }
    drift_log_line(os.str());
}

void drift_log_feature_manager(Estimator &e, const char *stage)
{
    int n = 0, with_depth = 0;
    double depth_sum = 0.0;
    double depth_min = 1e100;
    double depth_max = -1.0;
    std::ostringstream sample;
    int k = 0;
    for (const auto &f : e.f_manager.feature)
    {
        n++;
        if (f.estimated_depth > 0)
        {
            with_depth++;
            depth_sum += f.estimated_depth;
            depth_min = std::min(depth_min, f.estimated_depth);
            depth_max = std::max(depth_max, f.estimated_depth);
        }
        if (k < 50)
        {
            sample << "id=" << f.feature_id << ",sf=" << f.start_frame << ",nobs=" << f.feature_per_frame.size() << ",d=" << f.estimated_depth
                   << ",sol=" << f.solve_flag << ";";
            k++;
        }
    }
    std::ostringstream os;
    os << std::fixed << std::setprecision(9);
    os << "FEATURES_" << stage << " total=" << n << " depth_ok=" << with_depth;
    if (with_depth > 0)
        os << " depth_mean=" << (depth_sum / with_depth) << " depth_min=" << depth_min << " depth_max=" << depth_max;
    os << " track_last=" << e.f_manager.last_track_num << " parallax=" << e.f_manager.last_average_parallax
       << " new_feat=" << e.f_manager.new_feature_num << " long_trk=" << e.f_manager.long_track_num;
    os << " sample={" << sample.str() << "}";
    drift_log_line(os.str());
}

void drift_log_image_obs(const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &image, double header, int frame_count,
                         Estimator::MarginalizationFlag marg)
{
    std::ostringstream os;
    os << std::fixed << std::setprecision(9);
    os << "IMAGE header=" << header << " frame_count=" << frame_count << " n_ids=" << image.size()
       << " marg=" << static_cast<int>(marg);
    int cnt = 0;
    for (const auto &kv : image)
    {
        if (cnt >= 60)
            break;
        os << " |fid=" << kv.first;
        for (const auto &cam_pt : kv.second)
        {
            const auto &m = cam_pt.second;
            os << " cam=" << cam_pt.first << " xyz=" << m(0) << ',' << m(1) << ',' << m(2) << " uv=" << m(3) << ',' << m(4)
               << " vel=" << m(5) << ',' << m(6);
        }
        cnt++;
    }
    if (image.size() > static_cast<size_t>(cnt))
        os << " ...truncated";
    drift_log_line(os.str());
}
} // namespace

Estimator::Estimator() : f_manager{Rs}
{
    ROS_INFO("init begins");
    initThreadFlag = false;
    firstMargin = true;
    clearState();
}

Estimator::~Estimator()
{
    delete estimatorMargin;

    if (!imu_frame_count_log_path_.empty())
        AsyncFileLogger::instance().close(imu_frame_count_log_path_);

    drift_log_close();
    AsyncFileLogger::instance().flush();

    if (MULTIPLE_THREAD)
    {
        processThread.join();
        printf("join thread \n");
    }

    delete ceres_context_; // 后端线程已退出, 不会再用到
}

void Estimator::clearState()
{
    mProcess.lock();
    while (!accBuf.empty())
        accBuf.pop();
    while (!gyrBuf.empty())
        gyrBuf.pop();
    while (!featureBuf.empty())
        featureBuf.pop();

    imu_received_total_.store(0, std::memory_order_relaxed);
    imu_received_total_at_last_image_ = 0;
    imu_frame_count_log_inited_ = false;
    if (!imu_frame_count_log_path_.empty())
        AsyncFileLogger::instance().close(imu_frame_count_log_path_);
    imu_frame_count_log_path_.clear();
    imu_warmup_done_ = false;

    prevTime = -1;
    curTime = 0;
    openExEstimation = 0;
    initP = Eigen::Vector3d(0, 0, 0);
    initR = Eigen::Matrix3d::Identity();
    inputImageCnt = 0;
    initFirstPoseFlag = false;
    firstMargin = true;

    for (int i = 0; i < WINDOW_SIZE + 1; i++)
    {
        Rs[i].setIdentity();
        Ps[i].setZero();
        Vs[i].setZero();
        Bas[i].setZero();
        Bgs[i].setZero();
        dt_buf[i].clear();
        linear_acceleration_buf[i].clear();
        angular_velocity_buf[i].clear();

        if (pre_integrations[i] != nullptr)
        {
            delete pre_integrations[i];
            pre_integrations[i] = nullptr;
        }
        pre_integrations[i] = nullptr;
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = Vector3d::Zero();
        ric[i] = Matrix3d::Identity();
    }

    first_imu = false,
    sum_of_back = 0;
    sum_of_front = 0;
    frame_count = 0;
    frame_idx = 0;
    solver_flag = INITIAL;
    initial_timestamp = 0;
    all_image_frame.clear();

    if (tmp_pre_integration != nullptr)
    {
        delete tmp_pre_integration;
        tmp_pre_integration = nullptr;
    }

    tmp_pre_integration = nullptr;
    if (MULTIPLE_THREAD)
    {
        if (estimatorMargin != nullptr)
        {
            estimatorMargin->mMarginalization.lock();
            estimatorMargin->clearState();
            estimatorMargin->mMarginalization.unlock();
        }
        if (last_marginalization_info != nullptr)
        {
            delete last_marginalization_info;
            last_marginalization_info = nullptr;
        }

        last_marginalization_info = nullptr;
        last_marginalization_parameter_blocks.clear();
    }
    else
    {
        if (last_marginalization_info != nullptr)
        {
            delete last_marginalization_info;
            last_marginalization_info = nullptr;
        }

        last_marginalization_info = nullptr;
        last_marginalization_parameter_blocks.clear();
    }
    f_manager.clearState();

    failure_occur = 0;

    drift_log_line("EVENT clearState estimator reset");

    mProcess.unlock();
}

void Estimator::setParameter()
{
    mProcess.lock();
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = TIC[i];
        ric[i] = RIC[i];
        cout << " exitrinsic cam " << i << endl
             << ric[i] << endl
             << tic[i].transpose() << endl;
    }
    f_manager.setRic(ric);
    ProjectionTwoFrameOneCamFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    ProjectionTwoFrameTwoCamFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    ProjectionOneFrameTwoCamFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
    td = TD;
    g = G;
    cout << "set g " << g.transpose() << endl;
    featureTracker.readIntrinsicParameter(CAM_NAMES);

    {
        std::ostringstream cf;
        cf << "CONFIG OUTPUT_FOLDER=" << OUTPUT_FOLDER << " USE_IMU=" << USE_IMU << " STEREO=" << STEREO << " NUM_OF_CAM=" << NUM_OF_CAM
           << " ESTIMATE_EXTRINSIC=" << ESTIMATE_EXTRINSIC << " G=" << drift_fmt3(G) << " ACC_N=" << ACC_N << " ACC_W=" << ACC_W
           << " GYR_N=" << GYR_N << " GYR_W=" << GYR_W << " TD=" << TD;
        for (int c = 0; c < NUM_OF_CAM; c++)
            cf << " |cam" << c << " tic=" << drift_fmt3(TIC[c]);
        cf << " drift_log_dir=" << OUTPUT_FOLDER;
        drift_log_line(cf.str());
    }

    std::cout << "MULTIPLE_THREAD is " << MULTIPLE_THREAD << '\n';
    if (MULTIPLE_THREAD && !initThreadFlag)
    {
        initThreadFlag = true;
        processThread = std::thread(&Estimator::processMeasurements, this);
        Utility::set_thread_affinity(processThread.native_handle(), {4, 5, 6, 7});
    }

    if (MULTIPLE_THREAD)
    {
        estimatorMargin = new EstimatorMargin();
        pthread_setname_np(processThread.native_handle(), "vins_backend");
    }
    mProcess.unlock();
}

void Estimator::changeSensorType(int use_imu, int use_stereo)
{
    bool restart = false;
    mProcess.lock();
    if (!use_imu && !use_stereo)
        printf("at least use two sensors! \n");
    else
    {
        if (USE_IMU != use_imu)
        {
            USE_IMU = use_imu;
            if (USE_IMU)
            {
                // reuse imu; restart system
                restart = true;
            }
            else
            {
                if (last_marginalization_info != nullptr)
                    delete last_marginalization_info;

                tmp_pre_integration = nullptr;
                last_marginalization_info = nullptr;
                last_marginalization_parameter_blocks.clear();
            }
        }

        STEREO = use_stereo;
        printf("use imu %d use stereo %d\n", USE_IMU, STEREO);
    }
    mProcess.unlock();
    if (restart)
    {
        clearState();
        setParameter();
    }
}

void Estimator::inputImage(double t, const cv::Mat &_img, const cv::Mat &_img1)
{
    inputImageCnt++;
    map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> featureFrame;
    TicToc featureTrackerTime;

    if (_img1.empty())
        featureFrame = featureTracker.trackImage(t, _img);
    else
        featureFrame = featureTracker.trackImage(t, _img, _img1);
    printf("featureTracker time: %f\n", featureTrackerTime.toc());
    VINS_TIMING_MS("featureTracker trackImage", featureTrackerTime.toc());

    if (SHOW_TRACK)
    {
        cv::Mat imgTrack = featureTracker.getTrackImage();
        pubTrackImage(imgTrack, t);
    }

    if (MULTIPLE_THREAD)
    {
        //if (inputImageCnt % 2 == 0)
        //{
            mBuf.lock();
            featureBuf.push(make_pair(t, featureFrame));
            mBuf.unlock();
        //}
    }
    else
    {
        mBuf.lock();
        featureBuf.push(make_pair(t, featureFrame));
        mBuf.unlock();
        TicToc processTime;
        processMeasurements();
        VINS_TIMING_MS("processMeasurements (single-thread)", processTime.toc());
    }
}

void Estimator::inputIMU(double t, const Vector3d &linearAcceleration, const Vector3d &angularVelocity)
{
    imu_received_total_.fetch_add(1, std::memory_order_relaxed);

    mBuf.lock();
    accBuf.push(make_pair(t, linearAcceleration));
    gyrBuf.push(make_pair(t, angularVelocity));
    // printf("input imu with time %f \n", t);
    mBuf.unlock();

    if (solver_flag == NON_LINEAR)
    {
        mPropagate.lock();
        fastPredictIMU(t, linearAcceleration, angularVelocity);
        pubLatestOdometry(latest_P, latest_Q, latest_V, t);
        mPropagate.unlock();
    }
}

void Estimator::inputFeature(double t, const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &featureFrame)
{
    ROS_ERROR("deprecated at VINS-Fusion");
    assert(0);
    mBuf.lock();
    featureBuf.push(make_pair(t, featureFrame));
    mBuf.unlock();

    if (!MULTIPLE_THREAD)
        processMeasurements();
}

bool Estimator::getIMUInterval(double t0, double t1, vector<pair<double, Eigen::Vector3d>> &accVector,
                               vector<pair<double, Eigen::Vector3d>> &gyrVector)
{
    if (accBuf.empty())
    {
        printf("not receive imu\n");
        return false;
    }
    // printf("get imu from %f %f\n", t0, t1);
    // printf("imu fornt time %f   imu end time %f\n", accBuf.front().first, accBuf.back().first);
    if (t1 <= accBuf.back().first)
    {
        while (accBuf.front().first <= t0)
        {
            // std::cout << "t_imu: " << std::fixed << accBuf.front().first << "  t_0: " << std::fixed << t0 << "   gyr_buf size: " << gyrBuf.size() << std::endl;
            // std::cout << "1) acc pop" << std::endl;
            accBuf.pop();
            // std::cout << "1) gyr pop" << std::endl;
            gyrBuf.pop();
        }
        while (accBuf.front().first < t1)
        {
            accVector.push_back(accBuf.front());
            // std::cout << "2) acc pop" << std::endl;
            accBuf.pop();
            gyrVector.push_back(gyrBuf.front());
            // std::cout << "2) gyr pop" << std::endl;
            gyrBuf.pop();
        }
        accVector.push_back(accBuf.front());
        gyrVector.push_back(gyrBuf.front());
    }
    else
    {
        printf("wait for imu\n");
        return false;
    }
    return true;
}

bool Estimator::IMUAvailable(double t)
{
    if (!accBuf.empty() && t <= accBuf.back().first)
        return true;
    else
        return false;
}

void Estimator::processMeasurements()
{
    while (1)
    {
        // cout << "[processMeasurements]  loop - start" << endl;

        pair<double, map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>>> feature;
        vector<pair<double, Eigen::Vector3d>> accVector, gyrVector;
        if (!featureBuf.empty())
        {
            // cout << "1" << endl;
            feature = featureBuf.front();
            curTime = feature.first + td;
            // std::cout << "t0: " << std::fixed << curTime << std::endl;
            while (1)
            {
                if ((!USE_IMU || IMUAvailable(feature.first + td)))
                    break;
                else
                {
                    printf("wait for imu ... \n");
                    if (!MULTIPLE_THREAD)
                        return;
                    std::chrono::milliseconds dura(5);
                    std::this_thread::sleep_for(dura);
                }
            }
            // cout << "2" << endl;
            mBuf.lock();
            if (USE_IMU)
            {
                // cout << "2-1)" << endl;
                if (!imu_warmup_done_)
                {
                    const size_t imu_in_window = countImuInBuffer(prevTime, curTime);
                    if (imu_in_window < imu_warmup_min_used_)
                    {
                        // Drop this image/feature frame; wait until IMU coverage is sufficient.
                        featureBuf.pop();
                        mBuf.unlock();
                        prevTime = curTime;
                        continue;
                    }
                    imu_warmup_done_ = true;
                    imu_received_total_at_last_image_ = imu_received_total_.load(std::memory_order_relaxed);
                }

                const double imu_buf_front_time_before = accBuf.empty() ? 0.0 : accBuf.front().first;
                const double imu_buf_back_time_before = accBuf.empty() ? 0.0 : accBuf.back().first;

                if (getIMUInterval(prevTime, curTime, accVector, gyrVector))
                {
                    const uint64_t imu_total_now = imu_received_total_.load(std::memory_order_relaxed);
                    const uint64_t imu_received_between = imu_total_now - imu_received_total_at_last_image_;
                    imu_received_total_at_last_image_ = imu_total_now;

                    uint64_t out_of_order_count = 0;
                    uint64_t gap_count = 0;
                    double dt_mean = 0.0, dt_std = 0.0;
                    double dt_min = 0.0, dt_max = 0.0;
                    double a_norm_mean = 0.0;
                    double w_norm_mean = 0.0;

                    if (accVector.size() >= 1)
                    {
                        double sum_a = 0.0;
                        for (const auto &p : accVector)
                            sum_a += p.second.norm();
                        a_norm_mean = sum_a / static_cast<double>(accVector.size());
                    }
                    if (gyrVector.size() >= 1)
                    {
                        double sum_w = 0.0;
                        for (const auto &p : gyrVector)
                            sum_w += p.second.norm();
                        w_norm_mean = sum_w / static_cast<double>(gyrVector.size());
                    }

                    // dt statistics between consecutive IMU samples inside this image-pair window
                    if (accVector.size() >= 2)
                    {
                        bool first_dt = true;
                        double sum_dt = 0.0;
                        double sum_dt2 = 0.0;
                        uint64_t dt_count = 0;

                        for (size_t i = 1; i < accVector.size(); i++)
                        {
                            const double dt = accVector[i].first - accVector[i - 1].first;
                            if (dt <= 0.0)
                            {
                                out_of_order_count++;
                                continue;
                            }

                            if (first_dt)
                            {
                                dt_min = dt;
                                dt_max = dt;
                                first_dt = false;
                            }
                            else
                            {
                                if (dt < dt_min)
                                    dt_min = dt;
                                if (dt > dt_max)
                                    dt_max = dt;
                            }

                            sum_dt += dt;
                            sum_dt2 += dt * dt;
                            dt_count++;
                        }

                        if (dt_count > 0)
                        {
                            dt_mean = sum_dt / static_cast<double>(dt_count);
                            const double mean2 = dt_mean * dt_mean;
                            const double e2 = sum_dt2 / static_cast<double>(dt_count);
                            const double var = std::max(0.0, e2 - mean2);
                            dt_std = std::sqrt(var);

                            const double gap_threshold = std::max(0.0, 3.0 * dt_mean);
                            if (gap_threshold > 0.0)
                            {
                                for (size_t i = 1; i < accVector.size(); i++)
                                {
                                    const double dt = accVector[i].first - accVector[i - 1].first;
                                    if (dt > gap_threshold)
                                        gap_count++;
                                }
                            }
                        }
                    }

                    logImuFrameCount(prevTime, curTime,
                                     imu_received_between, accVector.size(),
                                     dt_mean, dt_std, dt_min, dt_max,
                                     out_of_order_count, gap_count,
                                     a_norm_mean, w_norm_mean,
                                     imu_buf_front_time_before, imu_buf_back_time_before);

                    {
                        std::ostringstream os;
                        os << std::fixed << std::setprecision(9);
                        os << "IMU_IMAGE_PAIR t0=" << prevTime << " t1=" << curTime << " imu_recv_between=" << imu_received_between
                           << " imu_used=" << accVector.size() << " dt_mean=" << dt_mean << " dt_std=" << dt_std << " dt_min=" << dt_min
                           << " dt_max=" << dt_max << " out_of_order=" << out_of_order_count << " gap=" << gap_count
                           << " a_norm_mean=" << a_norm_mean << " w_norm_mean=" << w_norm_mean << " buf_front=" << imu_buf_front_time_before
                           << " buf_back=" << imu_buf_back_time_before;
                        drift_log_line(os.str());
                    }
                }
                // cout << "2-2)" << endl;
            }

            featureBuf.pop();
            mBuf.unlock();

            // cout << "3" << endl;
            if (USE_IMU)
            {
                if (!initFirstPoseFlag)
                    initFirstIMUPose(accVector);
                for (size_t i = 0; i < accVector.size(); i++)
                {
                    double dt;
                    if (i == 0)
                        dt = accVector[i].first - prevTime;
                    else if (i == accVector.size() - 1)
                        dt = curTime - accVector[i - 1].first;
                    else
                        dt = accVector[i].first - accVector[i - 1].first;
                    processIMU(accVector[i].first, dt, accVector[i].second, gyrVector[i].second);
                }
            }
            // cout << "4" << endl;
            mProcess.lock();

            TicToc estimatorTime;
            processImage(feature.second, feature.first);
            prevTime = curTime;

            // cout << "5" << endl;

            printStatistics(*this, estimatorTime.toc());

            VINS_TIMING_MS("processImage", estimatorTime.toc());

            std_msgs::msg::Header header;
            header.frame_id = "world";

            int sec_ts = (int)feature.first;
            uint nsec_ts = (uint)((feature.first - sec_ts) * 1e9);
            header.stamp.sec = sec_ts;
            header.stamp.nanosec = nsec_ts;

            pubOdometry(*this, header, estimatorTime.toc());
            // cout << "5-1" << endl;
            pubKeyPoses(*this, header);
            // cout << "5-2" << endl;
            pubCameraPose(*this, header);
            // cout << "5-3" << endl;
            pubPointCloud(*this, header);
            // cout << "5-4" << endl;
            pubKeyframe(*this);
            // cout << "5-5" << endl;
            pubTF(*this, header);
            VINS_TIMING_MS("processImage+publish", estimatorTime.toc());
            // cout << "5-6" << endl;
            mProcess.unlock();

            // cout << "6" << endl;

            // assert(0);

            // ROS_INFO("Frame count:%d", frame_count);
        }
        // cout << "[processMeasurements]  loop - end" << endl;

        if (!MULTIPLE_THREAD)
            break;

        std::chrono::milliseconds dura(2);
        std::this_thread::sleep_for(dura);
    }
}

size_t Estimator::countImuInBuffer(double t0, double t1) const
{
    if (accBuf.empty())
        return 0;
    if (t1 <= t0)
        return 0;

    // Count IMU samples with timestamps in (t0, t1], without modifying the queue.
    size_t cnt = 0;
    auto tmp = accBuf; // copy
    while (!tmp.empty())
    {
        const double t = tmp.front().first;
        if (t > t0 && t <= t1)
            cnt++;
        tmp.pop();
    }
    return cnt;
}

void Estimator::initImuFrameCountLogIfNeeded()
{
    if (imu_frame_count_log_inited_)
        return;

    try
    {
        std::filesystem::create_directories(OUTPUT_FOLDER);
    }
    catch (...)
    {
    }

    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif

    std::ostringstream ts;
    ts << std::put_time(&tm, "%Y%m%d_%H%M%S");

    imu_frame_count_log_path_ = OUTPUT_FOLDER + "/imu_counts_per_image_pair_" + ts.str() + ".txt";
    imu_frame_count_log_inited_ = true;
    AsyncFileLogger::instance().write(imu_frame_count_log_path_,
                                      "# t0 t1 imu_received_between_images imu_used_for_fusion"
                                      " dt_mean dt_std dt_min dt_max out_of_order_count gap_count a_norm_mean w_norm_mean"
                                      " imu_buf_front_time imu_buf_back_time\n");
}

void Estimator::logImuFrameCount(double t0, double t1,
                                 uint64_t imu_received_between_images,
                                 size_t imu_used_for_fusion,
                                 double dt_mean, double dt_std, double dt_min, double dt_max,
                                 uint64_t out_of_order_count, uint64_t gap_count,
                                 double a_norm_mean, double w_norm_mean,
                                 double imu_buf_front_time, double imu_buf_back_time)
{
    if (!USE_IMU)
        return;
    if (t0 <= 0.0 || t1 <= 0.0 || t1 < t0)
        return;

    initImuFrameCountLogIfNeeded();
    if (!imu_frame_count_log_inited_)
        return;

    std::ostringstream os;
    os << std::fixed << std::setprecision(6)
       << t0 << " " << t1 << " "
       << imu_received_between_images << " "
       << imu_used_for_fusion << " "
       << dt_mean << " " << dt_std << " " << dt_min << " " << dt_max << " "
       << out_of_order_count << " " << gap_count << " "
       << a_norm_mean << " " << w_norm_mean << " "
       << imu_buf_front_time << " " << imu_buf_back_time << "\n";
    AsyncFileLogger::instance().write(imu_frame_count_log_path_, os.str());
}

void Estimator::initFirstIMUPose(vector<pair<double, Eigen::Vector3d>> &accVector)
{
    printf("init first imu pose\n");
    initFirstPoseFlag = true;
    // return;
    Eigen::Vector3d averAcc(0, 0, 0);
    int n = (int)accVector.size();
    for (size_t i = 0; i < accVector.size(); i++)
    {
        averAcc = averAcc + accVector[i].second;
    }
    averAcc = averAcc / n;
    printf("averge acc %f %f %f\n", averAcc.x(), averAcc.y(), averAcc.z());
    Matrix3d R0 = Utility::g2R(averAcc);
    double yaw = Utility::R2ypr(R0).x();
    R0 = Utility::ypr2R(Eigen::Vector3d{-yaw, 0, 0}) * R0;
    Rs[0] = R0;
    cout << "init R0 " << endl
         << Rs[0] << endl;
    // Vs[0] = Vector3d(5, 0, 0);
}

void Estimator::initFirstPose(Eigen::Vector3d p, Eigen::Matrix3d r)
{
    Ps[0] = p;
    Rs[0] = r;
    initP = p;
    initR = r;
}

void Estimator::processIMU(double t, double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity)
{
    if (!first_imu)
    {
        first_imu = true;
        acc_0 = linear_acceleration;
        gyr_0 = angular_velocity;
    }

    if (!pre_integrations[frame_count])
    {
        pre_integrations[frame_count] = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};
    }
    if (frame_count != 0)
    {
        pre_integrations[frame_count]->push_back(dt, linear_acceleration, angular_velocity);
        // if(solver_flag != NON_LINEAR)
        tmp_pre_integration->push_back(dt, linear_acceleration, angular_velocity);

        dt_buf[frame_count].push_back(dt);
        linear_acceleration_buf[frame_count].push_back(linear_acceleration);
        angular_velocity_buf[frame_count].push_back(angular_velocity);

        int j = frame_count;
        Vector3d un_acc_0 = Rs[j] * (acc_0 - Bas[j]) - g;
        Vector3d un_gyr = 0.5 * (gyr_0 + angular_velocity) - Bgs[j];
        Rs[j] *= Utility::deltaQ(un_gyr * dt).toRotationMatrix();
        Vector3d un_acc_1 = Rs[j] * (linear_acceleration - Bas[j]) - g;
        Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        Ps[j] += dt * Vs[j] + 0.5 * dt * dt * un_acc;
        Vs[j] += dt * un_acc;
    }
    acc_0 = linear_acceleration;
    gyr_0 = angular_velocity;
}

void Estimator::processImage(const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &image, const double header)
{
    TicToc t_process_image;
    cout << std::fixed << header << endl;

    ROS_DEBUG("new image coming ------------------------------------------");
    ROS_DEBUG("Adding feature points %lu", image.size());
    if (f_manager.addFeatureCheckParallax(frame_count, image, td))
    {
        marginalization_flag = MARGIN_OLD;
        // printf("keyframe\n");
    }
    else
    {
        marginalization_flag = MARGIN_SECOND_NEW;
        // printf("non-keyframe\n");
    }

    ROS_DEBUG("%s", marginalization_flag ? "Non-keyframe" : "Keyframe");
    ROS_DEBUG("Solving %d", frame_count);
    ROS_DEBUG("number of feature: %d", f_manager.getFeatureCount());
    Headers[frame_count] = header;

    drift_log_image_obs(image, header, frame_count, marginalization_flag);
    drift_log_feature_manager(*this, "on_image_arrival");
    drift_log_preintegration("tmp_before_image_attach", tmp_pre_integration);

    ImageFrame imageframe(image, header);
    imageframe.pre_integration = tmp_pre_integration;
    all_image_frame.insert(make_pair(header, imageframe));
    tmp_pre_integration = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};

    if (ESTIMATE_EXTRINSIC == 2)
    {
        ROS_INFO("calibrating extrinsic param, rotation movement is needed");
        if (frame_count != 0)
        {
            vector<pair<Vector3d, Vector3d>> corres = f_manager.getCorresponding(frame_count - 1, frame_count);
            Matrix3d calib_ric;
            if (initial_ex_rotation.CalibrationExRotation(corres, pre_integrations[frame_count]->delta_q, calib_ric))
            {
                ROS_WARN("initial extrinsic rotation calib success");
                // ROS_WARN_STREAM("initial extrinsic rotation: " << endl << calib_ric);
                ric[0] = calib_ric;
                RIC[0] = calib_ric;
                ESTIMATE_EXTRINSIC = 1;
            }
        }
    }

    if (solver_flag == INITIAL)
    {
        // monocular + IMU initilization
        if (!STEREO && USE_IMU)
        {
            if (frame_count == WINDOW_SIZE)
            {
                bool result = false;
                if (ESTIMATE_EXTRINSIC != 2 && (header - initial_timestamp) > 0.1)
                {
                    result = initialStructure();
                    initial_timestamp = header;
                }
                if (result)
                {
                    optimization();
                    drift_log_sliding_window(*this, "after_mono_init_optimization");
                    drift_log_feature_manager(*this, "after_mono_init_optimization");
                    updateLatestStates();
                    solver_flag = NON_LINEAR;
                    slideWindow();
                    ROS_INFO("Initialization finish!");
                }
                else
                    slideWindow();
            }
        }

        // stereo + IMU initilization
        if (STEREO && USE_IMU)
        {
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
            f_manager.triangulate(frame_count, Ps, Rs, tic, ric);
            if (frame_count == WINDOW_SIZE)
            {
                map<double, ImageFrame>::iterator frame_it;
                int i = 0;
                for (frame_it = all_image_frame.begin(); frame_it != all_image_frame.end(); frame_it++)
                {
                    frame_it->second.R = Rs[i];
                    frame_it->second.T = Ps[i];
                    i++;
                }
                solveGyroscopeBias(all_image_frame, Bgs);
                for (int i = 0; i <= WINDOW_SIZE; i++)
                {
                    pre_integrations[i]->repropagate(Vector3d::Zero(), Bgs[i]);
                }
                optimization();
                drift_log_sliding_window(*this, "after_stereo_imu_init_optimization");
                drift_log_feature_manager(*this, "after_stereo_imu_init_optimization");
                updateLatestStates();
                solver_flag = NON_LINEAR;
                slideWindow();
                ROS_INFO("Initialization finish!");
            }
        }

        // stereo only initilization
        if (STEREO && !USE_IMU)
        {
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
            f_manager.triangulate(frame_count, Ps, Rs, tic, ric);
            optimization();

            if (frame_count == WINDOW_SIZE)
            {
                optimization();
                updateLatestStates();
                solver_flag = NON_LINEAR;
                slideWindow();
                ROS_INFO("Initialization finish!");
            }
        }

        if (frame_count < WINDOW_SIZE)
        {
            frame_count++;
            int prev_frame = frame_count - 1;
            Ps[frame_count] = Ps[prev_frame];
            Vs[frame_count] = Vs[prev_frame];
            Rs[frame_count] = Rs[prev_frame];
            Bas[frame_count] = Bas[prev_frame];
            Bgs[frame_count] = Bgs[prev_frame];
        }
        VINS_TIMING_MS("processImage init/warmup", t_process_image.toc());
    }
    else
    {
        if (!USE_IMU)
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
        TicToc t_tri;
        f_manager.triangulate(frame_count, Ps, Rs, tic, ric);
        VINS_TIMING_MS("triangulate", t_tri.toc());
        ROS_INFO("triangulate: %f [ms]", t_tri.toc());
        drift_log_feature_manager(*this, "after_triangulate_nonlinear");
        for (int j = 0; j <= WINDOW_SIZE; j++)
        {
            const std::string tag = "fc" + std::to_string(j) + "_after_tri";
            drift_log_preintegration(tag, pre_integrations[j]);
        }

        // optimization
        frame_idx++;
        TicToc t_solve;
        optimization();
        VINS_TIMING_MS("optimization (processImage)", t_solve.toc());
        ROS_INFO("solver costs: %f [ms]", t_solve.toc());
        drift_log_sliding_window(*this, "after_optimization_nonlinear");
        drift_log_feature_manager(*this, "after_optimization_nonlinear");

        set<int> removeIndex;
        outliersRejection(removeIndex);
        f_manager.removeOutlier(removeIndex);
        if (!MULTIPLE_THREAD)
        {
            featureTracker.removeOutliers(removeIndex);
            predictPtsInNextFrame();
        }

        if (failureDetection())
        {
            ROS_WARN("failure detection!");
            failure_occur = 1;
            clearState();
            setParameter();
            ROS_WARN("system reboot!");
            VINS_TIMING_MS("processImage (failure reboot)", t_process_image.toc());
            return;
        }

        slideWindow();
        f_manager.removeFailures();
        // prepare output of VINS
        key_poses.clear();
        for (int i = 0; i <= WINDOW_SIZE; i++)
            key_poses.push_back(Ps[i]);

        last_R = Rs[WINDOW_SIZE];
        last_P = Ps[WINDOW_SIZE];
        last_R0 = Rs[0];
        last_P0 = Ps[0];
        updateLatestStates();
        VINS_TIMING_MS("processImage nonlinear", t_process_image.toc());
    }
}

bool Estimator::initialStructure()
{
    TicToc t_sfm;
    // check imu observibility
    {
        map<double, ImageFrame>::iterator frame_it;
        Vector3d sum_g;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            double dt = frame_it->second.pre_integration->sum_dt;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            sum_g += tmp_g;
        }
        Vector3d aver_g;
        aver_g = sum_g * 1.0 / ((int)all_image_frame.size() - 1);
        double var = 0;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            double dt = frame_it->second.pre_integration->sum_dt;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            var += (tmp_g - aver_g).transpose() * (tmp_g - aver_g);
            // cout << "frame g " << tmp_g.transpose() << endl;
        }
        var = sqrt(var / ((int)all_image_frame.size() - 1));
        // ROS_WARN("IMU variation %f!", var);
        if (var < 0.25)
        {
            ROS_INFO("IMU excitation not enouth!");
            // return false;
        }
        {
            std::ostringstream os;
            os << std::fixed << std::setprecision(9);
            os << "INIT_IMU_G_STATS n_frames=" << all_image_frame.size() << " aver_g=" << drift_fmt3(aver_g) << " std_var_g=" << var
               << " (from delta_v/dt per interval)";
            drift_log_line(os.str());
        }
        for (const auto &fr : all_image_frame)
        {
            std::ostringstream os;
            os << std::fixed << std::setprecision(9);
            os << "INIT_FRAME_PREINT t=" << fr.first << " is_key=" << (fr.second.is_key_frame ? 1 : 0);
            if (fr.second.pre_integration)
            {
                IntegrationBase *p = fr.second.pre_integration;
                os << " sum_dt=" << p->sum_dt << " dp=" << drift_fmt3(p->delta_p) << " dv=" << drift_fmt3(p->delta_v) << " dq_wxyz=" << p->delta_q.w()
                   << ',' << p->delta_q.x() << ',' << p->delta_q.y() << ',' << p->delta_q.z() << " nbuf=" << p->dt_buf.size();
            }
            else
                os << " preint=null";
            drift_log_line(os.str());
        }
    }
    // global sfm
    Quaterniond Q[frame_count + 1];
    Vector3d T[frame_count + 1];
    map<int, Vector3d> sfm_tracked_points;
    vector<SFMFeature> sfm_f;
    for (auto &it_per_id : f_manager.feature)
    {
        int imu_j = it_per_id.start_frame - 1;
        SFMFeature tmp_feature;
        tmp_feature.state = false;
        tmp_feature.id = it_per_id.feature_id;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            Vector3d pts_j = it_per_frame.point;
            tmp_feature.observation.push_back(make_pair(imu_j, Eigen::Vector2d{pts_j.x(), pts_j.y()}));
        }
        sfm_f.push_back(tmp_feature);
    }
    Matrix3d relative_R;
    Vector3d relative_T;
    int l;
    if (!relativePose(relative_R, relative_T, l))
    {
        ROS_INFO("Not enough features or parallax; Move device around");
        drift_log_line("INIT relativePose FAILED (need motion / parallax)");
        VINS_TIMING_MS("initialStructure (fail relativePose)", t_sfm.toc());
        return false;
    }
    GlobalSFM sfm;
    if (!sfm.construct(frame_count + 1, Q, T, l,
                       relative_R, relative_T,
                       sfm_f, sfm_tracked_points))
    {
        ROS_DEBUG("global SFM failed!");
        drift_log_line("SFM construct FAILED");
        marginalization_flag = MARGIN_OLD;
        VINS_TIMING_MS("initialStructure (fail SFM)", t_sfm.toc());
        return false;
    }

    {
        Eigen::Vector3d rel_ypr = Utility::R2ypr(relative_R);
        std::ostringstream os;
        os << std::fixed << std::setprecision(9);
        os << "SFM_OK l=" << l << " n_feat=" << sfm_f.size() << " n_pts=" << sfm_tracked_points.size() << " relative_T=" << drift_fmt3(relative_T)
           << " relative_ypr_deg=" << drift_fmt3(rel_ypr);
        drift_log_line(os.str());
        int pn = 0;
        for (const auto &kv : sfm_tracked_points)
        {
            if (pn++ >= 400)
                break;
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(9);
            ps << "SFM_PT id=" << kv.first << " xyz=" << drift_fmt3(kv.second);
            drift_log_line(ps.str());
        }
        if (sfm_tracked_points.size() > 400)
            drift_log_line("SFM_PT ... truncated >400 points");
        for (int i = 0; i <= frame_count; i++)
        {
            std::ostringstream fs;
            fs << std::fixed << std::setprecision(9);
            fs << "SFM_POSE i=" << i << " T=" << drift_fmt3(T[i]) << " Q_wxyz=" << Q[i].w() << ',' << Q[i].x() << ',' << Q[i].y() << ',' << Q[i].z();
            drift_log_line(fs.str());
        }
    }

    // solve pnp for all frame
    map<double, ImageFrame>::iterator frame_it;
    map<int, Vector3d>::iterator it;
    frame_it = all_image_frame.begin();
    for (int i = 0; frame_it != all_image_frame.end(); frame_it++)
    {
        // provide initial guess
        cv::Mat r, rvec, t, D, tmp_r;
        if ((frame_it->first) == Headers[i])
        {
            frame_it->second.is_key_frame = true;
            frame_it->second.R = Q[i].toRotationMatrix() * RIC[0].transpose();
            frame_it->second.T = T[i];
            i++;
            continue;
        }
        if ((frame_it->first) > Headers[i])
        {
            i++;
        }
        Matrix3d R_inital = (Q[i].inverse()).toRotationMatrix();
        Vector3d P_inital = -R_inital * T[i];
        cv::eigen2cv(R_inital, tmp_r);
        cv::Rodrigues(tmp_r, rvec);
        cv::eigen2cv(P_inital, t);

        frame_it->second.is_key_frame = false;
        vector<cv::Point3f> pts_3_vector;
        vector<cv::Point2f> pts_2_vector;
        for (auto &id_pts : frame_it->second.points)
        {
            int feature_id = id_pts.first;
            for (auto &i_p : id_pts.second)
            {
                it = sfm_tracked_points.find(feature_id);
                if (it != sfm_tracked_points.end())
                {
                    Vector3d world_pts = it->second;
                    cv::Point3f pts_3(world_pts(0), world_pts(1), world_pts(2));
                    pts_3_vector.push_back(pts_3);
                    Vector2d img_pts = i_p.second.head<2>();
                    cv::Point2f pts_2(img_pts(0), img_pts(1));
                    pts_2_vector.push_back(pts_2);
                }
            }
        }
        cv::Mat K = (cv::Mat_<double>(3, 3) << 1, 0, 0, 0, 1, 0, 0, 0, 1);
        if (pts_3_vector.size() < 6)
        {
            cout << "pts_3_vector size " << pts_3_vector.size() << endl;
            ROS_DEBUG("Not enough points for solve pnp !");
            VINS_TIMING_MS("initialStructure (fail PnP pts)", t_sfm.toc());
            return false;
        }
        if (!cv::solvePnP(pts_3_vector, pts_2_vector, K, D, rvec, t, 1))
        {
            ROS_DEBUG("solve pnp fail!");
            VINS_TIMING_MS("initialStructure (fail PnP solve)", t_sfm.toc());
            return false;
        }
        cv::Rodrigues(rvec, r);
        MatrixXd R_pnp, tmp_R_pnp;
        cv::cv2eigen(r, tmp_R_pnp);
        R_pnp = tmp_R_pnp.transpose();
        MatrixXd T_pnp;
        cv::cv2eigen(t, T_pnp);
        T_pnp = R_pnp * (-T_pnp);
        frame_it->second.R = R_pnp * RIC[0].transpose();
        frame_it->second.T = T_pnp;
    }
    if (visualInitialAlign())
    {
        VINS_TIMING_MS("initialStructure total", t_sfm.toc());
        return true;
    }
    else
    {
        ROS_INFO("misalign visual structure with IMU");
        VINS_TIMING_MS("initialStructure (fail visual align)", t_sfm.toc());
        return false;
    }
}

bool Estimator::visualInitialAlign()
{
    TicToc t_g;
    VectorXd x;
    // solve scale
    bool result = VisualIMUAlignment(all_image_frame, Bgs, g, x);
    if (!result)
    {
        ROS_DEBUG("solve g failed!");
        drift_log_line("VISUAL_ALIGN VisualIMUAlignment FAILED");
        VINS_TIMING_MS("visualInitialAlign (fail)", t_g.toc());
        return false;
    }

    {
        std::ostringstream os;
        os << std::fixed << std::setprecision(9);
        os << "VISUAL_ALIGN ok dim_x=" << x.size() << " g=" << drift_fmt3(g) << " Bgs0=" << drift_fmt3(Bgs[0]);
        if (x.size() >= 1)
            os << " scale_s=" << x(x.size() - 1);
        os << " x_head";
        const int xn = static_cast<int>(x.size());
        const int maxn = std::min(xn, 36);
        for (int i = 0; i < maxn; i++)
            os << ' ' << x(i);
        if (xn > maxn)
            os << " ...";
        drift_log_line(os.str());
    }

    // change state
    for (int i = 0; i <= frame_count; i++)
    {
        Matrix3d Ri = all_image_frame[Headers[i]].R;
        Vector3d Pi = all_image_frame[Headers[i]].T;
        Ps[i] = Pi;
        Rs[i] = Ri;
        all_image_frame[Headers[i]].is_key_frame = true;
    }

    double s = (x.tail<1>())(0);
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        pre_integrations[i]->repropagate(Vector3d::Zero(), Bgs[i]);
    }
    for (int i = frame_count; i >= 0; i--)
        Ps[i] = s * Ps[i] - Rs[i] * TIC[0] - (s * Ps[0] - Rs[0] * TIC[0]);
    int kv = -1;
    map<double, ImageFrame>::iterator frame_i;
    for (frame_i = all_image_frame.begin(); frame_i != all_image_frame.end(); frame_i++)
    {
        if (frame_i->second.is_key_frame)
        {
            kv++;
            Vs[kv] = frame_i->second.R * x.segment<3>(kv * 3);
        }
    }

    Matrix3d R0 = Utility::g2R(g);
    double yaw = Utility::R2ypr(R0 * Rs[0]).x();
    R0 = Utility::ypr2R(Eigen::Vector3d{-yaw, 0, 0}) * R0;
    g = R0 * g;
    // Matrix3d rot_diff = R0 * Rs[0].transpose();
    Matrix3d rot_diff = R0;
    for (int i = 0; i <= frame_count; i++)
    {
        Ps[i] = rot_diff * Ps[i];
        Rs[i] = rot_diff * Rs[i];
        Vs[i] = rot_diff * Vs[i];
    }
    // ROS_DEBUG_STREAM("g0     " << g.transpose());
    // ROS_DEBUG_STREAM("my R0  " << Utility::R2ypr(Rs[0]).transpose());

    f_manager.clearDepth();
    f_manager.triangulate(frame_count, Ps, Rs, tic, ric);
    drift_log_feature_manager(*this, "after_visualInitialAlign_triangulate");
    drift_log_sliding_window(*this, "after_visualInitialAlign");

    VINS_TIMING_MS("visualInitialAlign", t_g.toc());
    return true;
}

bool Estimator::relativePose(Matrix3d &relative_R, Vector3d &relative_T, int &l)
{
    // find previous frame which contians enough correspondance and parallex with newest frame
    for (int i = 0; i < WINDOW_SIZE; i++)
    {
        vector<pair<Vector3d, Vector3d>> corres;
        corres = f_manager.getCorresponding(i, WINDOW_SIZE);
        if (corres.size() > 20)
        {
            double sum_parallax = 0;
            double average_parallax;
            for (int j = 0; j < int(corres.size()); j++)
            {
                Vector2d pts_0(corres[j].first(0), corres[j].first(1));
                Vector2d pts_1(corres[j].second(0), corres[j].second(1));
                double parallax = (pts_0 - pts_1).norm();
                sum_parallax = sum_parallax + parallax;
            }
            average_parallax = 1.0 * sum_parallax / int(corres.size());
            if (average_parallax * 460 > 30 && m_estimator.solveRelativeRT(corres, relative_R, relative_T))
            {
                l = i;
                ROS_DEBUG("average_parallax %f choose l %d and newest frame to triangulate the whole structure", average_parallax * 460, l);
                return true;
            }
        }
    }
    return false;
}

void Estimator::vector2double()
{
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        // cout << Ps[i].x() << " " << Ps[i].y() << " " << Ps[i].z() << endl;
        // cout << "--------" << endl;

        para_Pose[i][0] = Ps[i].x();
        para_Pose[i][1] = Ps[i].y();
        para_Pose[i][2] = Ps[i].z();
        Quaterniond q{Rs[i]};
        para_Pose[i][3] = q.x();
        para_Pose[i][4] = q.y();
        para_Pose[i][5] = q.z();
        para_Pose[i][6] = q.w();

        if (USE_IMU)
        {
            para_SpeedBias[i][0] = Vs[i].x();
            para_SpeedBias[i][1] = Vs[i].y();
            para_SpeedBias[i][2] = Vs[i].z();

            para_SpeedBias[i][3] = Bas[i].x();
            para_SpeedBias[i][4] = Bas[i].y();
            para_SpeedBias[i][5] = Bas[i].z();

            para_SpeedBias[i][6] = Bgs[i].x();
            para_SpeedBias[i][7] = Bgs[i].y();
            para_SpeedBias[i][8] = Bgs[i].z();
        }
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        para_Ex_Pose[i][0] = tic[i].x();
        para_Ex_Pose[i][1] = tic[i].y();
        para_Ex_Pose[i][2] = tic[i].z();
        Quaterniond q{ric[i]};
        para_Ex_Pose[i][3] = q.x();
        para_Ex_Pose[i][4] = q.y();
        para_Ex_Pose[i][5] = q.z();
        para_Ex_Pose[i][6] = q.w();
    }

    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < f_manager.getFeatureCount(); i++)
        para_Feature[i][0] = dep(i);

    para_Td[0][0] = td;
}

void Estimator::double2vector()
{
    Vector3d origin_R0 = Utility::R2ypr(Rs[0]);
    Vector3d origin_P0 = Ps[0];

    if (failure_occur)
    {
        origin_R0 = Utility::R2ypr(last_R0);
        origin_P0 = last_P0;
        failure_occur = 0;
    }

    if (USE_IMU)
    {
        Vector3d origin_R00 = Utility::R2ypr(Quaterniond(para_Pose[0][6],
                                                         para_Pose[0][3],
                                                         para_Pose[0][4],
                                                         para_Pose[0][5])
                                                 .toRotationMatrix());
        double y_diff = origin_R0.x() - origin_R00.x();
        // TODO
        Matrix3d rot_diff = Utility::ypr2R(Vector3d(y_diff, 0, 0));
        if (abs(abs(origin_R0.y()) - 90) < 1.0 || abs(abs(origin_R00.y()) - 90) < 1.0)
        {
            ROS_DEBUG("euler singular point!");
            rot_diff = Rs[0] * Quaterniond(para_Pose[0][6],
                                           para_Pose[0][3],
                                           para_Pose[0][4],
                                           para_Pose[0][5])
                                   .toRotationMatrix()
                                   .transpose();
        }

        for (int i = 0; i <= WINDOW_SIZE; i++)
        {

            Rs[i] = rot_diff * Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]).normalized().toRotationMatrix();

            Ps[i] = rot_diff * Vector3d(para_Pose[i][0] - para_Pose[0][0],
                                        para_Pose[i][1] - para_Pose[0][1],
                                        para_Pose[i][2] - para_Pose[0][2]) +
                    origin_P0;

            Vs[i] = rot_diff * Vector3d(para_SpeedBias[i][0],
                                        para_SpeedBias[i][1],
                                        para_SpeedBias[i][2]);

            Bas[i] = Vector3d(para_SpeedBias[i][3],
                              para_SpeedBias[i][4],
                              para_SpeedBias[i][5]);

            Bgs[i] = Vector3d(para_SpeedBias[i][6],
                              para_SpeedBias[i][7],
                              para_SpeedBias[i][8]);
        }
    }
    else
    {
        for (int i = 0; i <= WINDOW_SIZE; i++)
        {
            Rs[i] = Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]).normalized().toRotationMatrix();

            Ps[i] = Vector3d(para_Pose[i][0], para_Pose[i][1], para_Pose[i][2]);
        }
    }

    if (USE_IMU)
    {
        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            tic[i] = Vector3d(para_Ex_Pose[i][0],
                              para_Ex_Pose[i][1],
                              para_Ex_Pose[i][2]);
            ric[i] = Quaterniond(para_Ex_Pose[i][6],
                                 para_Ex_Pose[i][3],
                                 para_Ex_Pose[i][4],
                                 para_Ex_Pose[i][5])
                         .normalized()
                         .toRotationMatrix();
        }
    }

    VectorXd dep = f_manager.getDepthVector();
    for (int i = 0; i < f_manager.getFeatureCount(); i++)
        dep(i) = para_Feature[i][0];
    f_manager.setDepth(dep);

    if (USE_IMU)
        td = para_Td[0][0];
}

bool Estimator::failureDetection()
{
    return false;
    if (f_manager.last_track_num < 2)
    {
        ROS_INFO(" little feature %d", f_manager.last_track_num);
        // return true;
    }
    if (Bas[WINDOW_SIZE].norm() > 2.5)
    {
        ROS_INFO(" big IMU acc bias estimation %f", Bas[WINDOW_SIZE].norm());
        return true;
    }
    if (Bgs[WINDOW_SIZE].norm() > 1.0)
    {
        ROS_INFO(" big IMU gyr bias estimation %f", Bgs[WINDOW_SIZE].norm());
        return true;
    }
    /*
    if (tic(0) > 1)
    {
        ROS_INFO(" big extri param estimation %d", tic(0) > 1);
        return true;
    }
    */
    Vector3d tmp_P = Ps[WINDOW_SIZE];
    if ((tmp_P - last_P).norm() > 5)
    {
        // ROS_INFO(" big translation");
        // return true;
    }
    if (abs(tmp_P.z() - last_P.z()) > 1)
    {
        // ROS_INFO(" big z translation");
        // return true;
    }
    Matrix3d tmp_R = Rs[WINDOW_SIZE];
    Matrix3d delta_R = tmp_R.transpose() * last_R;
    Quaterniond delta_Q(delta_R);
    double delta_angle;
    delta_angle = acos(delta_Q.w()) * 2.0 / 3.14 * 180.0;
    if (delta_angle > 50)
    {
        ROS_INFO(" big delta_angle ");
        // return true;
    }
    return false;
}

void Estimator::optimization()
{
    TicToc t_whole, t_prepare;
    vector2double();

    // 复用 Ceres 上下文(含线程池): 默认每个 Problem 自带一个 Context, 每帧都会新建并销毁 num_threads-1 个工作线程
    if (ceres_context_ == nullptr)
        ceres_context_ = ceres::Context::Create();
    ceres::Problem::Options problem_options;
    problem_options.context = ceres_context_; // 不归 Problem 所有, Problem 析构不会销毁它
    ceres::Problem problem(problem_options);
    ceres::LossFunction *loss_function;
    // loss_function = NULL;
    loss_function = new ceres::HuberLoss(1.0);
    // loss_function = new ceres::CauchyLoss(1.0 / FOCAL_LENGTH);
    // ceres::LossFunction* loss_function = new ceres::HuberLoss(1.0);
    for (int i = 0; i < frame_count + 1; i++)
    {
        ceres::LocalParameterization *local_parameterization = new PoseLocalParameterization();
        problem.AddParameterBlock(para_Pose[i], SIZE_POSE, local_parameterization);
        if (USE_IMU)
            problem.AddParameterBlock(para_SpeedBias[i], SIZE_SPEEDBIAS);
    }
    if (!USE_IMU)
        problem.SetParameterBlockConstant(para_Pose[0]);

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        ceres::LocalParameterization *local_parameterization = new PoseLocalParameterization();
        problem.AddParameterBlock(para_Ex_Pose[i], SIZE_POSE, local_parameterization);
        if ((ESTIMATE_EXTRINSIC && frame_count == WINDOW_SIZE && Vs[0].norm() > 0.2) || openExEstimation)
        {
            // ROS_INFO("estimate extinsic param");
            openExEstimation = 1;
        }
        else
        {
            // ROS_INFO("fix extinsic param");
            problem.SetParameterBlockConstant(para_Ex_Pose[i]);
        }
    }
    problem.AddParameterBlock(para_Td[0], 1);

    if (!ESTIMATE_TD || Vs[0].norm() < 0.2)
        problem.SetParameterBlockConstant(para_Td[0]);

    if (MULTIPLE_THREAD)
    {
        while (1)
        {
            if (firstMargin)
            {
                break;
            }
            if (estimatorMargin->lastMarginHasDone.load() == true)
            {
                if (last_marginalization_info && last_marginalization_info->valid)
                {
                    estimatorMargin->mMarginalization.lock();
                    last_marginalization_info->setParameters(estimatorMargin->linearized_jacobians,
                                                             estimatorMargin->linearized_residuals);
                    estimatorMargin->mMarginalization.unlock();
                }
                break;
            }
        }

        if (last_marginalization_info && last_marginalization_info->valid)
        {
            // construct new marginlization_factor
            MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
            problem.AddResidualBlock(marginalization_factor, NULL,
                                     last_marginalization_parameter_blocks);
        }
    }
    else
    {
        if (last_marginalization_info && last_marginalization_info->valid)
        {
            // construct new marginlization_factor
            MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
            problem.AddResidualBlock(marginalization_factor, NULL,
                                     last_marginalization_parameter_blocks);
        }
    }

    if (USE_IMU)
    {
        for (int i = 0; i < frame_count; i++)
        {
            int j = i + 1;
            if (pre_integrations[j]->sum_dt > 10.0)
                continue;
            IMUFactor *imu_factor = new IMUFactor(pre_integrations[j]);
            problem.AddResidualBlock(imu_factor, NULL, para_Pose[i], para_SpeedBias[i], para_Pose[j], para_SpeedBias[j]);
        }
    }

    int f_m_cnt = 0;
    int feature_index = -1;
    for (auto &it_per_id : f_manager.feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (it_per_id.used_num < 4)
            continue;

        ++feature_index;

        int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;

        Vector3d pts_i = it_per_id.feature_per_frame[0].point;

        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            if (imu_i != imu_j)
            {
                Vector3d pts_j = it_per_frame.point;
                ProjectionTwoFrameOneCamFactor *f_td = new ProjectionTwoFrameOneCamFactor(pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                                                                          it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                problem.AddResidualBlock(f_td, loss_function, para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]);
            }
            if (STEREO && it_per_frame.is_stereo)
            {
                Vector3d pts_j_right = it_per_frame.pointRight;
                if (imu_i != imu_j)
                {
                    ProjectionTwoFrameTwoCamFactor *f = new ProjectionTwoFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                                           it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                    problem.AddResidualBlock(f, loss_function, para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]);
                }
                else
                {
                    ProjectionOneFrameTwoCamFactor *f = new ProjectionOneFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                                           it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                    problem.AddResidualBlock(f, loss_function, para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]);
                }
            }
            f_m_cnt++;
        }
    }

    ROS_DEBUG("visual measurement count: %d", f_m_cnt);
    // printf("prepare for ceres: %f \n", t_prepare.toc());

    ceres::Solver::Options options;

    //if (USE_GPU_CERES)
        // std::cout << "1" << endl;
        //options.dense_linear_algebra_library_type = ceres::CUDA;
    //else
        // std::cout << "2" << endl;
        options.linear_solver_type = ceres::DENSE_SCHUR;

    options.num_threads = 4;
    options.trust_region_strategy_type = ceres::DOGLEG;
    options.max_num_iterations = NUM_ITERATIONS;

#ifdef COUT_INTO_FILE
    options.minimizer_progress_to_stdout = true;
    // options.use_explicit_schur_complement = true;
    // options.use_nonmonotonic_steps = true;
#endif

    if (marginalization_flag == MARGIN_OLD)
        options.max_solver_time_in_seconds = SOLVER_TIME * 4.0 / 5.0;
    else
        options.max_solver_time_in_seconds = SOLVER_TIME;
    VINS_TIMING_MS("optimization ceres prepare", t_prepare.toc());
    TicToc t_solver;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

#ifdef COUT_INTO_FILE
    cout << summary.FullReport() << endl;
#endif
    ROS_DEBUG("Iterations : %d", static_cast<int>(summary.iterations.size()));
    VINS_TIMING_MS("optimization ceres solve", t_solver.toc());
    double2vector();
    // printf("frame_count: %d \n", frame_count);

    if (frame_count < WINDOW_SIZE)
    {
        VINS_TIMING_MS("optimization (window not full)", t_whole.toc());
        return;
    }

    TicToc t_whole_marginalization;

    if (MULTIPLE_THREAD)
    {
        if (marginalization_flag == MARGIN_OLD)
        {
            MarginalizationInfo *marginalization_info = new MarginalizationInfo();
            vector2double();

            if (last_marginalization_info && last_marginalization_info->valid)
            {
                vector<int> drop_set;
                for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                {
                    if (last_marginalization_parameter_blocks[i] == para_Pose[0] ||
                        last_marginalization_parameter_blocks[i] == para_SpeedBias[0])
                        drop_set.push_back(i);
                }
                // construct new marginlization_factor
                MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                               last_marginalization_parameter_blocks,
                                                                               drop_set);
                marginalization_info->addResidualBlockInfo(residual_block_info);
            }

            if (USE_IMU)
            {
                if (pre_integrations[1]->sum_dt < 10.0)
                {
                    IMUFactor *imu_factor = new IMUFactor(pre_integrations[1]);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(imu_factor, NULL,
                                                                                   vector<double *>{para_Pose[0], para_SpeedBias[0], para_Pose[1], para_SpeedBias[1]},
                                                                                   vector<int>{0, 1});
                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }
            }

            {
                int feature_index = -1;
                for (auto &it_per_id : f_manager.feature)
                {
                    it_per_id.used_num = it_per_id.feature_per_frame.size();
                    if (it_per_id.used_num < 4)
                        continue;

                    ++feature_index;

                    int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
                    if (imu_i != 0)
                        continue;

                    Vector3d pts_i = it_per_id.feature_per_frame[0].point;

                    for (auto &it_per_frame : it_per_id.feature_per_frame)
                    {
                        imu_j++;
                        if (imu_i != imu_j)
                        {
                            Vector3d pts_j = it_per_frame.point;
                            ProjectionTwoFrameOneCamFactor *f_td = new ProjectionTwoFrameOneCamFactor(pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                                                                                      it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f_td, loss_function,
                                                                                           vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]},
                                                                                           vector<int>{0, 3});
                            marginalization_info->addResidualBlockInfo(residual_block_info);
                        }
                        if (STEREO && it_per_frame.is_stereo)
                        {
                            Vector3d pts_j_right = it_per_frame.pointRight;
                            if (imu_i != imu_j)
                            {
                                ProjectionTwoFrameTwoCamFactor *f = new ProjectionTwoFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                                                       it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, loss_function,
                                                                                               vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                               vector<int>{0, 4});
                                marginalization_info->addResidualBlockInfo(residual_block_info);
                            }
                            else
                            {
                                ProjectionOneFrameTwoCamFactor *f = new ProjectionOneFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                                                       it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, loss_function,
                                                                                               vector<double *>{para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                               vector<int>{2});
                                marginalization_info->addResidualBlockInfo(residual_block_info);
                            }
                        }
                    }
                }
            }

            marginalization_info->preMarginalize();

            std::unordered_map<long, double *> addr_shift;
            for (int i = 1; i <= WINDOW_SIZE; i++)
            {
                addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                if (USE_IMU)
                    addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
            }
            for (int i = 0; i < NUM_OF_CAM; i++)
                addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

            addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];

            marginalization_info->calMN();

            estimatorMargin->mMarginalization.lock();
            estimatorMargin->setParameters(marginalization_info->factors, marginalization_info->m, marginalization_info->n,
                                           marginalization_info->parameter_block_size, marginalization_info->parameter_block_idx);
            estimatorMargin->marginStart = true;
            estimatorMargin->mMarginalization.unlock();
            firstMargin = false;

            vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);

            if (last_marginalization_info)
            {
                delete last_marginalization_info;
                last_marginalization_info = nullptr;
            }
            last_marginalization_info = marginalization_info;
            last_marginalization_parameter_blocks = parameter_blocks;
        }
        else
        {
            if (last_marginalization_info &&
                std::count(std::begin(last_marginalization_parameter_blocks), std::end(last_marginalization_parameter_blocks), para_Pose[WINDOW_SIZE - 1]))
            {

                MarginalizationInfo *marginalization_info = new MarginalizationInfo();
                vector2double();
                if (last_marginalization_info && last_marginalization_info->valid)
                {
                    vector<int> drop_set;
                    for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                    {
                        assert(last_marginalization_parameter_blocks[i] != para_SpeedBias[WINDOW_SIZE - 1]);
                        if (last_marginalization_parameter_blocks[i] == para_Pose[WINDOW_SIZE - 1])
                            drop_set.push_back(i);
                    }
                    // construct new marginlization_factor
                    MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                                   last_marginalization_parameter_blocks,
                                                                                   drop_set);

                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }
                marginalization_info->preMarginalize();

                std::unordered_map<long, double *> addr_shift;
                for (int i = 0; i <= WINDOW_SIZE; i++)
                {
                    if (i == WINDOW_SIZE - 1)
                        continue;
                    else if (i == WINDOW_SIZE)
                    {
                        addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                        if (USE_IMU)
                            addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
                    }
                    else
                    {
                        addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i];
                        if (USE_IMU)
                            addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i];
                    }
                }
                for (int i = 0; i < NUM_OF_CAM; i++)
                    addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

                addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];

                marginalization_info->calMN();

                estimatorMargin->mMarginalization.lock();
                estimatorMargin->setParameters(marginalization_info->factors, marginalization_info->m, marginalization_info->n,
                                               marginalization_info->parameter_block_size, marginalization_info->parameter_block_idx);
                estimatorMargin->marginStart = true;
                estimatorMargin->mMarginalization.unlock();
                firstMargin = false;

                vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);

                if (last_marginalization_info)
                {
                    delete last_marginalization_info;
                    last_marginalization_info = nullptr;
                }
                last_marginalization_info = marginalization_info;
                last_marginalization_parameter_blocks = parameter_blocks;
            }
        }
    }
    else
    {
        if (marginalization_flag == MARGIN_OLD)
        {
            MarginalizationInfo *marginalization_info = new MarginalizationInfo();
            vector2double();

            if (last_marginalization_info && last_marginalization_info->valid)
            {
                vector<int> drop_set;
                for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                {
                    if (last_marginalization_parameter_blocks[i] == para_Pose[0] ||
                        last_marginalization_parameter_blocks[i] == para_SpeedBias[0])
                        drop_set.push_back(i);
                }
                // construct new marginlization_factor
                MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                               last_marginalization_parameter_blocks,
                                                                               drop_set);
                marginalization_info->addResidualBlockInfo(residual_block_info);
            }

            if (USE_IMU)
            {
                if (pre_integrations[1]->sum_dt < 10.0)
                {
                    IMUFactor *imu_factor = new IMUFactor(pre_integrations[1]);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(imu_factor, NULL,
                                                                                   vector<double *>{para_Pose[0], para_SpeedBias[0], para_Pose[1], para_SpeedBias[1]},
                                                                                   vector<int>{0, 1});
                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }
            }

            {
                int feature_index = -1;
                for (auto &it_per_id : f_manager.feature)
                {
                    it_per_id.used_num = it_per_id.feature_per_frame.size();
                    if (it_per_id.used_num < 4)
                        continue;

                    ++feature_index;

                    int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
                    if (imu_i != 0)
                        continue;

                    Vector3d pts_i = it_per_id.feature_per_frame[0].point;

                    for (auto &it_per_frame : it_per_id.feature_per_frame)
                    {
                        imu_j++;
                        if (imu_i != imu_j)
                        {
                            Vector3d pts_j = it_per_frame.point;
                            ProjectionTwoFrameOneCamFactor *f_td = new ProjectionTwoFrameOneCamFactor(pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                                                                                      it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f_td, loss_function,
                                                                                           vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]},
                                                                                           vector<int>{0, 3});
                            marginalization_info->addResidualBlockInfo(residual_block_info);
                        }
                        if (STEREO && it_per_frame.is_stereo)
                        {
                            Vector3d pts_j_right = it_per_frame.pointRight;
                            if (imu_i != imu_j)
                            {
                                ProjectionTwoFrameTwoCamFactor *f = new ProjectionTwoFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                                                       it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, loss_function,
                                                                                               vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                               vector<int>{0, 4});
                                marginalization_info->addResidualBlockInfo(residual_block_info);
                            }
                            else
                            {
                                ProjectionOneFrameTwoCamFactor *f = new ProjectionOneFrameTwoCamFactor(pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                                                                                       it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td);
                                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, loss_function,
                                                                                               vector<double *>{para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                               vector<int>{2});
                                marginalization_info->addResidualBlockInfo(residual_block_info);
                            }
                        }
                    }
                }
            }

            TicToc t_pre_margin;
            marginalization_info->preMarginalize();
            ROS_DEBUG("pre marginalization %f ms", t_pre_margin.toc());
            VINS_TIMING_MS("marg preMarginalize", t_pre_margin.toc());

            TicToc t_margin;
            marginalization_info->marginalize();
            ROS_DEBUG("marginalization %f ms", t_margin.toc());
            VINS_TIMING_MS("marg marginalize", t_margin.toc());

            std::unordered_map<long, double *> addr_shift;
            for (int i = 1; i <= WINDOW_SIZE; i++)
            {
                addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                if (USE_IMU)
                    addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
            }
            for (int i = 0; i < NUM_OF_CAM; i++)
                addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

            addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];

            vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);

            if (last_marginalization_info)
            {
                delete last_marginalization_info;
                last_marginalization_info = nullptr;
            }
            last_marginalization_info = marginalization_info;
            last_marginalization_parameter_blocks = parameter_blocks;
        }
        else
        {
            if (last_marginalization_info &&
                std::count(std::begin(last_marginalization_parameter_blocks), std::end(last_marginalization_parameter_blocks), para_Pose[WINDOW_SIZE - 1]))
            {

                MarginalizationInfo *marginalization_info = new MarginalizationInfo();
                vector2double();
                if (last_marginalization_info && last_marginalization_info->valid)
                {
                    vector<int> drop_set;
                    for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                    {
                        assert(last_marginalization_parameter_blocks[i] != para_SpeedBias[WINDOW_SIZE - 1]);
                        if (last_marginalization_parameter_blocks[i] == para_Pose[WINDOW_SIZE - 1])
                            drop_set.push_back(i);
                    }
                    // construct new marginlization_factor
                    MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                                   last_marginalization_parameter_blocks,
                                                                                   drop_set);

                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }

                TicToc t_pre_margin;
                ROS_DEBUG("begin pre marginalization");
                marginalization_info->preMarginalize();
                ROS_DEBUG("end pre marginalization, %f ms", t_pre_margin.toc());
                VINS_TIMING_MS("marg preMarginalize (2nd)", t_pre_margin.toc());

                TicToc t_margin;
                ROS_DEBUG("begin marginalization");
                marginalization_info->marginalize();
                ROS_DEBUG("end marginalization, %f ms", t_margin.toc());
                VINS_TIMING_MS("marg marginalize (2nd)", t_margin.toc());

                std::unordered_map<long, double *> addr_shift;
                for (int i = 0; i <= WINDOW_SIZE; i++)
                {
                    if (i == WINDOW_SIZE - 1)
                        continue;
                    else if (i == WINDOW_SIZE)
                    {
                        addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                        if (USE_IMU)
                            addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
                    }
                    else
                    {
                        addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i];
                        if (USE_IMU)
                            addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i];
                    }
                }
                for (int i = 0; i < NUM_OF_CAM; i++)
                    addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

                addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];

                vector<double *> parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);
                if (last_marginalization_info)
                {
                    delete last_marginalization_info;
                    last_marginalization_info = nullptr;
                }
                last_marginalization_info = marginalization_info;
                last_marginalization_parameter_blocks = parameter_blocks;
            }
        }
    }
    // printf("whole marginalization costs: %f \n", t_whole_marginalization.toc());
    VINS_TIMING_MS("optimization marginalization", t_whole_marginalization.toc());
    VINS_TIMING_MS("optimization total", t_whole.toc());
}

void Estimator::slideWindow()
{
    TicToc t_margin;
    if (marginalization_flag == MARGIN_OLD)
    {
        double t_0 = Headers[0];
        back_R0 = Rs[0];
        back_P0 = Ps[0];
        if (frame_count == WINDOW_SIZE)
        {
            for (int i = 0; i < WINDOW_SIZE; i++)
            {
                Headers[i] = Headers[i + 1];
                Rs[i].swap(Rs[i + 1]);
                Ps[i].swap(Ps[i + 1]);
                if (USE_IMU)
                {
                    std::swap(pre_integrations[i], pre_integrations[i + 1]);

                    dt_buf[i].swap(dt_buf[i + 1]);
                    linear_acceleration_buf[i].swap(linear_acceleration_buf[i + 1]);
                    angular_velocity_buf[i].swap(angular_velocity_buf[i + 1]);

                    Vs[i].swap(Vs[i + 1]);
                    Bas[i].swap(Bas[i + 1]);
                    Bgs[i].swap(Bgs[i + 1]);
                }
            }
            Headers[WINDOW_SIZE] = Headers[WINDOW_SIZE - 1];
            Ps[WINDOW_SIZE] = Ps[WINDOW_SIZE - 1];
            Rs[WINDOW_SIZE] = Rs[WINDOW_SIZE - 1];

            if (USE_IMU)
            {
                Vs[WINDOW_SIZE] = Vs[WINDOW_SIZE - 1];
                Bas[WINDOW_SIZE] = Bas[WINDOW_SIZE - 1];
                Bgs[WINDOW_SIZE] = Bgs[WINDOW_SIZE - 1];

                delete pre_integrations[WINDOW_SIZE];
                pre_integrations[WINDOW_SIZE] = nullptr;
                pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

                dt_buf[WINDOW_SIZE].clear();
                linear_acceleration_buf[WINDOW_SIZE].clear();
                angular_velocity_buf[WINDOW_SIZE].clear();
            }

            if (true || solver_flag == INITIAL)
            {
                map<double, ImageFrame>::iterator it_0;
                it_0 = all_image_frame.find(t_0);
                delete it_0->second.pre_integration;
                it_0->second.pre_integration = nullptr;
                all_image_frame.erase(all_image_frame.begin(), it_0);
            }
            slideWindowOld();
        }
    }
    else
    {
        if (frame_count == WINDOW_SIZE)
        {
            Headers[frame_count - 1] = Headers[frame_count];
            Ps[frame_count - 1] = Ps[frame_count];
            Rs[frame_count - 1] = Rs[frame_count];

            if (USE_IMU)
            {
                for (unsigned int i = 0; i < dt_buf[frame_count].size(); i++)
                {
                    double tmp_dt = dt_buf[frame_count][i];
                    Vector3d tmp_linear_acceleration = linear_acceleration_buf[frame_count][i];
                    Vector3d tmp_angular_velocity = angular_velocity_buf[frame_count][i];

                    pre_integrations[frame_count - 1]->push_back(tmp_dt, tmp_linear_acceleration, tmp_angular_velocity);

                    dt_buf[frame_count - 1].push_back(tmp_dt);
                    linear_acceleration_buf[frame_count - 1].push_back(tmp_linear_acceleration);
                    angular_velocity_buf[frame_count - 1].push_back(tmp_angular_velocity);
                }

                Vs[frame_count - 1] = Vs[frame_count];
                Bas[frame_count - 1] = Bas[frame_count];
                Bgs[frame_count - 1] = Bgs[frame_count];

                delete pre_integrations[WINDOW_SIZE];
                pre_integrations[WINDOW_SIZE] = nullptr;
                pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

                dt_buf[WINDOW_SIZE].clear();
                linear_acceleration_buf[WINDOW_SIZE].clear();
                angular_velocity_buf[WINDOW_SIZE].clear();
            }
            slideWindowNew();
        }
    }
    VINS_TIMING_MS("slideWindow", t_margin.toc());
}

void Estimator::slideWindowNew()
{
    sum_of_front++;
    f_manager.removeFront(frame_count);
}

void Estimator::slideWindowOld()
{
    sum_of_back++;

    bool shift_depth = solver_flag == NON_LINEAR ? true : false;
    if (shift_depth)
    {
        Matrix3d R0, R1;
        Vector3d P0, P1;
        R0 = back_R0 * ric[0];
        R1 = Rs[0] * ric[0];
        P0 = back_P0 + back_R0 * tic[0];
        P1 = Ps[0] + Rs[0] * tic[0];
        f_manager.removeBackShiftDepth(R0, P0, R1, P1);
    }
    else
        f_manager.removeBack();
}

void Estimator::getPoseInWorldFrame(Eigen::Matrix4d &T)
{
    T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = Rs[frame_count];
    T.block<3, 1>(0, 3) = Ps[frame_count];
}

void Estimator::getPoseInWorldFrame(int index, Eigen::Matrix4d &T)
{
    T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = Rs[index];
    T.block<3, 1>(0, 3) = Ps[index];
}

void Estimator::predictPtsInNextFrame()
{
    // printf("predict pts in next frame\n");
    if (frame_count < 2)
        return;
    // predict next pose. Assume constant velocity motion
    Eigen::Matrix4d curT, prevT, nextT;
    getPoseInWorldFrame(curT);
    getPoseInWorldFrame(frame_count - 1, prevT);
    nextT = curT * (prevT.inverse() * curT);
    map<int, Eigen::Vector3d> predictPts;

    for (auto &it_per_id : f_manager.feature)
    {
        if (it_per_id.estimated_depth > 0)
        {
            int firstIndex = it_per_id.start_frame;
            int lastIndex = it_per_id.start_frame + it_per_id.feature_per_frame.size() - 1;
            // printf("cur frame index  %d last frame index %d\n", frame_count, lastIndex);
            if ((int)it_per_id.feature_per_frame.size() >= 2 && lastIndex == frame_count)
            {
                double depth = it_per_id.estimated_depth;
                Vector3d pts_j = ric[0] * (depth * it_per_id.feature_per_frame[0].point) + tic[0];
                Vector3d pts_w = Rs[firstIndex] * pts_j + Ps[firstIndex];
                Vector3d pts_local = nextT.block<3, 3>(0, 0).transpose() * (pts_w - nextT.block<3, 1>(0, 3));
                Vector3d pts_cam = ric[0].transpose() * (pts_local - tic[0]);
                int ptsIndex = it_per_id.feature_id;
                predictPts[ptsIndex] = pts_cam;
            }
        }
    }
    featureTracker.setPrediction(predictPts);
    // printf("estimator output %d predict pts\n",(int)predictPts.size());
}

double Estimator::reprojectionError(Matrix3d &Ri, Vector3d &Pi, Matrix3d &rici, Vector3d &tici,
                                    Matrix3d &Rj, Vector3d &Pj, Matrix3d &ricj, Vector3d &ticj,
                                    double depth, Vector3d &uvi, Vector3d &uvj)
{
    Vector3d pts_w = Ri * (rici * (depth * uvi) + tici) + Pi;
    Vector3d pts_cj = ricj.transpose() * (Rj.transpose() * (pts_w - Pj) - ticj);
    Vector2d residual = (pts_cj / pts_cj.z()).head<2>() - uvj.head<2>();
    double rx = residual.x();
    double ry = residual.y();
    return sqrt(rx * rx + ry * ry);
}

void Estimator::outliersRejection(set<int> &removeIndex)
{
    // return;
    int feature_index = -1;
    for (auto &it_per_id : f_manager.feature)
    {
        double err = 0;
        int errCnt = 0;
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (it_per_id.used_num < 4)
            continue;
        feature_index++;
        int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
        Vector3d pts_i = it_per_id.feature_per_frame[0].point;
        double depth = it_per_id.estimated_depth;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            if (imu_i != imu_j)
            {
                Vector3d pts_j = it_per_frame.point;
                double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0],
                                                     Rs[imu_j], Ps[imu_j], ric[0], tic[0],
                                                     depth, pts_i, pts_j);
                err += tmp_error;
                errCnt++;
                // printf("tmp_error %f\n", FOCAL_LENGTH / 1.5 * tmp_error);
            }
            // need to rewrite projecton factor.........
            if (STEREO && it_per_frame.is_stereo)
            {

                Vector3d pts_j_right = it_per_frame.pointRight;
                if (imu_i != imu_j)
                {
                    double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0],
                                                         Rs[imu_j], Ps[imu_j], ric[1], tic[1],
                                                         depth, pts_i, pts_j_right);
                    err += tmp_error;
                    errCnt++;
                    // printf("tmp_error %f\n", FOCAL_LENGTH / 1.5 * tmp_error);
                }
                else
                {
                    double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0],
                                                         Rs[imu_j], Ps[imu_j], ric[1], tic[1],
                                                         depth, pts_i, pts_j_right);
                    err += tmp_error;
                    errCnt++;
                    // printf("tmp_error %f\n", FOCAL_LENGTH / 1.5 * tmp_error);
                }
            }
        }
        double ave_err = err / errCnt;
        if (ave_err * FOCAL_LENGTH > 3)
            removeIndex.insert(it_per_id.feature_id);
    }
}

void Estimator::fastPredictIMU(double t, Eigen::Vector3d linear_acceleration, Eigen::Vector3d angular_velocity)
{
    double dt = t - latest_time;
    latest_time = t;
    Eigen::Vector3d un_acc_0 = latest_Q * (latest_acc_0 - latest_Ba) - g;
    Eigen::Vector3d un_gyr = 0.5 * (latest_gyr_0 + angular_velocity) - latest_Bg;
    latest_Q = latest_Q * Utility::deltaQ(un_gyr * dt);
    Eigen::Vector3d un_acc_1 = latest_Q * (linear_acceleration - latest_Ba) - g;
    Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
    latest_P = latest_P + dt * latest_V + 0.5 * dt * dt * un_acc;
    latest_V = latest_V + dt * un_acc;
    latest_acc_0 = linear_acceleration;
    latest_gyr_0 = angular_velocity;
}

void Estimator::updateLatestStates()
{
    mPropagate.lock();
    latest_time = Headers[frame_count] + td;
    latest_P = Ps[frame_count];
    latest_Q = Rs[frame_count];
    latest_V = Vs[frame_count];
    latest_Ba = Bas[frame_count];
    latest_Bg = Bgs[frame_count];
    latest_acc_0 = acc_0;
    latest_gyr_0 = gyr_0;
    mBuf.lock();
    queue<pair<double, Eigen::Vector3d>> tmp_accBuf = accBuf;
    queue<pair<double, Eigen::Vector3d>> tmp_gyrBuf = gyrBuf;
    mBuf.unlock();
    while (!tmp_accBuf.empty())
    {
        double t = tmp_accBuf.front().first;
        Eigen::Vector3d acc = tmp_accBuf.front().second;
        Eigen::Vector3d gyr = tmp_gyrBuf.front().second;
        fastPredictIMU(t, acc, gyr);
        tmp_accBuf.pop();
        tmp_gyrBuf.pop();
    }
    mPropagate.unlock();
}
