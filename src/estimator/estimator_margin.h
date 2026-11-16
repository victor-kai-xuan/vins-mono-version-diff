#pragma once

#include <thread>
#include <mutex>
#include <unordered_map>
#include <queue>
#include <atomic>

#include "../factor/marginalization_factor.h"
#include "../factor/integration_base.h"
#include "../factor/imu_factor.h"
#include "../factor/projectionTwoFrameOneCamFactor.h"
#include "../factor/projectionTwoFrameTwoCamFactor.h"
#include "../factor/projectionOneFrameTwoCamFactor.h"
#include "assert.h"
#include "feature_manager.h"
#include "parameters.h"

using namespace std;

class EstimatorMargin
{
public:
    EstimatorMargin();
    ~EstimatorMargin();

    void setParameters(std::vector<ResidualBlockInfo *> _factors,
                       int _m, int _n,
                       std::unordered_map<long, int> _parameter_block_size,
                       std::unordered_map<long, int> _parameter_block_idx);

    void processMarginalization();
    void clearState();

    std::mutex mMarginalization;
    std::thread marginalThread;

    MarginalizationInfo4Mul *marginalizationInfo4Mul;

    Eigen::MatrixXd linearized_jacobians;
    Eigen::VectorXd linearized_residuals;
    bool marginStart;
    std::atomic<bool> lastMarginHasDone{false};
};