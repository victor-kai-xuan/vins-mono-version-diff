#pragma once

#include <thread>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <unordered_map>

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

    void setParameters(const std::vector<ResidualBlockInfo *> &_factors,
                       int _m, int _n,
                       const std::unordered_map<long, int> &_parameter_block_size,
                       const std::unordered_map<long, int> &_parameter_block_idx);

    void waitForResult(MarginalizationInfo *target);
    void clearState();

private:
    void processMarginalization();
    std::mutex mMarginalization;
    std::condition_variable state_changed;
    std::thread marginalThread;

    std::unique_ptr<MarginalizationInfo4Mul> marginalizationInfo4Mul;

    Eigen::MatrixXd linearized_jacobians;
    Eigen::VectorXd linearized_residuals;
    bool result_available = false;
    bool stopping = false;
};
