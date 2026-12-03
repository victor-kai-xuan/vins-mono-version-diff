#include "estimator_margin.h"

EstimatorMargin::EstimatorMargin()
{
    marginalThread = std::thread(&EstimatorMargin::processMarginalization, this);
    Utility::set_thread_affinity(marginalThread.native_handle(), {4, 5, 6, 7});
    pthread_setname_np(marginalThread.native_handle(), "vins_margin");
}

EstimatorMargin::~EstimatorMargin()
{
    {
        std::lock_guard<std::mutex> lock(mMarginalization);
        stopping = true;
    }
    state_changed.notify_all();
    marginalThread.join();
}

void EstimatorMargin::setParameters(const std::vector<ResidualBlockInfo *> &_factors,
                                    int _m, int _n,
                                    const std::unordered_map<long, int> &_parameter_block_size,
                                    const std::unordered_map<long, int> &_parameter_block_idx)
{
    auto job = std::make_unique<MarginalizationInfo4Mul>(_factors, _m, _n, _parameter_block_size, _parameter_block_idx);
    {
        std::lock_guard<std::mutex> lock(mMarginalization);
        marginalizationInfo4Mul = std::move(job);
        result_available = false;
    }
    state_changed.notify_all();
}

void EstimatorMargin::waitForResult(MarginalizationInfo *target)
{
    std::unique_lock<std::mutex> lock(mMarginalization);
    state_changed.wait(lock, [this] { return !marginalizationInfo4Mul; });
    if (result_available && target && target->valid)
        target->setParameters(std::move(linearized_jacobians), std::move(linearized_residuals));
    result_available = false;
}

void EstimatorMargin::clearState()
{
    {
        std::lock_guard<std::mutex> lock(mMarginalization);
        marginalizationInfo4Mul.reset();
        result_available = false;
    }
    state_changed.notify_all();
}

void EstimatorMargin::processMarginalization()
{
    std::unique_lock<std::mutex> lock(mMarginalization);
    while (true)
    {
        state_changed.wait(lock, [this] { return stopping || marginalizationInfo4Mul; });
        if (stopping)
            return;

        marginalizationInfo4Mul->marginalize();
        linearized_jacobians = std::move(marginalizationInfo4Mul->linearized_jacobians);
        linearized_residuals = std::move(marginalizationInfo4Mul->linearized_residuals);
        marginalizationInfo4Mul.reset();
        result_available = true;
        state_changed.notify_all();
    }
}
