#include "estimator_margin.h"

EstimatorMargin::EstimatorMargin()
{
    mMarginalization.lock();
    lastMarginHasDone.store(false);
    marginStart = false;
    marginalizationInfo4Mul = nullptr;
    mMarginalization.unlock();
    marginalThread = std::thread(&EstimatorMargin::processMarginalization, this);
    Utility::set_thread_affinity(marginalThread.native_handle(), {4, 5, 6, 7});
    pthread_setname_np(marginalThread.native_handle(), "vins_margin");
}

EstimatorMargin::~EstimatorMargin()
{
    marginalThread.join();
    if (nullptr != marginalizationInfo4Mul)
    {
        delete marginalizationInfo4Mul;
        marginalizationInfo4Mul = nullptr;
    }
}

void EstimatorMargin::setParameters(std::vector<ResidualBlockInfo *> _factors,
                                    int _m, int _n,
                                    std::unordered_map<long, int> _parameter_block_size,
                                    std::unordered_map<long, int> _parameter_block_idx)
{
    marginalizationInfo4Mul = new MarginalizationInfo4Mul(_factors, _m, _n, _parameter_block_size, _parameter_block_idx);
}

void EstimatorMargin::clearState()
{
    mMarginalization.lock();
    lastMarginHasDone.store(false);
    mMarginalization.unlock();

    marginStart = false;
    if (nullptr != marginalizationInfo4Mul)
    {
        delete marginalizationInfo4Mul;
        marginalizationInfo4Mul = nullptr;
    }
}

void EstimatorMargin::processMarginalization()
{
    while (1)
    {
        if (marginStart)
        {
            mMarginalization.lock();
            lastMarginHasDone.store(false);
            mMarginalization.unlock();

            marginalizationInfo4Mul->marginalize();

            mMarginalization.lock();
            lastMarginHasDone.store(true);
            linearized_jacobians = marginalizationInfo4Mul->linearized_jacobians;
            linearized_residuals = marginalizationInfo4Mul->linearized_residuals;
            marginStart = false;
            if (nullptr != marginalizationInfo4Mul)
            {
                delete marginalizationInfo4Mul;
                marginalizationInfo4Mul = nullptr;
            }
            mMarginalization.unlock();
        }

        std::chrono::milliseconds dura(2);
        std::this_thread::sleep_for(dura);
    }
}