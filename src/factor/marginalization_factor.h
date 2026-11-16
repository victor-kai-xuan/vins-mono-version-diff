/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 *
 * This file is part of VINS.
 *
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#pragma once

#include <rclcpp/rclcpp.hpp>
// #include <ros/console.h>
#include <cstdlib>
#include <pthread.h>
#include <ceres/ceres.h>
#include <unordered_map>

#include "../utility/utility.h"
#include "../utility/tic_toc.h"
#include "../utility/vins_timing.h"

const int NUM_THREADS = 4;

#define ROS_INFO RCUTILS_LOG_INFO
#define ROS_WARN RCUTILS_LOG_WARN
#define ROS_DEBUG RCUTILS_LOG_DEBUG
#define ROS_ERROR RCUTILS_LOG_ERROR

struct ResidualBlockInfo
{
    ResidualBlockInfo(ceres::CostFunction *_cost_function, ceres::LossFunction *_loss_function, std::vector<double *> _parameter_blocks, std::vector<int> _drop_set)
        : cost_function(_cost_function), loss_function(_loss_function), parameter_blocks(_parameter_blocks), drop_set(_drop_set) {}

    void Evaluate();

    ceres::CostFunction *cost_function;
    ceres::LossFunction *loss_function;
    std::vector<double *> parameter_blocks;
    std::vector<int> drop_set;

    double **raw_jacobians;
    std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobians;
    Eigen::VectorXd residuals;

    int localSize(int size)
    {
        return size == 7 ? 6 : size;
    }
};

struct ResidualBlockInfo4Mul
{
    ResidualBlockInfo4Mul(std::vector<double *> _parameter_blocks,
                          std::vector<int> _drop_set,
                          std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> _jacobians,
                          Eigen::VectorXd _residuals)
    {
        for (int i = 0; i < _parameter_blocks.size(); i++)
        {
            parameter_blocks.push_back(reinterpret_cast<long>(_parameter_blocks[i]));
        }

        drop_set = _drop_set;
        jacobians = _jacobians;
        residuals = _residuals;
    }

    ResidualBlockInfo4Mul(ResidualBlockInfo *residualBlock)
    {
        for (int i = 0; i < residualBlock->parameter_blocks.size(); i++)
        {
            parameter_blocks.push_back(reinterpret_cast<long>(residualBlock->parameter_blocks[i]));
        }

        drop_set = residualBlock->drop_set;
        jacobians = residualBlock->jacobians;
        residuals = residualBlock->residuals;
    }

    std::vector<long> parameter_blocks;
    std::vector<int> drop_set;
    std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobians;
    Eigen::VectorXd residuals;

    int localSize(int size)
    {
        return size == 7 ? 6 : size;
    }
};

class MarginalizationInfo4Mul
{
public:
    MarginalizationInfo4Mul(std::vector<ResidualBlockInfo *> _factors,
                            int _m, int _n,
                            std::unordered_map<long, int> _parameter_block_size,
                            std::unordered_map<long, int> _parameter_block_idx);
    int localSize(int size) const;
    int globalSize(int size) const;
    void marginalize();
    std::vector<ResidualBlockInfo4Mul> factors;
    int m, n;
    std::unordered_map<long, int> parameter_block_size;
    std::unordered_map<long, int> parameter_block_idx;

    Eigen::MatrixXd linearized_jacobians;
    Eigen::VectorXd linearized_residuals;
    const double eps = 1e-8;
};

struct ThreadsStruct
{
    std::vector<ResidualBlockInfo *> sub_factors;
    Eigen::MatrixXd A;
    Eigen::VectorXd b;
    std::unordered_map<long, int> parameter_block_size; // global size
    std::unordered_map<long, int> parameter_block_idx;  // local size
};

struct ThreadsStruct4Mul
{
    std::vector<ResidualBlockInfo4Mul> sub_factors;
    Eigen::MatrixXd A;
    Eigen::VectorXd b;
    std::unordered_map<long, int> parameter_block_size; // global size
    std::unordered_map<long, int> parameter_block_idx;  // local size
};

class MarginalizationInfo
{
public:
    MarginalizationInfo() { valid = true; };
    ~MarginalizationInfo();
    int localSize(int size) const;
    int globalSize(int size) const;
    void addResidualBlockInfo(ResidualBlockInfo *residual_block_info);
    void setParameters(int marginalization_m, int marginalization_n, Eigen::MatrixXd marginalization_linearized_jacobians, Eigen::VectorXd marginalization_linearized_residuals, bool marginalization_valid);
    void setParameters(Eigen::MatrixXd marginalization_linearized_jacobians, Eigen::VectorXd marginalization_linearized_residuals);
    void preMarginalize();
    void marginalize();
    void calMN();
    std::vector<double *> getParameterBlocks(std::unordered_map<long, double *> &addr_shift);

    std::vector<ResidualBlockInfo *> factors;
    int m, n;
    std::unordered_map<long, int> parameter_block_size; // global size
    int sum_block_size;
    std::unordered_map<long, int> parameter_block_idx; // local size
    std::unordered_map<long, double *> parameter_block_data;

    std::vector<int> keep_block_size; // global size
    std::vector<int> keep_block_idx;  // local size
    std::vector<double *> keep_block_data;

    Eigen::MatrixXd linearized_jacobians;
    Eigen::VectorXd linearized_residuals;
    const double eps = 1e-8;
    bool valid;
};

class MarginalizationFactor : public ceres::CostFunction
{
public:
    MarginalizationFactor(MarginalizationInfo *_marginalization_info);

    MarginalizationFactor(std::vector<int> _marginalization_keep_block_size,
                          std::vector<int> _marginalization_keep_block_idx,
                          int _marginalization_m,
                          int _marginalization_n,
                          std::vector<std::vector<double>> _marginalization_keep_block_data,
                          Eigen::VectorXd _marginalization_linearized_residuals,
                          Eigen::VectorXd _marginalization_linearized_jacobians);

    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const;

    int localSize(int size) const
    {
        return size == 7 ? 6 : size;
    }

    int globalSize(int size) const
    {
        return size == 6 ? 7 : size;
    }

    MarginalizationInfo *marginalization_info{};
    std::vector<int> marginalization_keep_block_size{};
    std::vector<int> marginalization_keep_block_idx{};
    int marginalization_m;
    int marginalization_n;
    std::vector<double *> marginalization_keep_block_data{};
    Eigen::VectorXd marginalization_linearized_residuals;
    Eigen::VectorXd marginalization_linearized_jacobians;
};
