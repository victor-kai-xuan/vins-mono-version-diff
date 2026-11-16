/*******************************************************
 * VINS computation timing (DEBUG level).
 * Enable: ros2 run ... --ros-args --log-level vins_timing:=debug
 *         (or --log-level debug)
 *******************************************************/

#pragma once

#include <rcutils/logging_macros.h>

#define VINS_TIMING_LOGGER_NAME "vins_timing"

#define VINS_TIMING_MS(label, ms) \
  RCUTILS_LOG_DEBUG_NAMED(VINS_TIMING_LOGGER_NAME, "[timing] %s: %.3f ms", (label), static_cast<double>(ms))
