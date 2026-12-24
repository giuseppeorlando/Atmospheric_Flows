/* ------------------------------------------------------------------------
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 * Copyright (C) 2022-2026 Giuseppe Orlando
 *
 * This code is free software; you can use it, redistribute it,
 * and/or modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * ------------------------------------------------------------------------
 *
 * Author: Giuseppe Orlando, 2026
 */
#pragma once

// Start by including the necessary header files
//
#include "mountain/ic_mountain.h"
#include "mountain/Rayleigh_damping.h"
#include "IGW/ic_IGW.h"
#include "steady/ic_steady_atmosphere.h"
#include "cold_bubble/ic_cold_bubble.h"
#include "baroclinic_wave/ic_baroclinic_wave.h"

#include <filesystem>
namespace fs = std::filesystem;

/**
 * @brief Construct a concrete test case from its user-facing name
 *
 * Keep this as a simple if-chain initially. It can later become a registry
 * without changing the solver-side interface.
 */
template<unsigned dim, typename T = double, typename... Args>
std::unique_ptr<TestCaseBase<dim, T>>
make_test_case(const std::string& tc_name,
               const std::string& tc_param_file,
               Args &&...args) {
  if(tc_name == "3D mountain" || tc_name == "2D mountain") {
    return std::make_unique<MountainTestCase<dim, T>>(tc_param_file, std::forward<Args>(args)...);
  }
  else if(tc_name == "inertia-gravity waves") {
    return std::make_unique<IGWTestCase<dim, T>>(tc_param_file, std::forward<Args>(args)...);
  }
  else if(tc_name == "steady atmosphere") {
    return std::make_unique<SteadyAtmosphereTestCase<dim, T>>(tc_param_file, std::forward<Args>(args)...);
  }
  else if(tc_name == "cold bubble") {
    return std::make_unique<ColdBubbleTestCase<dim, T>>(tc_param_file, std::forward<Args>(args)...);
  }
  else if(tc_name == "baroclinic wave") {
    return std::make_unique<BaroclinicWaveTestCase<dim, T>>(tc_param_file, std::forward<Args>(args)...);
  }

  AssertThrow(false,
              dealii::ExcMessage("Unknown test case: " + tc_name));
}

/**
 * @brief Print helper of a concrete test case from its user-facing name
 *
 * Keep this as a simple if-chain initially. It can later become a registry
 * without changing the solver-side interface.
 */
void print_help_test_case(const std::string& tc_name) {
  if(tc_name == "3D mountain" || tc_name == "2D mountain") {
    return print_help_tc<RunTimeParameters::MountainParameters>();
  }
  else if(tc_name == "inertia-gravity waves") {
    return print_help_tc<RunTimeParameters::IGWParameters>();
  }
  else if(tc_name == "steady atmosphere") {
    return print_help_tc<RunTimeParameters::SteadyParameters>();
  }
  else if(tc_name == "cold bubble") {
    return print_help_tc<RunTimeParameters::ColdBubbleParameters>();
  }
  else if(tc_name == "baroclinic wave") {
    return print_help_tc<RunTimeParameters::BaroclinicWaveParameters>();
  }

  AssertThrow(false,
              dealii::ExcMessage("Unknown test case: " + tc_name));
}
