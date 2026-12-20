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

#include <deal.II/base/parameter_handler.h>

// @sect{Run-time parameters}
//
// Since our method has several parameters that can be fine-tuned we put them
// into an external file, so that they can be determined at run-time.
//
namespace RunTimeParameters {
  using namespace dealii;

  /**
   * @brief Parser for the parameters related to the cold bubble test case
   *
   * These do not belong in the global parser Data_Storage.
   */
  class ColdBubbleParameters {
  public:
    /**
     * Class constructor
     */
    ColdBubbleParameters() = default;

    /**
     * Declare the parameters for the cold bubble test case
     */
    void declare_parameters(ParameterHandler& prm);

    /**
     * Parse the parameters for the cold bubble test case
     */
    void parse_parameters(ParameterHandler& prm);

    /*--- Now declare the parameters to be parsed ---*/
    // Parameters of the bubble
    double dT;    /*!< Amplitude of the perturbation of the potential temperature (negative for a cold bubble) */
    double xc;    /*!< x-center of the bubble */
    double zc;    /*!< z-center of the bubble */
    double rb;    /*!< Radius of the region with constant perturbation */
    double sigma; /*!< Decay length of the perturbation outside the radius rb */

    // Background state (constant buoyancy frequency, neutral for N = 0)
    double N;     /*!< Buoyancy frequency (N = 0 for a neutral atmosphere) */
    double u_bar; /*!< Reference background velocity */
    double p_bar; /*!< Reference background pressure */
    double T_bar; /*!< Reference background potential temperature at z = 0 */
  };

  // Declare the parameters for the cold bubble test case
  //
  void ColdBubbleParameters::declare_parameters(ParameterHandler& prm) {
    prm.enter_subsection("Physical data");
    {
      prm.declare_entry("dT",
                        "-15.0",
                        Patterns::Double(),
                        "The amplitude of the perturbation of the potential temperature (negative for a cold bubble).");
      prm.declare_entry("xc",
                        "500.0",
                        Patterns::Double(),
                        "The x-center of the bubble.");
      prm.declare_entry("zc",
                        "1250.0",
                        Patterns::Double(),
                        "The z-center of the bubble.");
      prm.declare_entry("rb",
                        "50.0",
                        Patterns::Double(0.0),
                        "The radius of the region where the perturbation is constant.");
      prm.declare_entry("sigma",
                        "100.0",
                        Patterns::Double(0.0),
                        "The decay length of the (Gaussian) perturbation outside the radius rb.");

      prm.declare_entry("N",
                        "0.0",
                        Patterns::Double(0.0),
                        "The buoyancy frequency of the background state (N = 0 for a neutral atmosphere).");
      prm.declare_entry("u_bar",
                        "0.0",
                        Patterns::Double(),
                        "The (horizontal) background velocity.");
      prm.declare_entry("p_bar",
                        "100000.0",
                        Patterns::Double(0.0),
                        "The background pressure (at z = 0).");
      prm.declare_entry("T_bar",
                        "303.0",
                        Patterns::Double(0.0),
                        "The background potential temperature at z = 0.");
    }
    prm.leave_subsection();
  }

  // Parse the parameters for the cold bubble test case
  //
  void ColdBubbleParameters::parse_parameters(ParameterHandler& prm) {
    prm.enter_subsection("Physical data");
    {
      dT    = prm.get_double("dT");
      xc    = prm.get_double("xc");
      zc    = prm.get_double("zc");
      rb    = prm.get_double("rb");
      sigma = prm.get_double("sigma");

      N     = prm.get_double("N");
      u_bar = prm.get_double("u_bar");
      p_bar = prm.get_double("p_bar");
      T_bar = prm.get_double("T_bar");
    }
    prm.leave_subsection();
  }

} // namespace RunTimeParameters
