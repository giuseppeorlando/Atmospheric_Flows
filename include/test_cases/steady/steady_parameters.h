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

#include <string>

// @sect{Run-time parameters}
//
// Since our method has several parameters that can be fine-tuned we put them
// into an external file, so that they can be determined at run-time.
//
namespace RunTimeParameters {
  using namespace dealii;

  /**
   * @brief Parser for the parameters related to the steady atmosphere test case
   *
   * These do not belong in the global parser Data_Storage.
   */
  class SteadyParameters {
  public:
    /**
     * Class constructor
     */
    SteadyParameters() = default;

    /**
     * Declare the parameters for the steady atmosphere test case
     */
    void declare_parameters(ParameterHandler& prm);

    /**
     * Parse the parameters for the steady atmosphere test case
     */
    void parse_parameters(ParameterHandler& prm);

    /*--- Now declare the parameters to be parsed ---*/
    std::string background; /*!< Type of background state ('isothermal' or 'constant N') */
    double N;               /*!< Buoyancy frequency (only for 'constant N', N = 0 for a neutral atmosphere) */
    double u_bar;           /*!< Reference background velocity */
    double p_bar;           /*!< Reference background pressure */
    double T_bar;           /*!< Reference background temperature ('isothermal')
                                 or potential temperature at z = 0 ('constant N') */
  };

  // Declare the parameters for the steady atmosphere test case
  //
  void SteadyParameters::declare_parameters(ParameterHandler& prm) {
    prm.enter_subsection("Physical data");
    {
      prm.declare_entry("background",
                        "isothermal",
                        Patterns::Selection("isothermal|constant N"),
                        "The type of background state: 'isothermal' or 'constant N' (constant buoyancy frequency).");
      prm.declare_entry("N",
                        "0.01",
                        Patterns::Double(0.0),
                        "The buoyancy frequency (only for 'constant N', N = 0 for a neutral atmosphere).");
      prm.declare_entry("u_bar",
                        "0.0",
                        Patterns::Double(),
                        "The (horizontal) background velocity (0 for an atmosphere at rest).");
      prm.declare_entry("p_bar",
                        "100000.0",
                        Patterns::Double(0.0),
                        "The background pressure (at z = 0).");
      prm.declare_entry("T_bar",
                        "250.0",
                        Patterns::Double(0.0),
                        "The background temperature ('isothermal') or the potential temperature at z = 0 ('constant N').");
    }
    prm.leave_subsection();
  }

  // Parse the parameters for the steady atmosphere test case
  //
  void SteadyParameters::parse_parameters(ParameterHandler& prm) {
    prm.enter_subsection("Physical data");
    {
      background = prm.get("background");
      N          = prm.get_double("N");
      u_bar      = prm.get_double("u_bar");
      p_bar      = prm.get_double("p_bar");
      T_bar      = prm.get_double("T_bar");
    }
    prm.leave_subsection();
  }

} // namespace RunTimeParameters
