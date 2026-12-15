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

// @sect{Include files}

// We start by including the necessary deal.II header files and some C++
// related ones
//
#include <deal.II/base/function.h>

#include "steady_parameters.h"
#include "../background_state.h"
#include "../test_case.h"

#include "../../equation_data.h"

#include <cmath>

// @sect{Initial conditions}

// In this namespace, we declare the initial conditions for the steady atmosphere test case:
// a hydrostatic background state at rest (or with a uniform horizontal background velocity),
// which has to be preserved (well-balancing). Two background states are available
// (see include/test_cases/background_state.h):
// - 'isothermal': isothermal atmosphere;
// - 'constant N': atmosphere with constant buoyancy frequency (neutral for N = 0).
// Since the initial conditions coincide with the background state, the test case does not provide
// the background state separately (see TestCaseBase in include/test_cases/test_case.h).
// The last coordinate is the vertical one (see include/physics/vertical_slice.h)
//
namespace IC_Steady {
  using namespace dealii;

  /**
   * We declare now the class that describes the initial condition for the velocity.
   */
  template<unsigned dim, typename T = double>
  class Velocity: public Function<dim, T> {
  public:
    /**
     * Class constructor
     * @param parameters_ auxiliary structure with parameters specific of the test case
     * @param data_ auxiliary structure with 'generic' parameters
     */
    Velocity(RunTimeParameters::SteadyParameters& parameters_,
             RunTimeParameters::Data_Storage& data_);

    /**
     * Evaluation of the velocity for each component
     * @param p point coordinate
     * @param component spatial component to be evaluated
     */
    virtual T value(const Point<dim, T>& p,
                    const unsigned       component = 0) const override;

    /**
     * Vector evaluation of the velocity
     * @param p point coordinate
     * @return values vector with all components of the velocity
     */
    virtual void vector_value(const Point<dim, T>& p,
                              Vector<T>&           values) const override;

  private:
    RunTimeParameters::SteadyParameters& parameters; /*!< Parameters specific of the test case */
    RunTimeParameters::Data_Storage& data;           /*!< 'Global' parameters */
  };

  // Constructor which relies on the 'Function' constructor.
  //
  template<unsigned dim, typename T>
  Velocity<dim, T>::Velocity(RunTimeParameters::SteadyParameters& parameters_,
                             RunTimeParameters::Data_Storage& data_):
    Function<dim, T>(EquationData::n_comp_u, data_.initial_time), parameters(parameters_), data(data_) {}

  // Specify the value for each spatial component. This function is overriden.
  //
  template<unsigned dim, typename T>
  T Velocity<dim, T>::value(const Point<dim, T>& p,
                            const unsigned       component) const {
    (void)p;
    AssertIndexRange(component, EquationData::n_comp_u);

    if(component == 0) {
      return parameters.u_bar/data.u_ref;
    }
    else {
      return static_cast<T>(0.0);
    }
  }

  // Put together for a vector evaluation of the velocity.
  //
  template<unsigned dim, typename T>
  void Velocity<dim, T>::vector_value(const Point<dim, T>& p,
                                      Vector<T>&           values) const {
    Assert(values.size() == EquationData::n_comp_u, ExcDimensionMismatch(values.size(), EquationData::n_comp_u));

    for(unsigned i = 0; i < EquationData::n_comp_u; ++i) {
      values[i] = value(p, i);
    }
  }


  /**
   * We do the same for the pressure.
   */
  template<unsigned dim, typename T = double>
  class Pressure: public Function<dim, T> {
  public:
    /**
     * Class constructor
     * @param parameters_ auxiliary structure with parameters specific of the test case
     * @param data_ auxiliary structure with 'generic' parameters
     */
    Pressure(RunTimeParameters::SteadyParameters& parameters_,
             RunTimeParameters::Data_Storage& data_);

    /**
     * Evaluation of the pressure
     * @param p point coordinate
     * @param component spatial component to be evaluated (unused)
     */
    virtual T value(const Point<dim, T>& p,
                    const unsigned       component = 0) const override;

  private:
    RunTimeParameters::SteadyParameters& parameters; /*!< Parameters specific of the test case */
    RunTimeParameters::Data_Storage& data;           /*!< 'Global' parameters */
  };

  // Constructor which again relies on the 'Function' constructor.
  //
  template<unsigned dim, typename T>
  Pressure<dim, T>::Pressure(RunTimeParameters::SteadyParameters& parameters_,
                             RunTimeParameters::Data_Storage& data_):
    Function<dim, T>(1, data_.initial_time), parameters(parameters_), data(data_) {}

  // Evaluation depending on the spatial coordinates. The input argument 'component'
  // will be unused but it has to be kept to override
  //
  template<unsigned dim, typename T>
  T Pressure<dim, T>::value(const Point<dim, T>& p,
                            const unsigned       component) const {
    (void)component;
    AssertIndexRange(component, 1);

    // Atmosphere with constant buoyancy frequency
    if(parameters.background == "constant N") {
      const auto Gamma = (static_cast<T>(EquationData::Cp_Cv) - static_cast<T>(1.0))/
                         static_cast<T>(EquationData::Cp_Cv);

      return (parameters.p_bar/data.p_ref)*std::pow(BackgroundState::exner_constant_N<T>(p[dim - 1], data.L_ref,
                                                                                         parameters.N, parameters.T_bar),
                                                    static_cast<T>(1.0)/Gamma);
    }

    // Isothermal atmosphere (delta is the inverse of the scale height)
    const auto delta = static_cast<T>(EquationData::g)/(static_cast<T>(EquationData::R)*parameters.T_bar);

    return (parameters.p_bar/data.p_ref)*std::exp(-delta*p[dim - 1]*data.L_ref);
  }


  /**
   * We do the same for the density.
   */
  template<unsigned dim, typename T = double>
  class Density: public Function<dim, T> {
  public:
    /**
     * Class constructor
     * @param parameters_ auxiliary structure with parameters specific of the test case
     * @param data_ auxiliary structure with 'generic' parameters
     */
    Density(RunTimeParameters::SteadyParameters& parameters_,
            RunTimeParameters::Data_Storage& data_);

    /**
     * Evaluation of the density
     * @param p point coordinate
     * @param component spatial component to be evaluated (unused)
     */
    virtual T value(const Point<dim, T>& p,
                    const unsigned       component = 0) const override;

  private:
    RunTimeParameters::SteadyParameters& parameters; /*!< Parameters specific of the test case */
    RunTimeParameters::Data_Storage& data;           /*!< 'Global' parameters */
  };

  // Constructor which again relies on the 'Function' constructor.
  //
  template<unsigned dim, typename T>
  Density<dim, T>::Density(RunTimeParameters::SteadyParameters& parameters_,
                           RunTimeParameters::Data_Storage& data_):
    Function<dim, T>(1, data_.initial_time), parameters(parameters_), data(data_) {}

  // Evaluation depending on the spatial coordinates. The input argument 'component'
  // will be unused but it has to be kept to override
  //
  template<unsigned dim, typename T>
  T Density<dim, T>::value(const Point<dim, T>& p,
                           const unsigned       component) const {
    (void)component;
    AssertIndexRange(component, 1);

    // Background density (at z = 0)
    const auto rho_bar = parameters.p_bar/(static_cast<T>(EquationData::R)*parameters.T_bar);

    // Atmosphere with constant buoyancy frequency
    if(parameters.background == "constant N") {
      const auto pi_bar    = BackgroundState::exner_constant_N<T>(p[dim - 1], data.L_ref, parameters.N, parameters.T_bar);
      const auto theta_bar = BackgroundState::potential_temperature_constant_N<T>(p[dim - 1], data.L_ref,
                                                                                  parameters.N, parameters.T_bar);

      return (rho_bar/data.rho_ref)*
             parameters.T_bar/theta_bar*std::pow(pi_bar, static_cast<T>(1.0)/
                                                 (static_cast<T>(EquationData::Cp_Cv) - static_cast<T>(1.0)));
    }

    // Isothermal atmosphere (delta is the inverse of the scale height)
    const auto z     = p[dim - 1]*data.L_ref;
    const auto delta = static_cast<T>(EquationData::g)/(static_cast<T>(EquationData::R)*parameters.T_bar);

    return rho_bar*std::exp(-delta*z)/data.rho_ref;
  }

} // namespace IC_Steady

/**
 * @brief Steady atmosphere test case
 *
 * This type owns all the configuration of the steady atmosphere (hydrostatic background state
 * at rest or with a uniform horizontal velocity) and hides the concrete implementations from the solver.
 */
template<unsigned dim, typename T = double>
using SteadyAtmosphereTestCase = TestCase<dim, T,
                                          RunTimeParameters::SteadyParameters,
                                          IC_Steady::Density<dim, T>,
                                          IC_Steady::Velocity<dim, T>,
                                          IC_Steady::Pressure<dim, T>>;
