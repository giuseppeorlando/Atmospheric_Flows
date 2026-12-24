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
 * Authors: Letizia Bottani, 2026
            Giuseppe Orlando, 2026
 */
#pragma once

// @sect{Include files}

// We start by including the necessary deal.II header files and some C++
// related ones
//
#include <deal.II/base/function.h>

#include "baroclinic_wave_parameters.h"
#include "../test_case.h"

#include "../../equation_data.h"

#include <cmath>

// @sect{Initial conditions}

// In this namespace, we declare the initial conditions for the baroclinic wave test case.
// For the moment, only the background state is implemented: an isothermal atmosphere
// with a uniform horizontal background velocity (the perturbation that triggers the
// baroclinic wave has still to be added). Since the initial conditions coincide with
// the background state, the test case does not provide the background state separately
// (see TestCaseBase in include/test_cases/test_case.h).
// The last coordinate is the vertical one (see include/physics/vertical_slice.h)
//
namespace IC_Baroclinic {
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
    Velocity(RunTimeParameters::BaroclinicWaveParameters& parameters_,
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
    RunTimeParameters::BaroclinicWaveParameters& parameters; /*!< Parameters specific of the test case */
    RunTimeParameters::Data_Storage& data;                   /*!< 'Global' parameters */
  };

  // Constructor which relies on the 'Function' constructor.
  //
  template<unsigned dim, typename T>
  Velocity<dim, T>::Velocity(RunTimeParameters::BaroclinicWaveParameters& parameters_,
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
    Pressure(RunTimeParameters::BaroclinicWaveParameters& parameters_,
             RunTimeParameters::Data_Storage& data_);

    /**
     * Evaluation of the pressure
     * @param p point coordinate
     * @param component spatial component to be evaluated (unused)
     */
    virtual T value(const Point<dim, T>& p,
                    const unsigned       component = 0) const override;

  private:
    RunTimeParameters::BaroclinicWaveParameters& parameters; /*!< Parameters specific of the test case */
    RunTimeParameters::Data_Storage& data;                   /*!< 'Global' parameters */
  };

  // Constructor which again relies on the 'Function' constructor.
  //
  template<unsigned dim, typename T>
  Pressure<dim, T>::Pressure(RunTimeParameters::BaroclinicWaveParameters& parameters_,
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

    const auto z = p[dim - 1]*data.L_ref;

    return (parameters.p_bar/data.p_ref)*
           std::exp(-static_cast<T>(EquationData::g)*z/(static_cast<T>(EquationData::R)*parameters.T_bar));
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
    Density(RunTimeParameters::BaroclinicWaveParameters& parameters_,
            RunTimeParameters::Data_Storage& data_);

    /**
     * Evaluation of the density
     * @param p point coordinate
     * @param component spatial component to be evaluated (unused)
     */
    virtual T value(const Point<dim, T>& p,
                    const unsigned       component = 0) const override;
  private:
    RunTimeParameters::BaroclinicWaveParameters& parameters; /*!< Parameters specific of the test case */
    RunTimeParameters::Data_Storage& data;                   /*!< 'Global' parameters */
  };

  // Constructor which again relies on the 'Function' constructor.
  //
  template<unsigned dim, typename T>
  Density<dim, T>::Density(RunTimeParameters::BaroclinicWaveParameters& parameters_,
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

    const auto z = p[dim - 1]*data.L_ref;

    const auto pres = parameters.p_bar*
                      std::exp(-static_cast<T>(EquationData::g)*z/(static_cast<T>(EquationData::R)*parameters.T_bar));

    return (pres/(static_cast<T>(EquationData::R)*parameters.T_bar))/data.rho_ref;
  }

} // namespace IC_Baroclinic

/**
 * @brief Baroclinic wave test case
 *
 * This type owns all the configuration of the baroclinic wave (for the moment, only
 * its background state) and hides the concrete implementations from the solver.
 */
template<unsigned dim, typename T = double>
using BaroclinicWaveTestCase = TestCase<dim, T,
                                        RunTimeParameters::BaroclinicWaveParameters,
                                        IC_Baroclinic::Density<dim, T>,
                                        IC_Baroclinic::Velocity<dim, T>,
                                        IC_Baroclinic::Pressure<dim, T>>;
