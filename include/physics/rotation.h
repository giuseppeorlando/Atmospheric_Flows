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
 * Authors: Letizia Bottani, Giuseppe Orlando, 2026
 */
#pragma once

// @sect{Include files}

// We start by including the necessary header files
//
#include <deal.II/base/exceptions.h>
#include <deal.II/base/tensor.h>

#include "../equation_data.h"

#include <string>

// @sect{Rotation}

// In this namespace, we implement the auxiliary structures and functions to take into account
// rotational effects through the Coriolis force on an f-plane. The rotation axis is aligned
// with the vertical direction, so that the Coriolis force acts only on the horizontal velocity components
// (see include/physics/vertical_slice.h for the relation between velocity components and directions of the mesh)
//
namespace Rotation {
  using namespace dealii;

  /**
   * Available formulations for the rotation term:
   * - none: no rotation;
   * - R1: the Coriolis force at the current stage is treated through the fixed point loop;
   * - R2: the Coriolis force at the current stage is included in the linear system for the pressure
   *       through (A + R)^{-1} = (I + beta J)^{-1} A^{-1}, with beta = a_tilde*dt/Ro (see inverse_rotation_term).
   *       Moreover, also the work of the gravity and of the Coriolis force in the energy equation at the current
   *       stage is included in the linear system for the pressure (since u.(k x u) = 0, the work of the Coriolis force
   *       reduces to (1/Ro)*rho*u.(k x u_bar), which is linear in u). Since the Coriolis force acts on u - u_bar, the momentum
   *       equation at the current stage reads
   *         rho*u + a_tilde*dt*(1/Ro)*rho*(k x u) = rhs + a_tilde*dt*(1/Ro)*rho*(k x u_bar),
   *       i.e. only the part acting on u is treated implicitly, whereas the known contribution
   *       of the background velocity is moved to the rhs.
   * The Coriolis force can be switched off for R1 and R2 (parameter 'coriolis_force', i.e. 1/Ro = 0):
   * R2 then includes only the work of gravity in the linear system for the pressure, whereas R1 coincides with none.
   */
  enum class Formulation {none, R1, R2};

  /**
   * Convert the name of the formulation (as read from the parameter file) into the corresponding enumeration
   * @param name name of the formulation
   * @return the corresponding formulation
   */
  inline Formulation string_to_formulation(const std::string& name) {
    if(name == "none") {
      return Formulation::none;
    }
    else if(name == "R1") {
      return Formulation::R1;
    }
    else if(name == "R2") {
      return Formulation::R2;
    }
    else {
      AssertThrow(false, ExcMessage("Unknown formulation for the rotation term: " + name));
    }

    return Formulation::none;
  }

  /**
   * Coriolis force (non-dimensional) on an f-plane, i.e. (1/Ro)*rho*(k x u_rel), with k the unit vector
   * along the vertical direction. The Coriolis force acts on the velocity relative to the background velocity.
   * For a non-zero background velocity u_bar, the Coriolis force performs the work (1/Ro)*rho*u.(k x u_bar),
   * which is included in the energy equation (it corresponds to the work of the pressure gradient balancing
   * the Coriolis force acting on the background velocity, which is not represented)
   * @param rho density
   * @param u_rel velocity relative to the background velocity
   * @param inv_Ro inverse of the Rossby number
   * @return the Coriolis force
   */
  template<typename Number, typename T>
  inline DEAL_II_ALWAYS_INLINE
  Tensor<1, EquationData::n_comp_u, Number> coriolis_term(const Number& rho,
                                                          const Tensor<1, EquationData::n_comp_u, Number>& u_rel,
                                                          const T inv_Ro) {
    Tensor<1, EquationData::n_comp_u, Number> res;
    res[0] = -inv_Ro*rho*u_rel[1];
    res[1] = inv_Ro*rho*u_rel[0];

    return res;
  }

  /**
   * Inverse of (I + beta J), with J the matrix associated to k x u, i.e. J(u, v, w) = (-v, u, 0).
   * Since J acts only among the velocity components, this can be applied independently for each degree of freedom
   * @param v velocity components associated to a degree of freedom
   * @param beta coefficient of J (a_tilde*dt/Ro)
   * @return (I + beta J)^{-1} v
   */
  template<typename Number, typename T>
  inline DEAL_II_ALWAYS_INLINE
  Tensor<1, EquationData::n_comp_u, Number> inverse_rotation_term(const Tensor<1, EquationData::n_comp_u, Number>& v,
                                                                  const T beta) {
    const auto s = static_cast<T>(1.0)/(static_cast<T>(1.0) + beta*beta);

    Tensor<1, EquationData::n_comp_u, Number> res;
    res[0] = s*(v[0] + beta*v[1]);
    res[1] = s*(v[1] - beta*v[0]);
    res[2] = v[2];

    return res;
  }
} // namespace Rotation
