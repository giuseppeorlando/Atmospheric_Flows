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

// We start by including the necessary deal.II header file and some C++
// related ones
//
#include <deal.II/base/parameter_handler.h>

#include <fstream>

// @sect{Run-time parameters}
//
// Since our method has several parameters that can be fine-tuned we put them
// into an external file, so that they can be determined at run-time.
//
namespace RunTimeParameters {
  using namespace dealii;

  /**
   * This is the class for the simulation parameters that, theoretically,
   * should be set independently of the specific configuration / test case.
   */
  class Data_Storage {
  public:
    /**
     * Class constructor
     */
    Data_Storage();

    /**
     * Declare the parameters
     */
    void declare_parameters();

    /**
     * Read the parameters
     * @param filename name of input file with parameters
     */
    void parse_parameters(const std::string& filename);

    /**
     * Print helper of parameters
     */
    void print_parameters() const;

    /*--- Start with the test case configuration ---*/
    std::string tc_name;       /*!< Identifier of the test case */
    std::string tc_param_file; /*!< Name of the parameters file for the specific test case */

    /*--- Start with physical parameters ---*/
    double initial_time; /*!< Variable to set the initial time (default equal to 0) */
    double final_time;   /*!< Variable to set the final time */

    double x_min; /*!< Left-end domain x direction */
    double x_max; /*!< Right-end domain x direction */
    double y_min; /*!< Left-end domain y direction */
    double y_max; /*!< Right-end domain y direction */
    double z_min; /*!< Left-end domain z direction */
    double z_max; /*!< Right-end domain z direction */

    // The present code is meant to work using non-dimensional variables and using
    // the non-dimensional equations described in Orlando et al., JCP, 2022.
    // If one wishes to consider a dimensional version, it is sufficient
    // to set the Mach numer equal to 1 and the Froude number equal to 1/sqrt(g),
    // where g is, as usual, the acceleration of gravity.
    //
    double Mach;   /*!< The Mach number */
    double Froude; /*!< The Froude number */

    // Rotational effects (Coriolis force on an f-plane, see include/physics/rotation.h)
    double      Rossby;               /*!< The Rossby number */
    std::string rotation_formulation; /*!< Formulation of the rotation term ('none' for no rotation) */
    bool        coriolis_force;       /*!< Flag to include the Coriolis force (only for 'R1' and 'R2') */

    std::string energy_formulation; /*!< Form of the energy equation: 'gravity work' (work of gravity as a source)
                                         or 'potential energy' (potential energy included in the energy, no source) */
    std::string potential_energy_treatment; /*!< Treatment of the potential energy flux: 'implicit' (as the enthalpy flux)
                                                 or 'explicit' (as the mass flux) */

    double L_ref;   /*!< Reference length */
    double u_ref;   /*!< Reference velocity */
    double p_ref;   /*!< Reference pressure */
    double T_ref;   /*!< Reference temperature */
    double rho_ref; /*!< Reference density */

    /*--- Numerical parameters ---*/
    unsigned degree_u;   /*!< Polynomial degree for the velocity (not used so far) */
    unsigned degree_rho; /*!< Polynomial degree for the density (not used so far) */
    unsigned degree_p;   /*!< Polynomial degree for the pressure (not used so far) */

    double dt;       /*!< The time step */
    std::string CFL; /*!< The Courant number (declared as string so as to verify if empty or not) */

    double atol_fixed_point; /*!< Absolute tolerance for the fixed point loop */
    double rtol_fixed_point; /*!< Relative tolerance for the fixed point loop */

    /*--- Mesh parameters ---*/
    unsigned n_elements_x;     /*!< Number of (initial) elements along x direction */
    unsigned n_elements_y;     /*!< Number of (initial) elements along y direction */
    unsigned n_elements_z;     /*!< Number of (initial) elements along z direction */
    unsigned n_global_refines; /*!< Number of global refinements for the initial (coarse) mesh */

    unsigned degree_mapping; /*!< Degree of mapping for curved boundary (not used so far) */

    unsigned max_loc_refinements;   /*!< Maximum number of refinements allowed */
    unsigned min_loc_refinements;   /*!< Minimum number of refinements allowed */
    unsigned refinement_iterations; /*!< How often performing mesh adaptation */

    /*--- Parameters related to the linear solver ---*/
    unsigned max_iterations; /*!< Maximum number of iterations for the linear solver */
    double   atol_iterative; /*!< Absolute tolerance for the linear solver */
    double   rtol_iterative; /*!< Relative tolerance for the linear solver */

    /*--- Parameters related to the systems with the mass matrices (density, velocity, internal energy) ---*/
    std::string mass_solver_density,  /*!< Solver for the mass matrices of density, velocity */
                mass_solver_velocity, /*!< and internal energy ('direct', 'defect correction' or 'CG') */
                mass_solver_energy;
    double      atol_mass;            /*!< Absolute tolerance for the mass matrices (CG) */
    double      rtol_mass;            /*!< Relative tolerance for the mass matrices (CG) */
    std::string mass_preconditioner;  /*!< Preconditioner for CG ('block Jacobi', 'Jacobi' or 'none') */
    std::string mass_quadrature_density,  /*!< Quadrature for the mass matrices of density, velocity */
                mass_quadrature_velocity, /*!< and internal energy ('inverse' or 'exact') */
                mass_quadrature_energy;
    std::string mass_quadrature_preconditioner; /*!< Quadrature for the Jacobi preconditioner ('same', 'inverse' or 'exact') */

    /*--- Parameters related to the output ---*/
    bool        verbose;         /*!< Choose if being verbose or not */
    unsigned    output_interval; /*!< Set how often save the fields */
    std::string n_files;         /*!< Set how often save the fields through the number of output files (potentially unused) */
    std::string dt_save;         /*!< Set after how much time perfoming the save (potentially unused) */

    std::string dir; /*!< Directory where the data are saved */

    bool integral_analysis; /*!< Choose if saving at each time step integral quantities and maximum velocity */

    /*--- Auxiliary parameters related to restart ---*/
    bool     restart;
    bool     save_for_restart;
    unsigned step_restart;
    double   time_restart;
    bool     as_initial_conditions;

  protected:
    ParameterHandler prm; /*!< Auxiliary variable (deal.II structure) which handles the parameters */
  };

  // In the constructor of this class we declare all the parameters
  //
  Data_Storage::Data_Storage() {
    declare_parameters();
  }

  // Function to delcare all parameters desired.
  // We employ the 'enter_subsection' to divide into categories and
  // the 'declare_entry' to declare a certain parameter to be setted
  //
  void Data_Storage::declare_parameters() {
    /*--- Start declaring entries for the test case ---*/
    prm.enter_subsection("Test case");
    {
      prm.declare_entry("test_case",
                        "3D mountain",
                        Patterns::Selection("3D mountain|2D mountain|inertia-gravity waves|steady atmosphere|cold bubble"),
                        "Name of the configuration of interest.");
      prm.declare_entry("test_case_parameters",
                        "ic_3D_nonhydrostatic.prm",
                        Patterns::FileName(),
                        "Name of the file of the parameters "
                        "for the configuration of interest.");
    }
    prm.leave_subsection();

    /*--- Start declaring entries for the physical parameters ---*/
    prm.enter_subsection("Physical data");
    {
      prm.declare_entry("initial_time",
                        "0.0",
                        Patterns::Double(0.0),
                        "The initial time of the simulation.");
      prm.declare_entry("final_time",
                        "1.0",
                        Patterns::Double(0.0),
                        "The final time of the simulation.");

      prm.declare_entry("x_min",
                        "0.0",
                        Patterns::Double(),
                        "The left-end of the domain along x-direction.");
      prm.declare_entry("x_max",
                        "1.0",
                        Patterns::Double(),
                        "The right-end of the domain along x-direction.");
      prm.declare_entry("y_min",
                        "0.0",
                        Patterns::Double(),
                        "The left-end of the domain along y-direction.");
      prm.declare_entry("y_max",
                        "1.0",
                        Patterns::Double(),
                        "The right-end of the domain along y-direction.");
      prm.declare_entry("z_min",
                        "0.0",
                        Patterns::Double(),
                        "The left-end of the domain along z-direction.");
      prm.declare_entry("z_max",
                        "1.0",
                        Patterns::Double(),
                        "The right-end of the domain along z-direction.");

      prm.declare_entry("Mach",
                        "1.0",
                        Patterns::Double(0.0),
                        " The Mach number.");
      prm.declare_entry("Froude",
                        "0.319275428407050",
                        Patterns::Double(0.0),
                        "The Froude number.");
      prm.declare_entry("Rossby",
                        "100.0",
                        Patterns::Double(0.0),
                        "The Rossby number (used only in presence of rotation).");
      prm.declare_entry("rotation_formulation",
                        "none",
                        Patterns::Selection("none|R1|R2"),
                        "Formulation of the rotation term: 'none' (no rotation), 'R1' or 'R2' "
                        "(see include/physics/rotation.h).");
      prm.declare_entry("energy_formulation",
                        "gravity work",
                        Patterns::Selection("gravity work|potential energy"),
                        "Form of the energy equation: 'gravity work' (equation for the total energy rho*E with the work "
                        "of gravity as a source) or 'potential energy' (equation for rho*E + rho*Phi, Phi = (Ma^2/Fr^2)*z, "
                        "in divergence form, without the work of gravity). Not available with the R2 formulation.");
      prm.declare_entry("potential_energy_treatment",
                        "implicit",
                        Patterns::Selection("implicit|explicit"),
                        "Treatment of the potential energy flux rho*Phi*u with 'energy_formulation = potential energy': "
                        "'implicit' (as the enthalpy flux, with the contribution at the current stage in the linear "
                        "system for the pressure) or 'explicit' (as the mass flux).");
      prm.declare_entry("coriolis_force",
                        "true",
                        Patterns::Bool(),
                        "This indicates whether the Coriolis force is included (only for 'R1' and 'R2'). "
                        "With 'R2' and 'false', the work of gravity in the energy equation at the current stage "
                        "is included in the linear system for the pressure, without rotation.");

      prm.declare_entry("L_ref",
                        "1.0",
                        Patterns::Double(0.0),
                        "The reference length.");
      prm.declare_entry("u_ref",
                        "1.0",
                        Patterns::Double(0.0),
                        "The reference velocity.");
      prm.declare_entry("p_ref",
                        "1.0",
                        Patterns::Double(0.0),
                        "The reference pressure.");
      prm.declare_entry("T_ref",
                        "1.0",
                        Patterns::Double(0.0),
                        "The reference temperature.");
      prm.declare_entry("rho_ref",
                        "1.0",
                        Patterns::Double(0.0),
                        "The reference density.");
    }
    prm.leave_subsection();

    /*--- Focus now on some numerical parameters ---*/
    prm.enter_subsection("Numerical data");
    {
      prm.declare_entry("degree_u",
                        "1",
                        Patterns::Integer(0, 15),
                        "The polynomial degree for the velocity.");
      prm.declare_entry("degree_rho",
                        "1",
                        Patterns::Integer(0, 15),
                        "The polynomial degree for the density.");
      prm.declare_entry("degree_p",
                        "1",
                        Patterns::Integer(0, 15),
                        "The polynomial degree for the pressure.");

      prm.declare_entry("dt",
                        "5e-4",
                        Patterns::Double(0.0),
                        "The time step size.");
      prm.declare_entry("CFL",
                        "",
                        Patterns::Anything(),
                        "The CFL value (declared as string in case unused).");

      prm.declare_entry("atol_fixed_point",
                        "1e-12",
                        Patterns::Double(0.0),
                        "The absolute tolerance for the fixed point loop.");
      prm.declare_entry("rtol_fixed_point",
                        "1e-10",
                        Patterns::Double(0.0),
                        "The relative tolerance for the fixed point loop.");
    }
    prm.leave_subsection();

    /*--- Focus now on some mesh parameters ---*/
    prm.enter_subsection("Mesh parameters");
    {
      prm.declare_entry("n_elements_x",
                        "1",
                        Patterns::Integer(0, 100000000),
                        "The number of (initial) elements along x direction.");
      prm.declare_entry("n_elements_y",
                        "1",
                        Patterns::Integer(0, 100000000),
                        "The number of (initial) elements along y direction.");
      prm.declare_entry("n_elements_z",
                        "1",
                        Patterns::Integer(0, 100000000),
                        "The number of (initial) elements along z direction.");
      prm.declare_entry("n_of_refines",
                        "3",
                        Patterns::Integer(0, 15),
                        "The number of global refinements we want for the mesh.");

      prm.declare_entry("degree_mapping",
                        "1",
                         Patterns::Integer(1, 15),
                         "The polynomial degree mapping curved boundary.");

      prm.declare_entry("max_loc_refinements",
                        "4",
                         Patterns::Integer(1, 10),
                         "The number of maximum local refinements in case of adaptive mesh.");
      prm.declare_entry("min_loc_refinements",
                        "2",
                         Patterns::Integer(0, 10),
                         "The number of minimum local refinements in case of adaptive mesh.");
      prm.declare_entry("refinement_iterations",
                        "0",
                         Patterns::Integer(0, 100000000),
                         "How ofter performing mesh adaptation if desired.");
    }
    prm.leave_subsection();

    /*--- Focus now on the data of the linear solvers ---*/
    prm.enter_subsection("Data linear solvers");
    {
      prm.declare_entry("max_iterations",
                        "1000",
                        Patterns::Integer(1, 30000),
                        "The maximal number of iterations GMRES must make.");
      prm.declare_entry("atol_iterative",
                        "1e-14",
                        Patterns::Double(0.0),
                        "The absolute tolerance for the linear solver.");
      prm.declare_entry("rtol_iterative",
                        "1e-12",
                        Patterns::Double(0.0),
                        "The relative tolerance for the linear solver.");
      for(const std::string variable: {"density", "velocity", "energy"}) {
        prm.declare_entry("mass_solver_" + variable,
                          "direct",
                          Patterns::Selection("direct|defect correction|CG"),
                          "The solver for the systems with the mass matrix of the " + variable + " "
                          "(update and, for velocity and energy, implicit pressure system): 'direct' (cellwise inverse), "
                          "'defect correction' (cellwise inverse + one step x <- x + M^{-1}(b - M x)) or 'CG'.");
      }
      prm.declare_entry("atol_mass",
                        "0.0",
                        Patterns::Double(0.0),
                        "The absolute tolerance for the mass matrices (only 'CG').");
      prm.declare_entry("rtol_mass",
                        "1e-14",
                        Patterns::Double(0.0),
                        "The relative tolerance for the mass matrices (only 'CG').");
      prm.declare_entry("mass_preconditioner",
                        "block Jacobi",
                        Patterns::Selection("block Jacobi|Jacobi|none"),
                        "The preconditioner for the mass matrices (only 'CG'): "
                        "'block Jacobi' (cellwise inverse), 'Jacobi' (diagonal of the mass matrix) or 'none'.");
      for(const std::string variable: {"density", "velocity", "energy"}) {
        prm.declare_entry("mass_quadrature_" + variable,
                          "inverse",
                          Patterns::Selection("inverse|exact"),
                          "The quadrature for the mass matrix of the " + variable + " (only 'defect correction' and 'CG'): "
                          "'inverse' (degree + 1 Gauss points, as for the cellwise inverse) or "
                          "'exact' (quadrature of the cell terms, exact also for a curved mapping).");
      }
      prm.declare_entry("mass_quadrature_preconditioner",
                        "same",
                        Patterns::Selection("same|inverse|exact"),
                        "The quadrature for the diagonal of the mass matrices (only 'CG' with 'Jacobi'): "
                        "'same' (as the corresponding mass matrix), 'inverse' or 'exact' (for all the mass matrices).");
    }
    prm.leave_subsection();

    /*--- Focus now on the restart parameters ---*/
    prm.enter_subsection("Restart data");
    {
      prm.declare_entry("time_restart",
                        "5e-4",
                        Patterns::Double(0.0),
                        "The time of restart.");
      prm.declare_entry("step_restart",
                        "0",
                         Patterns::Integer(0, 100000000),
                         "The step at which restart occurs.");
      prm.declare_entry("restart",
                        "false",
                        Patterns::Bool(),
                        "This indicates whether we are in presence of a "
                        "restart or not.");
      prm.declare_entry("save_for_restart",
                        "false",
                        Patterns::Bool(),
                        "This indicates whether we want to save for possible "
                        "restart or not.");
      prm.declare_entry("as_initial_conditions",
                        "false",
                        Patterns::Bool(),
                        "This indicates whether restart is used as initial condition "
                        "or to continue the simulation.");
    }
    prm.leave_subsection();

    /*--- Output related parameters ---*/
    prm.enter_subsection("Output data");
    {
      prm.declare_entry("verbose",
                        "true",
                        Patterns::Bool(),
                        "This indicates whether the output of the solution "
                        "process should be verbose.");

      prm.declare_entry("output_interval",
                        "1",
                        Patterns::Integer(1),
                        "This indicates between how many time steps we print "
                        "the solution.");
      prm.declare_entry("n_files",
                        "",
                        Patterns::Anything(),
                        "The number of files to be saved "
                        "(declared as string in case unsued).");
      prm.declare_entry("dt_save",
                        "",
                        Patterns::Anything(),
                        "The time interval for saving "
                        "(declared as string in case unsued).");

      prm.declare_entry("saving directory",
                        "SimTest",
                        Patterns::DirectoryName(),
                        "Name of the directory to save data.");

      prm.declare_entry("integral_analysis",
                        "false",
                        Patterns::Bool(),
                        "This indicates whether the integrals of density, total energy and mathematical entropy "
                        "and the maximum velocity are saved at each time step (e.g. to analyze the preservation "
                        "of a background state at rest).");
    }
    prm.leave_subsection();
  }

  // Function to read all declared parameters in the constructor
  //
  void Data_Storage::parse_parameters(const std::string& filename) {
    try {
      std::ifstream file(filename);
      AssertThrow(file, ExcFileNotOpen(filename));

      prm.parse_input(file);
    }
    catch(const ExcFileNotOpen& exc) {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Exception on processing: " << std::endl
                << exc.what() << std::endl
                << "Using default values!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
    }

    /*--- Start with entries related to the test case ---*/
    prm.enter_subsection("Test case");
    {
      tc_name       = prm.get("test_case");
      tc_param_file = prm.get("test_case_parameters");
    }
    prm.leave_subsection();

    /*--- Start with physical related parameters ---*/
    prm.enter_subsection("Physical data");
    {
      initial_time = prm.get_double("initial_time");
      final_time   = prm.get_double("final_time");

      x_min = prm.get_double("x_min");
      x_max = prm.get_double("x_max");
      y_min = prm.get_double("y_min");
      y_max = prm.get_double("y_max");
      z_min = prm.get_double("z_min");
      z_max = prm.get_double("z_max");

      Mach   = prm.get_double("Mach");
      Froude = prm.get_double("Froude");

      Rossby               = prm.get_double("Rossby");
      rotation_formulation = prm.get("rotation_formulation");
      coriolis_force       = prm.get_bool("coriolis_force");

      energy_formulation         = prm.get("energy_formulation");
      potential_energy_treatment = prm.get("potential_energy_treatment");

      L_ref   = prm.get_double("L_ref");
      u_ref   = prm.get_double("u_ref");
      p_ref   = prm.get_double("p_ref");
      T_ref   = prm.get_double("T_ref");
      rho_ref = prm.get_double("rho_ref");
    }
    prm.leave_subsection();

    /*--- Focus now on some numerical parameters ---*/
    prm.enter_subsection("Numerical data");
    {
      degree_u   = prm.get_integer("degree_u");
      degree_rho = prm.get_integer("degree_rho");
      degree_p   = prm.get_integer("degree_p");

      dt  = prm.get_double("dt");
      CFL = prm.get("CFL");

      atol_fixed_point = prm.get_double("atol_fixed_point");
      rtol_fixed_point = prm.get_double("rtol_fixed_point");
    }
    prm.leave_subsection();

    /*--- Focus now on some mesh parameters ---*/
    prm.enter_subsection("Mesh parameters");
    {
      n_elements_x     = prm.get_integer("n_elements_x");
      n_elements_y     = prm.get_integer("n_elements_y");
      n_elements_z     = prm.get_integer("n_elements_z");
      n_global_refines = prm.get_integer("n_of_refines");

      degree_mapping = prm.get_integer("degree_mapping");

      max_loc_refinements   = prm.get_integer("max_loc_refinements");
      min_loc_refinements   = prm.get_integer("min_loc_refinements");
      refinement_iterations = prm.get_integer("refinement_iterations");
    }
    prm.leave_subsection();

    /*--- Focus now on the data of the linear solvers ---*/
    prm.enter_subsection("Data linear solvers");
    {
      max_iterations = prm.get_integer("max_iterations");
      atol_iterative = prm.get_double("atol_iterative");
      rtol_iterative = prm.get_double("rtol_iterative");

      mass_solver_density  = prm.get("mass_solver_density");
      mass_solver_velocity = prm.get("mass_solver_velocity");
      mass_solver_energy   = prm.get("mass_solver_energy");
      atol_mass            = prm.get_double("atol_mass");
      rtol_mass            = prm.get_double("rtol_mass");

      mass_preconditioner = prm.get("mass_preconditioner");

      mass_quadrature_density  = prm.get("mass_quadrature_density");
      mass_quadrature_velocity = prm.get("mass_quadrature_velocity");
      mass_quadrature_energy   = prm.get("mass_quadrature_energy");

      mass_quadrature_preconditioner = prm.get("mass_quadrature_preconditioner");
    }
    prm.leave_subsection();

    /*--- Read parameters related to restart ---*/
    prm.enter_subsection("Restart data");
    {
      time_restart          = prm.get_double("time_restart");
      step_restart          = prm.get_integer("step_restart");
      restart               = prm.get_bool("restart");
      save_for_restart      = prm.get_bool("save_for_restart");
      as_initial_conditions = prm.get_bool("as_initial_conditions");
    }
    prm.leave_subsection();

    /*--- Output related data ---*/
    prm.enter_subsection("Output data");
    {
      verbose = prm.get_bool("verbose");

      output_interval = prm.get_integer("output_interval");
      n_files         = prm.get("n_files");
      dt_save         = prm.get("dt_save");

      dir = prm.get("saving directory");

      integral_analysis = prm.get_bool("integral_analysis");
    }
  }

  // Print helper of parameters
  //
  void Data_Storage::print_parameters() const {
    prm.print_parameters(std::cout, ParameterHandler::Description);
  }

} // namespace RunTimeParameters
