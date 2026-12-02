#ifndef ERF_DAMPING_STRUCT_H_
#define ERF_DAMPING_STRUCT_H_

#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>

/**
 * @brief Time integration treatment used for Rayleigh damping.
 */
enum struct RayleighDampingType {
    None, SlowExplicit, FastExplicit, FastImplicit
};

enum struct RayleighUVReferenceType {
    Legacy, InitialHorizontalMean
};

namespace erf_rayleigh
{
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real interpolate_profile (const amrex::Real* heights,
                                 const amrex::Real* values,
                                 int count,
                                 amrex::Real z) noexcept
{
    if (count <= 0) return amrex::Real(0.0);
    if (z <= heights[0]) return values[0];
    if (z >= heights[count-1]) return values[count-1];
    int hi = 1;
    while (hi < count-1 && z > heights[hi]) ++hi;
    const amrex::Real f = (z-heights[hi-1])/(heights[hi]-heights[hi-1]);
    return (amrex::Real(1.0)-f)*values[hi-1] + f*values[hi];
}
}

/**
 * Container holding damping-related choices
 */

struct DampingChoice {
  public:
    /**
     * @brief Read damping options from the input parameter database.
     * @param pp_prefix ParmParse prefix for the ERF input namespace.
     */
    void init_params (std::string pp_prefix)
    {
        amrex::ParmParse pp(pp_prefix);

        static std::string rayleigh_type_string = "SlowExplicit";
        pp.queryAdd("rayleigh_damping_type",rayleigh_type_string);

        if (!rayleigh_type_string.compare("SlowExplicit")) {
            rayleigh_damping_type = RayleighDampingType::SlowExplicit;
        } else if (!rayleigh_type_string.compare("FastExplicit")) {
            rayleigh_damping_type = RayleighDampingType::FastExplicit;
        } else if (!rayleigh_type_string.compare("FastImplicit")) {
            rayleigh_damping_type = RayleighDampingType::FastImplicit;
        } else {
            amrex::Error("Don't know this rayleigh_damping_type");
        }

        // Include Rayleigh damping (separate flags for each variable)
        pp.queryAdd("rayleigh_damp_U", rayleigh_damp_U);
        pp.queryAdd("rayleigh_damp_V", rayleigh_damp_V);
        pp.queryAdd("rayleigh_damp_W", rayleigh_damp_W);
        pp.queryAdd("rayleigh_damp_T", rayleigh_damp_T);
        pp.queryAdd("rayleigh_dampcoef", rayleigh_dampcoef);
        pp.queryAdd("rayleigh_zdamp", rayleigh_zdamp);

        std::string uv_reference = "legacy";
        pp.query("rayleigh_uv_reference", uv_reference);
        if (uv_reference == "legacy") {
            rayleigh_uv_reference = RayleighUVReferenceType::Legacy;
        } else if (uv_reference == "initial_horizontal_mean") {
            rayleigh_uv_reference = RayleighUVReferenceType::InitialHorizontalMean;
        } else {
            amrex::Error("erf.rayleigh_uv_reference must be legacy or initial_horizontal_mean");
        }

        if (pp.countval("rayleigh_damp_substep") > 0) {
            amrex::Abort("The input rayleigh_damp_substep is deprecated.  Set rayleigh_damping_type instead.");
        }

        // Include vertical-velocity damping to improve robustness
        pp.queryAdd("w_damping", w_damping);
        pp.queryAdd("w_damping_cfl", w_damping_cfl);
        pp.queryAdd("w_damping_const", w_damping_const);
        pp.queryAdd("w_damping_coeff", w_damping_coeff);

        if (w_damping && (w_damping_const < 0 && w_damping_coeff < 0)) {
            amrex::Abort("Need to specify vertical damping coefficient w_damping_const (like WRF) or w_damping_coeff (~ dz/dt**2)");
        }
    }

    /**
     * @brief Print the configured damping options.
     */
    void display ()
    {
        amrex::Print() << "Rayleigh damping            :";
        if (rayleigh_damp_U || rayleigh_damp_V || rayleigh_damp_W || rayleigh_damp_T) {
            if (rayleigh_damp_U) amrex::Print() << " U";
            if (rayleigh_damp_V) amrex::Print() << " V";
            if (rayleigh_damp_W) amrex::Print() << " W";
            if (rayleigh_damp_T) amrex::Print() << " T";
            amrex::Print() << " (coef=" << rayleigh_dampcoef << " 1/s,"
                           << " depth=" << rayleigh_zdamp << " m)"
                           << std::endl;
            amrex::Print() << "Rayleigh U/V reference      : "
                           << (rayleigh_uv_reference == RayleighUVReferenceType::Legacy
                               ? "legacy" : "initial_horizontal_mean (fixed/checkpointed)")
                           << std::endl;
        } else {
            amrex::Print() << " None" << std::endl;
        }

        amrex::Print() << "w damping                   : " << w_damping;
        if (w_damping_const > 0) {
            amrex::Print() << " (coeff = " << w_damping_const << ")" << std::endl;
        } else {
            amrex::Print() << " (coeff = " << w_damping_coeff << " * dz/dt**2)" << std::endl;
        }
    }

    bool        rayleigh_damp_U        = false;
    bool        rayleigh_damp_V        = false;
    bool        rayleigh_damp_W        = false;
    bool        rayleigh_damp_T        = false;
    amrex::Real rayleigh_dampcoef      = amrex::Real(0.2); // inverse time scale [1/s]
    amrex::Real rayleigh_zdamp         = amrex::Real(500.0); // damping layer depth [m]
    amrex::Real rayleigh_ztop;

    bool        w_damping              = false;
    amrex::Real w_damping_cfl          = one; // from WRF manual -- WRF source code has default
                                              //   w_crit_cfl=amrex::Real(1.2)
    amrex::Real w_damping_const        = -1;  // damping coefficient -- to used a constant value
                                              //   (WRF uses amrex::Real(0.3) m/s2), set to a positive value;
                                              //   otherwise, the damping coefficient will be
    amrex::Real w_damping_coeff        = -1;  //   grid-dependent: coeff * dz/dt**2

    // Molecular transport model
    RayleighDampingType rayleigh_damping_type = RayleighDampingType::SlowExplicit;
    RayleighUVReferenceType rayleigh_uv_reference = RayleighUVReferenceType::Legacy;
};

/**
 * @var DampingChoice::rayleigh_damp_U
 * @brief Whether Rayleigh damping is applied to x-momentum.
 * @var DampingChoice::rayleigh_damp_V
 * @brief Whether Rayleigh damping is applied to y-momentum.
 * @var DampingChoice::rayleigh_damp_W
 * @brief Whether Rayleigh damping is applied to vertical momentum.
 * @var DampingChoice::rayleigh_damp_T
 * @brief Whether Rayleigh damping is applied to potential temperature.
 * @var DampingChoice::rayleigh_dampcoef
 * @brief Rayleigh damping inverse time scale [1/s].
 * @var DampingChoice::rayleigh_zdamp
 * @brief Rayleigh damping layer depth [m].
 * @var DampingChoice::rayleigh_ztop
 * @brief Top of the Rayleigh damping layer [m].
 * @var DampingChoice::w_damping
 * @brief Whether vertical-velocity damping is enabled.
 * @var DampingChoice::w_damping_cfl
 * @brief CFL threshold used by vertical-velocity damping.
 * @var DampingChoice::w_damping_const
 * @brief Constant vertical damping coefficient.
 * @var DampingChoice::w_damping_coeff
 * @brief Grid-dependent vertical damping coefficient multiplier.
 * @var DampingChoice::rayleigh_damping_type
 * @brief Selected Rayleigh damping time-integration treatment.
 */
#endif
