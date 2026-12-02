#ifndef ERF_ADVECTION_DAMPING_H_
#define ERF_ADVECTION_DAMPING_H_

#include <AMReX_Gpu.H>
#include <AMReX_Math.H>
#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>

#include <cmath>
#include <string>

struct AdvectionDampingChoice
{
    void init_params (const std::string& pp_prefix)
    {
        amrex::ParmParse pp(pp_prefix + ".advection_damping");
        pp.query("enabled", enabled);
        if (!enabled) return;

        pp.get("x_start", x_start);
        pp.get("x_end", x_end);
        pp.get("x_start_width", x_start_width);
        pp.get("x_end_width", x_end_width);
        pp.get("z_start", z_start);
        pp.get("z_end", z_end);

        if (!(std::isfinite(x_start) && std::isfinite(x_end) &&
              std::isfinite(x_start_width) && std::isfinite(x_end_width) &&
              std::isfinite(z_start) && std::isfinite(z_end))) {
            amrex::Error("erf.advection_damping inputs must be finite");
        }
        if (!(x_start_width > 0.0 && x_end_width > 0.0)) {
            amrex::Error("erf.advection_damping transition widths must be positive");
        }
        if (!(x_start < x_end && x_start + x_start_width <= x_end - x_end_width)) {
            amrex::Error("erf.advection_damping support must contain a nonnegative flat buffer");
        }
        if (!(z_start < z_end)) {
            amrex::Error("erf.advection_damping.z_start must be below z_end");
        }
    }

    bool enabled{false};
    amrex::Real x_start{0.0};
    amrex::Real x_end{0.0};
    amrex::Real x_start_width{0.0};
    amrex::Real x_end_width{0.0};
    amrex::Real z_start{0.0};
    amrex::Real z_end{0.0};
};

namespace erf_advection_damping
{

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real smooth_step (amrex::Real s) noexcept
{
    if (s <= 0.0) return 0.0;
    if (s >= 1.0) return 1.0;
    return 1.0 / (1.0 + std::exp(1.0/(s-1.0) + 1.0/s));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real horizontal_mask (amrex::Real x,
                             const AdvectionDampingChoice& choice) noexcept
{
    if (!choice.enabled) return 0.0;
    const amrex::Real rise = smooth_step((x-choice.x_start)/choice.x_start_width);
    const amrex::Real fall = smooth_step((x-choice.x_end)/choice.x_end_width + 1.0);
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0), rise-fall));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vertical_gate (amrex::Real z,
                           const AdvectionDampingChoice& choice) noexcept
{
    if (!choice.enabled) return 0.0;
    return smooth_step((z-choice.z_start)/(choice.z_end-choice.z_start));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real factor (amrex::Real x, amrex::Real z,
                    const AdvectionDampingChoice& choice) noexcept
{
    if (!choice.enabled) return 1.0;
    return amrex::max(amrex::Real(0.0), amrex::min(amrex::Real(1.0),
        1.0-horizontal_mask(x, choice)*vertical_gate(z, choice)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real damped_vertical_momentum_divergence (amrex::Real x_div,
                                                  amrex::Real y_div,
                                                  amrex::Real z_div,
                                                  amrex::Real d) noexcept
{
    return d*x_div + y_div + z_div;
}

// ERF stores minus the total divergence in the RHS.  This correction changes
// only x_div while preserving the disabled path's original operation ordering.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real correct_vertical_momentum_rhs (amrex::Real original_rhs,
                                            amrex::Real x_div,
                                            amrex::Real d) noexcept
{
    return original_rhs + (1.0-d)*x_div;
}

} // namespace erf_advection_damping

#endif
