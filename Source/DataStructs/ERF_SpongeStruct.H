#ifndef ERF_SPONGE_STRUCT_H_
#define ERF_SPONGE_STRUCT_H_

#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>
#include <AMReX_Array4.H>
#include <AMReX_Box.H>

#include <ERF_AdvectionDamping.H>
#include <ERF_IndexDefines.H>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>

/**
 * @brief Sponge damping model used near selected domain boundaries.
 */
AMREX_ENUM(SpongeType,
    None, Standard, Input_Sponge
);

enum struct LateralSpongeTarget : int {
    XloBoundaryPlane,
    RayleighReference,
    Constant,
    ProfileFile
};

struct LateralSpongeFaceChoice {
    bool enabled{false};
    bool damp_u{false};
    bool damp_v{false};
    bool damp_w{false};
    bool has_vertical_gate{false};
    bool is_low{true};
    amrex::Real interior_edge{0.0};
    amrex::Real strength{0.0};
    amrex::Real z_gate_start{0.0};
    amrex::Real z_gate_end{0.0};
    amrex::Real constant_u{0.0};
    amrex::Real constant_v{0.0};
    amrex::Real constant_w{0.0};
    LateralSpongeTarget target{LateralSpongeTarget::XloBoundaryPlane};
    std::string profile_file;
    amrex::Vector<amrex::Real> profile_z_h, profile_u_h, profile_v_h, profile_w_h;
    amrex::Gpu::DeviceVector<amrex::Real> profile_z_d, profile_u_d, profile_v_d, profile_w_d;
};

struct LateralSpongeKernelChoice {
    bool enabled, damp_u, damp_v, damp_w, has_vertical_gate, is_low;
    amrex::Real interior_edge, strength, z_gate_start, z_gate_end;
    amrex::Real constant_u, constant_v, constant_w;
    LateralSpongeTarget target;
};

inline LateralSpongeKernelChoice
kernel_choice (const LateralSpongeFaceChoice& f)
{
    return {f.enabled, f.damp_u, f.damp_v, f.damp_w, f.has_vertical_gate, f.is_low,
            f.interior_edge, f.strength, f.z_gate_start, f.z_gate_end,
            f.constant_u, f.constant_v, f.constant_w, f.target};
}

namespace erf_lateral_sponge
{
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real vertical_gate (amrex::Real z,
                           const LateralSpongeKernelChoice& face) noexcept
{
    if (!face.has_vertical_gate) return 1.0;
    return erf_advection_damping::smooth_step(
        (z-face.z_gate_start)/(face.z_gate_end-face.z_gate_start));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real horizontal_ramp (amrex::Real x, amrex::Real prob_lo,
                             amrex::Real prob_hi,
                             const LateralSpongeKernelChoice& face) noexcept
{
    constexpr amrex::Real half_pi = 1.57079632679489661923;
    amrex::Real q = 0.0;
    if (face.is_low) {
        if (x <= prob_lo) return 1.0;
        if (x >= face.interior_edge) return 0.0;
        q = (face.interior_edge-x)/(face.interior_edge-prob_lo);
    } else {
        if (x >= prob_hi) return 1.0;
        if (x <= face.interior_edge) return 0.0;
        q = (x-face.interior_edge)/(prob_hi-face.interior_edge);
    }
    const amrex::Real s = std::sin(half_pi*q);
    return s*s;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real coefficient (amrex::Real x, amrex::Real z,
                         amrex::Real prob_lo, amrex::Real prob_hi,
                         const LateralSpongeKernelChoice& face) noexcept
{
    if (!face.enabled) return 0.0;
    return face.strength * horizontal_ramp(x, prob_lo, prob_hi, face)
                         * vertical_gate(z, face);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real boundary_height (const amrex::Array4<const amrex::Real>& z_nd,
                             const amrex::Box& z_box,
                             const amrex::Box& value_box,
                             int component, int j, int k) noexcept
{
    const int iz = z_box.smallEnd(0);
    const int jz = z_box.smallEnd(1) + j - value_box.smallEnd(1);
    const int kz = z_box.smallEnd(2) + k - value_box.smallEnd(2);
    const int jp1 = amrex::min(jz+1,z_box.bigEnd(1));
    const int kp1 = amrex::min(kz+1,z_box.bigEnd(2));
    if (component == 1) {
        return 0.5*(z_nd(iz,jz,kz)+z_nd(iz,jz,kp1));
    }
    if (component == 2) {
        return 0.5*(z_nd(iz,jz,kz)+z_nd(iz,jp1,kz));
    }
    return 0.25*(z_nd(iz,jz,kz)+z_nd(iz,jp1,kz)
                +z_nd(iz,jz,kp1)+z_nd(iz,jp1,kp1));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real sample_boundary_column (
    const amrex::Array4<const amrex::Real>& values,
    const amrex::Box& value_box,
    const amrex::Array4<const amrex::Real>& z_nd,
    const amrex::Box& z_box,
    int component, int j, amrex::Real z) noexcept
{
    const int i = value_box.smallEnd(0);
    const int n = BCVars::xvel_bc+component;
    int lo = value_box.smallEnd(2);
    int hi = value_box.bigEnd(2);
    const amrex::Real zlo = boundary_height(z_nd,z_box,value_box,component,j,lo);
    if (z <= zlo) return values(i,j,lo,n);
    const amrex::Real zhi = boundary_height(z_nd,z_box,value_box,component,j,hi);
    if (z >= zhi) return values(i,j,hi,n);

    while (hi-lo > 1) {
        const int mid = (lo+hi)/2;
        const amrex::Real zm = boundary_height(z_nd,z_box,value_box,component,j,mid);
        if (z < zm) hi = mid;
        else        lo = mid;
    }
    const amrex::Real za = boundary_height(z_nd,z_box,value_box,component,j,lo);
    const amrex::Real zb = boundary_height(z_nd,z_box,value_box,component,j,hi);
    const amrex::Real f = zb > za ? (z-za)/(zb-za) : 0.0;
    return (1.0-f)*values(i,j,lo,n)+f*values(i,j,hi,n);
}
} // namespace erf_lateral_sponge

/**
 * Container holding the sponge-related choices
 */

struct SpongeChoice {
  public:
    /**
     * @brief Read sponge-layer options from the input parameter database.
     * @param pp_prefix ParmParse prefix for the ERF input namespace.
     */
    void init_params (std::string pp_prefix)
    {
        amrex::ParmParse pp(pp_prefix);

        init_lateral_face(pp_prefix + ".sponge.xlo", true, xlo);
        init_lateral_face(pp_prefix + ".sponge.xhi", false, xhi);

        const bool new_lateral = xlo.enabled || xhi.enabled;
        const bool legacy_explicit =
            pp.contains("sponge_type") || pp.contains("sponge_strength") ||
            pp.contains("use_xlo_sponge_damping") ||
            pp.contains("use_xhi_sponge_damping") ||
            pp.contains("use_ylo_sponge_damping") ||
            pp.contains("use_yhi_sponge_damping") ||
            pp.contains("use_zlo_sponge_damping") ||
            pp.contains("use_zhi_sponge_damping") ||
            pp.contains("xlo_sponge_end") || pp.contains("xhi_sponge_start") ||
            pp.contains("ylo_sponge_end") || pp.contains("yhi_sponge_start") ||
            pp.contains("zlo_sponge_end") || pp.contains("zhi_sponge_start") ||
            pp.contains("sponge_density") || pp.contains("sponge_rhotheta") ||
            pp.contains("sponge_rhomoist") || pp.contains("sponge_x_velocity") ||
            pp.contains("sponge_y_velocity") || pp.contains("sponge_z_velocity");
        if (new_lateral && legacy_explicit) {
            amrex::Error("Do not mix erf.sponge.{xlo,xhi} blocks with legacy erf.sponge_* inputs");
        }

        if (new_lateral) {
            sponge_type = SpongeType::None;
            return;
        }

        // The default type is SpongeType::Standard
        // Here we can overwrite the default with None or Input_Sponge
        pp.query_enum_case_insensitive("sponge_type",sponge_type);

        if (sponge_type == SpongeType::None) return;

        pp.queryAdd("sponge_strength" , sponge_strength);

        // If sponge_strength == 0 then we set sponge_type to None
        if (std::abs(sponge_strength) == zero)
        {
            sponge_type = SpongeType::None;
        }
        else
        {
            pp.queryAdd("use_xlo_sponge_damping", use_xlo_sponge_damping);
            pp.queryAdd("use_xhi_sponge_damping", use_xhi_sponge_damping);
            pp.queryAdd("use_ylo_sponge_damping", use_ylo_sponge_damping);
            pp.queryAdd("use_yhi_sponge_damping", use_yhi_sponge_damping);
            pp.queryAdd("use_zlo_sponge_damping", use_zlo_sponge_damping);
            pp.queryAdd("use_zhi_sponge_damping", use_zhi_sponge_damping);

            if (use_xlo_sponge_damping) {
                pp.get("xlo_sponge_end"  , xlo_sponge_end);
            }
            if (use_xhi_sponge_damping) {
                pp.get("xhi_sponge_start"  , xhi_sponge_start);
            }
            if (use_ylo_sponge_damping) {
                pp.get("ylo_sponge_end"  , ylo_sponge_end);
            }
            if (use_yhi_sponge_damping) {
                pp.get("yhi_sponge_start"  , yhi_sponge_start);
            }
            if (use_zlo_sponge_damping) {
                pp.get("zlo_sponge_end"  , zlo_sponge_end);
            }
            if (use_zhi_sponge_damping) {
                pp.get("zhi_sponge_start"  , zhi_sponge_start);
            }

            pp.queryAdd("sponge_density"    , sponge_density);
            pp.queryAdd("sponge_rhotheta"   , sponge_rhotheta);
            pp.queryAdd("sponge_rhomoist"   , sponge_rhomoist);
            pp.queryAdd("sponge_x_velocity" , sponge_x_velocity);
            pp.queryAdd("sponge_y_velocity" , sponge_y_velocity);
            pp.queryAdd("sponge_z_velocity" , sponge_z_velocity);
        }
    }

    static void init_lateral_face (const std::string& prefix, bool is_low,
                                   LateralSpongeFaceChoice& face)
    {
        amrex::ParmParse pp(prefix);
        pp.query("enabled", face.enabled);
        face.is_low = is_low;
        if (!face.enabled) return;

        if (is_low) pp.get("end", face.interior_edge);
        else        pp.get("start", face.interior_edge);
        pp.get("strength", face.strength);
        if (!(std::isfinite(face.interior_edge) && std::isfinite(face.strength)) ||
            !(face.strength > 0.0)) {
            amrex::Error(prefix + " requires finite coordinates and positive strength");
        }

        amrex::Vector<std::string> components;
        pp.getarr("components", components);
        for (auto component : components) {
            std::transform(component.begin(), component.end(), component.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (component == "u") face.damp_u = true;
            else if (component == "v") face.damp_v = true;
            else if (component == "w") face.damp_w = true;
            else amrex::Error(prefix + ".components accepts only U, V, and W");
        }
        if (!(face.damp_u || face.damp_v || face.damp_w)) {
            amrex::Error(prefix + ".components must select at least one momentum component");
        }

        std::string target = "xlo_boundary_plane";
        pp.query("target", target);
        std::transform(target.begin(), target.end(), target.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (target == "xlo_boundary_plane") face.target = LateralSpongeTarget::XloBoundaryPlane;
        else if (target == "rayleigh_reference") face.target = LateralSpongeTarget::RayleighReference;
        else if (target == "constant") face.target = LateralSpongeTarget::Constant;
        else if (target == "profile_file") face.target = LateralSpongeTarget::ProfileFile;
        else amrex::Error(prefix + ".target is not recognized");

        if (face.target == LateralSpongeTarget::Constant) {
            pp.query("target_u", face.constant_u);
            pp.query("target_v", face.constant_v);
            pp.query("target_w", face.constant_w);
        } else if (face.target == LateralSpongeTarget::ProfileFile) {
            pp.get("profile_file", face.profile_file);
            load_profile(prefix, face);
        }

        const bool have_gate_start = pp.contains("z_gate_start");
        const bool have_gate_end = pp.contains("z_gate_end");
        if (have_gate_start != have_gate_end) {
            amrex::Error(prefix + " must specify both z_gate_start and z_gate_end");
        }
        face.has_vertical_gate = have_gate_start;
        if (face.has_vertical_gate) {
            pp.get("z_gate_start", face.z_gate_start);
            pp.get("z_gate_end", face.z_gate_end);
            if (!(std::isfinite(face.z_gate_start) && std::isfinite(face.z_gate_end)) ||
                !(face.z_gate_start < face.z_gate_end)) {
                amrex::Error(prefix + ".z_gate_start must be below z_gate_end");
            }
        }
    }

    static void load_profile (const std::string& prefix, LateralSpongeFaceChoice& face)
    {
        std::ifstream input(face.profile_file);
        if (!input.good()) amrex::Error(prefix + " cannot open profile_file " + face.profile_file);
        std::string line;
        while (std::getline(input,line)) {
            const auto first = line.find_first_not_of(" \t");
            if (first == std::string::npos || line[first] == '#') continue;
            std::istringstream row(line);
            amrex::Real z,u,v,w;
            if (!(row >> z >> u >> v >> w)) {
                amrex::Error(prefix + ".profile_file rows must contain z U V W");
            }
            if (!face.profile_z_h.empty() && z <= face.profile_z_h.back()) {
                amrex::Error(prefix + ".profile_file heights must increase strictly");
            }
            face.profile_z_h.push_back(z); face.profile_u_h.push_back(u);
            face.profile_v_h.push_back(v); face.profile_w_h.push_back(w);
        }
        if (face.profile_z_h.size() < 2) {
            amrex::Error(prefix + ".profile_file requires at least two data rows");
        }
        face.profile_z_d.resize(face.profile_z_h.size());
        face.profile_u_d.resize(face.profile_u_h.size());
        face.profile_v_d.resize(face.profile_v_h.size());
        face.profile_w_d.resize(face.profile_w_h.size());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,face.profile_z_h.begin(),face.profile_z_h.end(),face.profile_z_d.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,face.profile_u_h.begin(),face.profile_u_h.end(),face.profile_u_d.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,face.profile_v_h.begin(),face.profile_v_h.end(),face.profile_v_d.begin());
        amrex::Gpu::copy(amrex::Gpu::hostToDevice,face.profile_w_h.begin(),face.profile_w_h.end(),face.profile_w_d.begin());
    }

    /**
     * @brief Print the configured sponge-layer options.
     */
    void display ()
    {
        amrex::Print() << "Sponge choices: " << std::endl;
        auto print_face = [](const char* name, const LateralSpongeFaceChoice& f) {
            if (!f.enabled) return;
            const char* target = f.target == LateralSpongeTarget::XloBoundaryPlane ? "xlo_boundary_plane" :
                                 f.target == LateralSpongeTarget::RayleighReference ? "rayleigh_reference" :
                                 f.target == LateralSpongeTarget::Constant ? "constant" : "profile_file";
            amrex::Print() << "  " << name << " support edge=" << f.interior_edge
                           << " strength=" << f.strength << " 1/s components="
                           << (f.damp_u ? "U" : "") << (f.damp_v ? "V" : "")
                           << (f.damp_w ? "W" : "") << " target=" << target;
            if (f.has_vertical_gate) {
                amrex::Print() << " gate_z=[" << f.z_gate_start << "," << f.z_gate_end << "]";
            } else {
                amrex::Print() << " gate_z=full-height";
            }
            amrex::Print() << std::endl;
        };
        print_face("xlo",xlo);
        print_face("xhi",xhi);
    }

    bool    use_xlo_sponge_damping     = false;
    bool    use_xhi_sponge_damping     = false;
    bool    use_ylo_sponge_damping     = false;
    bool    use_yhi_sponge_damping     = false;
    bool    use_zlo_sponge_damping     = false;
    bool    use_zhi_sponge_damping     = false;

    amrex::Real sponge_strength = 0.0;

    inline static
    SpongeType sponge_type = SpongeType::Standard;

    LateralSpongeFaceChoice xlo;
    LateralSpongeFaceChoice xhi;

    // Read only for the sides that are switched on; the defaults keep the others finite
    amrex::Real xlo_sponge_end = amrex::Real(0.0), xhi_sponge_start = amrex::Real(0.0);
    amrex::Real ylo_sponge_end = amrex::Real(0.0), yhi_sponge_start = amrex::Real(0.0);
    amrex::Real zlo_sponge_end = amrex::Real(0.0), zhi_sponge_start = amrex::Real(0.0);
    amrex::Real sponge_density = -one;
    amrex::Real sponge_rhotheta = -one;
    amrex::Real sponge_rhomoist = -one;
    amrex::Real sponge_x_velocity = zero;
    amrex::Real sponge_y_velocity = zero;
    amrex::Real sponge_z_velocity = zero;
};

/**
 * @var SpongeChoice::use_xlo_sponge_damping
 * @brief Whether sponge damping is applied at the low-x boundary.
 * @var SpongeChoice::use_xhi_sponge_damping
 * @brief Whether sponge damping is applied at the high-x boundary.
 * @var SpongeChoice::use_ylo_sponge_damping
 * @brief Whether sponge damping is applied at the low-y boundary.
 * @var SpongeChoice::use_yhi_sponge_damping
 * @brief Whether sponge damping is applied at the high-y boundary.
 * @var SpongeChoice::use_zlo_sponge_damping
 * @brief Whether sponge damping is applied at the low-z boundary.
 * @var SpongeChoice::use_zhi_sponge_damping
 * @brief Whether sponge damping is applied at the high-z boundary.
 * @var SpongeChoice::sponge_strength
 * @brief Sponge damping strength.
 * @var SpongeChoice::sponge_type
 * @brief Selected sponge damping model.
 * @var SpongeChoice::xlo_sponge_end
 * @brief Physical end location of the low-x sponge layer.
 * @var SpongeChoice::xhi_sponge_start
 * @brief Physical start location of the high-x sponge layer.
 * @var SpongeChoice::ylo_sponge_end
 * @brief Physical end location of the low-y sponge layer.
 * @var SpongeChoice::yhi_sponge_start
 * @brief Physical start location of the high-y sponge layer.
 * @var SpongeChoice::zlo_sponge_end
 * @brief Physical end location of the low-z sponge layer.
 * @var SpongeChoice::zhi_sponge_start
 * @brief Physical start location of the high-z sponge layer.
 * @var SpongeChoice::sponge_density
 * @brief Target density used by sponge damping.
 * @var SpongeChoice::sponge_rhotheta
 * @brief Target rho-theta used by sponge damping.
 * @var SpongeChoice::sponge_rhomoist
 * @brief Target moist density variable used by sponge damping.
 * @var SpongeChoice::sponge_x_velocity
 * @brief Target x velocity used by sponge damping.
 * @var SpongeChoice::sponge_y_velocity
 * @brief Target y velocity used by sponge damping.
 * @var SpongeChoice::sponge_z_velocity
 * @brief Target vertical velocity used by sponge damping.
 */
#endif
