/**
 * \file ERF_InitRayleigh.cpp
 */
#include <ERF.H>
#include <ERF_PlaneAverage.H>

#include <algorithm>
#include <iomanip>
#include <numeric>

using namespace amrex;

/**
 * Initialization function for host and device vectors
 * used to store averaged quantities when calculating
 * the effects of Rayleigh Damping.
 *
 * @param lev Integer specifying the current level
 */
void
ERF::initRayleigh_at_level (const int& lev)
{
    const int khi = geom[0].Domain().bigEnd(2);
    solverChoice.dampingChoice.rayleigh_ztop = (solverChoice.terrain_type == TerrainType::None) ?  geom[0].ProbHi(2) : zlevels_stag[0][khi+1];

    // These have 4 components: ubar, vbar, wbar, thetabar
    h_rayleigh_ptrs[lev].resize(Rayleigh::nvars);
    d_rayleigh_ptrs[lev].resize(Rayleigh::nvars);

    const int zlen_rayleigh = geom[lev].Domain().length(2);

    // Allocate space for these 1D vectors
    for (int n = 0; n < Rayleigh::nvars; n++) {
        h_rayleigh_ptrs[lev][n].resize(zlen_rayleigh, 0.0_rt);
        d_rayleigh_ptrs[lev][n].resize(zlen_rayleigh, 0.0_rt);
    }

    h_sinesq_ptrs[lev].resize(zlen_rayleigh);
    d_sinesq_ptrs[lev].resize(zlen_rayleigh);

    h_sinesq_stag_ptrs[lev].resize(zlen_rayleigh+1);
    d_sinesq_stag_ptrs[lev].resize(zlen_rayleigh+1);

    Real ztop     = solverChoice.dampingChoice.rayleigh_ztop;
    Real zdamp    = solverChoice.dampingChoice.rayleigh_zdamp;

    for (int k = 0; k < zlen_rayleigh; k++) {
        Real z = myhalf * (zlevels_stag[lev][k] + zlevels_stag[lev][k+1]);
        if (z > (ztop - zdamp)) {
            Real zfrac = one - (ztop - z) / zdamp;
            Real s = std::sin(PIoTwo*zfrac);
            h_sinesq_ptrs[lev][k] = s*s;
        } else {
            h_sinesq_ptrs[lev][k] = zero;
        }
    }

    for (int k = 0; k < zlen_rayleigh+1; k++) {
        Real z = zlevels_stag[lev][k];
        if (z > (ztop - zdamp)) {
            Real zfrac = one - (ztop - z) / zdamp;
            Real s = std::sin(PIoTwo*zfrac);
            h_sinesq_stag_ptrs[lev][k] = s*s;
        } else {
            h_sinesq_stag_ptrs[lev][k] = zero;
        }
    }

    // Init the host vectors for the reference states
    prob->erf_init_rayleigh(h_rayleigh_ptrs[lev], geom[lev], z_phys_nd[lev],
                            solverChoice.dampingChoice.rayleigh_zdamp);

    if (solverChoice.dampingChoice.rayleigh_uv_reference ==
            RayleighUVReferenceType::InitialHorizontalMean &&
        !rayleigh_uv_reference_z.empty()) {
        applyStoredRayleighUVRefAtLevel(lev);
    }

    // Copy from host vectors to device vectors
    for (int n = 0; n < Rayleigh::nvars; n++) {
        Gpu::copy(Gpu::hostToDevice, h_rayleigh_ptrs[lev][n].begin(), h_rayleigh_ptrs[lev][n].end(),
                  d_rayleigh_ptrs[lev][n].begin());
    }
    Gpu::copy(Gpu::hostToDevice, h_sinesq_ptrs[lev].begin(), h_sinesq_ptrs[lev].end(), d_sinesq_ptrs[lev].begin());
    Gpu::copy(Gpu::hostToDevice, h_sinesq_stag_ptrs[lev].begin(), h_sinesq_stag_ptrs[lev].end(), d_sinesq_stag_ptrs[lev].begin());
}

namespace {

amrex::Real bounded_interp (const amrex::Vector<amrex::Real>& z,
                            const amrex::Vector<amrex::Real>& q,
                            amrex::Real height)
{
    AMREX_ALWAYS_ASSERT(z.size() == q.size() && !z.empty());
    if (height <= z.front()) return q.front();
    if (height >= z.back()) return q.back();
    auto upper = std::upper_bound(z.begin(), z.end(), height);
    const auto hi = static_cast<std::size_t>(upper - z.begin());
    const auto lo = hi - 1;
    const amrex::Real f = (height-z[lo])/(z[hi]-z[lo]);
    return (one-f)*q[lo] + f*q[hi];
}

} // namespace

void
ERF::applyStoredRayleighUVRefAtLevel (int lev)
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!rayleigh_uv_reference_z.empty(),
        "The initial_horizontal_mean Rayleigh reference has not been initialized");
    const int nz = geom[lev].Domain().length(2);
    for (int k = 0; k < nz; ++k) {
        const Real z = myhalf*(zlevels_stag[lev][k]+zlevels_stag[lev][k+1]);
        h_rayleigh_ptrs[lev][Rayleigh::ubar][k] = bounded_interp(
            rayleigh_uv_reference_z, rayleigh_uv_reference_u, z);
        h_rayleigh_ptrs[lev][Rayleigh::vbar][k] = bounded_interp(
            rayleigh_uv_reference_z, rayleigh_uv_reference_v, z);
    }
    Gpu::copy(Gpu::hostToDevice,
              h_rayleigh_ptrs[lev][Rayleigh::ubar].begin(),
              h_rayleigh_ptrs[lev][Rayleigh::ubar].end(),
              d_rayleigh_ptrs[lev][Rayleigh::ubar].begin());
    Gpu::copy(Gpu::hostToDevice,
              h_rayleigh_ptrs[lev][Rayleigh::vbar].begin(),
              h_rayleigh_ptrs[lev][Rayleigh::vbar].end(),
              d_rayleigh_ptrs[lev][Rayleigh::vbar].begin());
}

namespace {
void copy_rayleigh_uv_profile_to_device (
    const amrex::Vector<amrex::Real>& z, const amrex::Vector<amrex::Real>& u,
    const amrex::Vector<amrex::Real>& v, amrex::Gpu::DeviceVector<amrex::Real>& dz,
    amrex::Gpu::DeviceVector<amrex::Real>& du, amrex::Gpu::DeviceVector<amrex::Real>& dv)
{
    dz.resize(z.size()); du.resize(u.size()); dv.resize(v.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,z.begin(),z.end(),dz.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,u.begin(),u.end(),du.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice,v.begin(),v.end(),dv.begin());
}
}

void
ERF::setRayleighRefFromHorizontalMean ()
{
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(finest_level >= 0,
        "Rayleigh U/V averaging requires an initialized AMR hierarchy");

    // AverageDown has already placed the finest available data on level zero.
    // First center the staggered velocities and interpolate each terrain-following
    // column to a common set of absolute physical elevations.
    // Store area-weighted U, area-weighted V, and area.  PlaneAverage performs
    // the MPI reduction; dividing the reduced numerators by the reduced area
    // preserves the physical horizontal mean when map factors are non-unit.
    MultiFab uv_on_height(grids[0], dmap[0], 3, 0);
    const auto& u = vars_new[0][Vars::xvel];
    const auto& v = vars_new[0][Vars::yvel];
    const auto& znd = *z_phys_nd[0];
    const Box domain = geom[0].Domain();
    const int klo = domain.smallEnd(2);
    const int khi = domain.bigEnd(2);
    Gpu::DeviceVector<Real> target_z_d(static_cast<std::size_t>(khi-klo+1));
    Vector<Real> target_z_h(static_cast<std::size_t>(khi-klo+1));
    for (int k = klo; k <= khi; ++k) {
        target_z_h[k-klo] = myhalf*(zlevels_stag[0][k-klo]+zlevels_stag[0][k-klo+1]);
    }
    Gpu::copy(Gpu::hostToDevice, target_z_h.begin(), target_z_h.end(), target_z_d.begin());
    const Real* target_z = target_z_d.data();

    for (MFIter mfi(uv_on_height, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const auto out = uv_on_height.array(mfi);
        const auto ua = u.const_array(mfi);
        const auto va = v.const_array(mfi);
        const auto za = znd.const_array(mfi);
        const auto mfx = mapfac[0][MapFacType::m_x]->const_array(mfi);
        const auto mfy = mapfac[0][MapFacType::m_y]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            const Real zt = target_z[k-klo];
            int ka = klo;
            for (int kk = klo; kk < khi; ++kk) {
                const Real zhi = 0.125_rt*(za(i,j,kk+1)+za(i+1,j,kk+1)
                    +za(i,j+1,kk+1)+za(i+1,j+1,kk+1)
                    +za(i,j,kk+2)+za(i+1,j,kk+2)
                    +za(i,j+1,kk+2)+za(i+1,j+1,kk+2));
                if (zt <= zhi) { ka = kk; break; }
                ka = kk+1;
            }
            const int kb = amrex::min(ka+1, khi);
            const Real za0 = 0.125_rt*(za(i,j,ka)+za(i+1,j,ka)+za(i,j+1,ka)+za(i+1,j+1,ka)
                +za(i,j,ka+1)+za(i+1,j,ka+1)+za(i,j+1,ka+1)+za(i+1,j+1,ka+1));
            const Real zb0 = 0.125_rt*(za(i,j,kb)+za(i+1,j,kb)+za(i,j+1,kb)+za(i+1,j+1,kb)
                +za(i,j,kb+1)+za(i+1,j,kb+1)+za(i,j+1,kb+1)+za(i+1,j+1,kb+1));
            const Real f = (kb == ka || zb0 <= za0) ? Real(0.0)
                : amrex::max(Real(0.0), amrex::min(Real(1.0), (zt-za0)/(zb0-za0)));
            const Real u0 = myhalf*(ua(i,j,ka)+ua(i+1,j,ka));
            const Real u1 = myhalf*(ua(i,j,kb)+ua(i+1,j,kb));
            const Real v0 = myhalf*(va(i,j,ka)+va(i,j+1,ka));
            const Real v1 = myhalf*(va(i,j,kb)+va(i,j+1,kb));
            const Real area_weight = Real(1.0)/(mfx(i,j,0)*mfy(i,j,0));
            out(i,j,k,0) = ((Real(1.0)-f)*u0 + f*u1)*area_weight;
            out(i,j,k,1) = ((Real(1.0)-f)*v0 + f*v1)*area_weight;
            out(i,j,k,2) = area_weight;
        });
    }

    // Retain a vertical line while averaging each horizontal x-y plane.
    PlaneAverage avg(&uv_on_height, geom[0], 2, IntVect(0));
    avg();
    const auto nheight = static_cast<std::size_t>(avg.ncell_line());
    Gpu::HostVector<Real> umean(nheight), vmean(nheight), area_mean(nheight);
    avg.line_average(0, umean);
    avg.line_average(1, vmean);
    avg.line_average(2, area_mean);
    for (std::size_t n = 0; n < umean.size(); ++n) {
        AMREX_ALWAYS_ASSERT(area_mean[n] > zero);
        umean[n] /= area_mean[n];
        vmean[n] /= area_mean[n];
    }
    rayleigh_uv_reference_z.assign(target_z_h.begin(), target_z_h.end());
    rayleigh_uv_reference_u.assign(umean.begin(), umean.end());
    rayleigh_uv_reference_v.assign(vmean.begin(), vmean.end());
    AMREX_ALWAYS_ASSERT(rayleigh_uv_reference_z.size() == rayleigh_uv_reference_u.size());

    for (int lev = 0; lev <= finest_level; ++lev) applyStoredRayleighUVRefAtLevel(lev);
    copy_rayleigh_uv_profile_to_device(rayleigh_uv_reference_z,rayleigh_uv_reference_u,
        rayleigh_uv_reference_v,d_rayleigh_uv_reference_z,d_rayleigh_uv_reference_u,
        d_rayleigh_uv_reference_v);

    Real checksum = zero;
    for (std::size_t n = 0; n < rayleigh_uv_reference_z.size(); ++n) {
        checksum += (n+1)*(rayleigh_uv_reference_u[n] + 3.0_rt*rayleigh_uv_reference_v[n]);
    }
    Print() << std::setprecision(17)
            << "RayleighUVReference v1: n=" << rayleigh_uv_reference_z.size()
            << " height_range=[" << rayleigh_uv_reference_z.front() << ","
            << rayleigh_uv_reference_z.back() << "] checksum=" << checksum << "\n";
}

/**
 * Sets the Rayleigh Damping averaged quantities from an
 * externally supplied input sounding data file.
 *
 * @param[in] restarting Boolean parameter that indicates whether
                         we are currently restarting from a checkpoint file.
 */
void
ERF::setRayleighRefFromSounding (bool restarting)
{
    // If we are restarting then we haven't read the input_sounding file yet
    //    so we need to read it here
    // TODO: should we store this information in the checkpoint file instead?
    bool is_moist = (solverChoice.moisture_type != MoistureType::None);
    if (restarting) {
        input_sounding_data.resize_arrays();
        for (int n = 0; n < input_sounding_data.n_sounding_files; n++) {
            input_sounding_data.read_from_file(geom[0], zlevels_stag[0], n, is_moist);
        }
    }

    const Real* z_inp_sound     = input_sounding_data.z_inp_sound[0].dataPtr();
    const Real* U_inp_sound     = input_sounding_data.U_inp_sound[0].dataPtr();
    const Real* V_inp_sound     = input_sounding_data.V_inp_sound[0].dataPtr();
    const Real* theta_inp_sound = input_sounding_data.theta_inp_sound[0].dataPtr();
    const int   inp_sound_size  = input_sounding_data.size(0);

    int refine_fac{1};
    for (int lev = 0; lev <= finest_level; lev++)
    {
        const int klo = geom[lev].Domain().smallEnd(2);
        const int khi = geom[lev].Domain().bigEnd(2);
        const int Nz = khi - klo + 1;

        Vector<Real> zcc(Nz);
        Vector<Real> zlevels_sub(zlevels_stag[0].begin()+klo/refine_fac,
                                 zlevels_stag[0].begin()+khi/refine_fac+2);
        expand_and_interpolate_1d(zcc, zlevels_sub, refine_fac, true);
#if 0
        amrex::AllPrint() << "lev="<<lev<<" : (refine_fac="<<refine_fac<<",klo="<<klo<<",khi="<<khi<<") ";
        for (int k = 0; k < zlevels_sub.size(); k++) { amrex::AllPrint() << zlevels_sub[k] << " "; }
        amrex::AllPrint() << " --> ";
        for (int k = 0; k < Nz; k++) { amrex::AllPrint() << zcc[k] << " "; }
        amrex::AllPrint() << std::endl;
#endif

        for (int k = 0; k < Nz; k++)
        {
            h_rayleigh_ptrs[lev][Rayleigh::ubar][k]     = interpolate_1d(z_inp_sound, U_inp_sound, zcc[k], inp_sound_size);
            h_rayleigh_ptrs[lev][Rayleigh::vbar][k]     = interpolate_1d(z_inp_sound, V_inp_sound, zcc[k], inp_sound_size);
            h_rayleigh_ptrs[lev][Rayleigh::wbar][k]     = zero;
            h_rayleigh_ptrs[lev][Rayleigh::thetabar][k] = interpolate_1d(z_inp_sound, theta_inp_sound, zcc[k], inp_sound_size);
        }

        // Copy from host version to device version
        Gpu::copy(Gpu::hostToDevice, h_rayleigh_ptrs[lev][Rayleigh::ubar].begin(), h_rayleigh_ptrs[lev][Rayleigh::ubar].end(),
                         d_rayleigh_ptrs[lev][Rayleigh::ubar].begin());
        Gpu::copy(Gpu::hostToDevice, h_rayleigh_ptrs[lev][Rayleigh::vbar].begin(), h_rayleigh_ptrs[lev][Rayleigh::vbar].end(),
                         d_rayleigh_ptrs[lev][Rayleigh::vbar].begin());
        Gpu::copy(Gpu::hostToDevice, h_rayleigh_ptrs[lev][Rayleigh::wbar].begin(), h_rayleigh_ptrs[lev][Rayleigh::wbar].end(),
                         d_rayleigh_ptrs[lev][Rayleigh::wbar].begin());
        Gpu::copy(Gpu::hostToDevice, h_rayleigh_ptrs[lev][Rayleigh::thetabar].begin(), h_rayleigh_ptrs[lev][Rayleigh::thetabar].end(),
                         d_rayleigh_ptrs[lev][Rayleigh::thetabar].begin());

        if (lev < finest_level) {
            refine_fac *= ref_ratio[lev][2];
        }
    }
}
