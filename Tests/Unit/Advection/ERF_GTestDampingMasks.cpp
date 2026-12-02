#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_FArrayBox.H>

#include <ERF_Constants.H>
#include <ERF_AdvectionDamping.H>
#include <ERF_DampingStruct.H>
#include <ERF_SpongeStruct.H>

#include <gtest/gtest.h>

namespace {

TEST(DampingMasks, SmoothStepEndpointsMidpointAndBounds)
{
    using erf_advection_damping::smooth_step;
    EXPECT_DOUBLE_EQ(smooth_step(-1.0), 0.0);
    EXPECT_DOUBLE_EQ(smooth_step( 0.0), 0.0);
    EXPECT_DOUBLE_EQ(smooth_step( 0.5), 0.5);
    EXPECT_DOUBLE_EQ(smooth_step( 1.0), 1.0);
    EXPECT_DOUBLE_EQ(smooth_step( 2.0), 1.0);
    double previous = 0.0;
    for (int n = 0; n <= 100; ++n) {
        const double value = smooth_step(n/100.0);
        EXPECT_GE(value, previous);
        EXPECT_GE(value, 0.0);
        EXPECT_LE(value, 1.0);
        previous = value;
    }
}

TEST(DampingMasks, PublishedProductMaskHasExpectedSupport)
{
    AdvectionDampingChoice c;
    c.enabled = true;
    c.x_start = -1.0; c.x_start_width = 1.0;
    c.x_end = 4.0; c.x_end_width = 1.0;
    c.z_start = 100.0; c.z_end = 200.0;

    EXPECT_DOUBLE_EQ(erf_advection_damping::horizontal_mask(-1.0,c), 0.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::horizontal_mask( 0.0,c), 1.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::horizontal_mask( 3.0,c), 1.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::horizontal_mask( 4.0,c), 0.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::factor(1.0,100.0,c), 1.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::factor(1.0,150.0,c), 0.5);
    EXPECT_DOUBLE_EQ(erf_advection_damping::factor(1.0,200.0,c), 0.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::factor(5.0,200.0,c), 1.0);
}

TEST(DampingMasks, LateralSpongesAreMirroredAndVerticallyGated)
{
    LateralSpongeFaceChoice low, high;
    low.enabled = high.enabled = true;
    low.is_low = true; high.is_low = false;
    low.interior_edge = 2.0; high.interior_edge = 8.0;
    low.strength = high.strength = 0.05;
    low.has_vertical_gate = high.has_vertical_gate = true;
    low.z_gate_start = high.z_gate_start = 100.0;
    low.z_gate_end = high.z_gate_end = 200.0;
    const auto lo = kernel_choice(low);
    const auto hi = kernel_choice(high);

    EXPECT_DOUBLE_EQ(erf_lateral_sponge::coefficient(0.0,50.0,0.0,10.0,lo),0.0);
    EXPECT_DOUBLE_EQ(erf_lateral_sponge::coefficient(0.0,200.0,0.0,10.0,lo),0.05);
    EXPECT_DOUBLE_EQ(erf_lateral_sponge::coefficient(10.0,200.0,0.0,10.0,hi),0.05);
    EXPECT_NEAR(erf_lateral_sponge::coefficient(1.0,200.0,0.0,10.0,lo),0.025,1.e-14);
    EXPECT_NEAR(erf_lateral_sponge::coefficient(9.0,200.0,0.0,10.0,hi),0.025,1.e-14);
}

TEST(DampingMasks, SpongeComponentSelectionIsIndependent)
{
    LateralSpongeFaceChoice u_only, v_only, w_only;
    u_only.damp_u = true;
    v_only.damp_v = true;
    w_only.damp_w = true;
    const auto u = kernel_choice(u_only);
    const auto v = kernel_choice(v_only);
    const auto w = kernel_choice(w_only);
    EXPECT_TRUE(u.damp_u); EXPECT_FALSE(u.damp_v); EXPECT_FALSE(u.damp_w);
    EXPECT_FALSE(v.damp_u); EXPECT_TRUE(v.damp_v); EXPECT_FALSE(v.damp_w);
    EXPECT_FALSE(w.damp_u); EXPECT_FALSE(w.damp_v); EXPECT_TRUE(w.damp_w);
}

TEST(DampingMasks, RayleighPhysicalHeightInterpolationIsBounded)
{
    const amrex::Real z[] = {100.0, 200.0, 400.0};
    const amrex::Real u[] = {  1.0,   3.0,   7.0};
    EXPECT_DOUBLE_EQ(erf_rayleigh::interpolate_profile(z,u,3,0.0),1.0);
    EXPECT_DOUBLE_EQ(erf_rayleigh::interpolate_profile(z,u,3,150.0),2.0);
    EXPECT_DOUBLE_EQ(erf_rayleigh::interpolate_profile(z,u,3,300.0),5.0);
    EXPECT_DOUBLE_EQ(erf_rayleigh::interpolate_profile(z,u,3,500.0),7.0);
}

TEST(DampingMasks, BoundaryPlaneUsesPhysicalHeightAndComponentStaggering)
{
    const amrex::Box value_box(amrex::IntVect(0,0,0),amrex::IntVect(0,1,2));
    const amrex::Box z_box(amrex::IntVect(0,0,0),amrex::IntVect(0,2,3));
    amrex::FArrayBox values(value_box,BCVars::NumTypes);
    amrex::FArrayBox z_nodes(z_box,1);
    values.template setVal<amrex::RunOn::Host>(0.0);
    const auto q = values.array();
    const auto zn = z_nodes.array();
    const amrex::Real levels[] = {0.0,10.0,30.0,60.0};
    for (int j = z_box.smallEnd(1); j <= z_box.bigEnd(1); ++j) {
        for (int k = z_box.smallEnd(2); k <= z_box.bigEnd(2); ++k) {
            zn(0,j,k) = levels[k];
        }
    }
    for (int j = value_box.smallEnd(1); j <= value_box.bigEnd(1); ++j) {
        for (int k = value_box.smallEnd(2); k <= value_box.bigEnd(2); ++k) {
            const amrex::Real zcc = 0.5*(levels[k]+levels[k+1]);
            q(0,j,k,BCVars::xvel_bc) = 2.0*zcc;
            q(0,j,k,BCVars::yvel_bc) = 2.0*zcc;
            q(0,j,k,BCVars::zvel_bc) = 3.0*levels[k];
        }
    }
    const auto qc = values.const_array();
    const auto zc = z_nodes.const_array();
    EXPECT_DOUBLE_EQ(erf_lateral_sponge::sample_boundary_column(
        qc,value_box,zc,z_box,0,0,32.0),64.0);
    EXPECT_DOUBLE_EQ(erf_lateral_sponge::sample_boundary_column(
        qc,value_box,zc,z_box,1,1,32.0),64.0);
    EXPECT_DOUBLE_EQ(erf_lateral_sponge::sample_boundary_column(
        qc,value_box,zc,z_box,2,0,20.0),60.0);
}

TEST(DampingMasks, DeviceEvaluationMatchesHost)
{
    AdvectionDampingChoice c;
    c.enabled = true;
    c.x_start = -1.0; c.x_start_width = 1.0;
    c.x_end = 4.0; c.x_end_width = 1.0;
    c.z_start = 100.0; c.z_end = 200.0;
    amrex::Gpu::DeviceVector<amrex::Real> result(3);
    auto* values = result.data();
    amrex::ParallelFor(3, [=] AMREX_GPU_DEVICE (int n) noexcept {
        const amrex::Real x = n == 0 ? -1.0 : n == 1 ? 1.0 : 4.0;
        values[n] = erf_advection_damping::factor(x,150.0,c);
    });
    amrex::Gpu::HostVector<amrex::Real> host(3);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost,result.begin(),result.end(),host.begin());
    amrex::Gpu::streamSynchronize();
    EXPECT_DOUBLE_EQ(host[0],1.0);
    EXPECT_DOUBLE_EQ(host[1],0.5);
    EXPECT_DOUBLE_EQ(host[2],1.0);
}

TEST(DampingMasks, ManufacturedVerticalMomentumOperatorChangesOnlyX)
{
    constexpr double x = 2.0, y = 3.0, z = 5.0;
    EXPECT_DOUBLE_EQ(erf_advection_damping::damped_vertical_momentum_divergence(x,y,z,1.0),10.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::damped_vertical_momentum_divergence(x,y,z,0.0), 8.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::damped_vertical_momentum_divergence(x,y,z,0.25),8.5);
    const double original_rhs = -(x+y+z);
    EXPECT_DOUBLE_EQ(erf_advection_damping::correct_vertical_momentum_rhs(original_rhs,x,0.0),-8.0);
    EXPECT_DOUBLE_EQ(erf_advection_damping::correct_vertical_momentum_rhs(original_rhs,x,1.0),-10.0);
}

} // namespace
