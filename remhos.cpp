// Copyright (c) 2017, Lawrence Livermore National Security, LLC. Produced at
// the Lawrence Livermore National Laboratory. LLNL-CODE-734707. All Rights
// reserved. See files LICENSE and NOTICE for details.
//
// This file is part of CEED, a collection of benchmarks, miniapps, software
// libraries and APIs for efficient high-order finite element and spectral
// element discretizations for exascale applications. For more information and
// source code availability see http://github.com/ceed.
//
// The CEED research is supported by the Exascale Computing Project 17-SC-20-SC,
// a collaborative effort of two U.S. Department of Energy organizations (Office
// of Science and the National Nuclear Security Administration) responsible for
// the planning and preparation of a capable exascale ecosystem, including
// software, applications, hardware, advanced system engineering and early
// testbed platforms, in support of the nation's exascale computing imperative.
//
//                    ____                 __
//                   / __ \___  ____ ___  / /_  ____  _____
//                  / /_/ / _ \/ __ `__ \/ __ \/ __ \/ ___/
//                 / _, _/  __/ / / / / / / / / /_/ (__  )
//                /_/ |_|\___/_/ /_/ /_/_/ /_/\____/____/
//
//                       High-order Remap Miniapp
//
// Remhos (REMap High-Order Solver) is a miniapp that solves the pure advection
// equations that are used to perform discontinuous field interpolation (remap)
// as part of the Eulerian phase in Arbitrary-Lagrangian Eulerian (ALE)
// simulations.
//
// Sample runs: see README.md, section 'Verification of Results'.

#include "mfem.hpp"
#include <fstream>
#include <iostream>
#include "remhos_ho.hpp"
#include "remhos_lo.hpp"
#include "remhos_fct.hpp"
#include "remhos_mono.hpp"
#include "remhos_tools.hpp"
#include "remhos_sync.hpp"
#include "remhos_solvers.hpp"
#include "fem/qinterp/eval.hpp"
#include "fem/qinterp/det.hpp"
#include "fem/qinterp/grad.hpp"
#include "fem/integ/bilininteg_mass_kernels.hpp"
#include "fem/integ/bilininteg_convection_kernels.hpp"
#include "fem/integ/bilininteg_dgtrace_kernels.hpp"
#include "fem/dgmassinv_kernels.hpp"


#if (defined(HYPRE_USING_UMPIRE) || defined(MFEM_USE_UMPIRE)) && (defined(MFEM_USE_CUDA) || defined(MFEM_USE_HIP))
#define REMHOS_USE_DEVICE_UMPIRE
#define REMHOS_DEVICE_ALLOCATOR_NAME "REMHOS_DEVICE_POOL"
#include <umpire/Umpire.hpp>
#include <umpire/strategy/QuickPool.hpp>

double getDeviceMemoryHighWatermark() {
  auto &rm = umpire::ResourceManager::getInstance();
  auto allocator = rm.getAllocator(REMHOS_DEVICE_ALLOCATOR_NAME);
  return ((double) allocator.getHighWatermark()) / (1024 * 1024 * 1024);
}
#endif

#ifdef REMHOS_USE_CALIPER
#include <caliper/cali.h>
#include <caliper/cali-manager.h>
#include <adiak.hpp>
#ifdef HAVE_MPI
#include <caliper/cali-mpi.h>
#endif
#endif

using namespace std;
using namespace mfem;

enum class HOSolverType
{ None, Neumann, CG, LocalInverse };

enum class LOSolverType
{ None, DiscrUpwind, DiscrUpwindPrec, ResDist, ResDistSubcell, MassBased };

enum class FCTSolverType
{ None, FluxBased, ClipScale, NonlinearPenalty, FCTProject };

enum class MonolithicSolverType
{ None, ResDistMono, ResDistMonoSubcell };

enum class TimeStepControl
{ FixedTimeStep, LOBoundsError };

// Choice for the problem setup. The fluid velocity, initial condition and
// inflow boundary condition are chosen based on this parameter.
int problem_num;

// 0 is standard transport.
// 1 is standard remap (mesh moves, solution is fixed).
int exec_mode;

// Velocity coefficient
void velocity_function(const Vector &x, Vector &v);
MFEM_HOST_DEVICE inline void velocity_function_gpu(int prob_exec, int dim,
                                                   const real_t x[3],
                                                   const real_t bmin[3],
                                                   const real_t bmax[3],
                                                   real_t v[3]);
void apply_mesh_motion(ParGridFunction &x, Vector &x0, GridFunction &v_gf,
                     double dt, double t_final, bool gpu);

// Initial condition
double u0_function(const Vector &x);
double s0_function(const Vector &x);

// Inflow boundary condition
double inflow_function(const Vector &x);

// Mesh bounding box
Vector bb_min, bb_max;

//Caliper setup
void setupCaliper();

class AdvectionOperator : public LimitedTimeDependentOperator
{
private:
   const Array<int> &block_offsets;

   BilinearForm &Mbf, &ml;
   ParBilinearForm &Kbf;
   ParBilinearForm &M_HO, &K_HO;
   Vector &lumpedM, ones;

   Vector start_mesh_pos, start_submesh_pos;
   GridFunction &mesh_pos, *submesh_pos, &mesh_vel, &submesh_vel;

   mutable ParGridFunction x_gf;

   TimeStepControl dt_control;
   mutable double dt_est, dt_ratio;

   Assembly &asmbl;

   LowOrderMethod &lom;
   DofInfo &dofs;

   HOSolver *ho_solver;
   LOSolver *lo_solver;
   FCTSolver *fct_solver;
   MonolithicSolver *mono_solver;

   mutable TimingData timer;
   const bool gpu_setup;

   void UpdateTimeStepEstimate(const Vector &x, const Vector &dx,
                               const Vector &x_min, const Vector &x_max) const;

public:
   AdvectionOperator(const Array<int> &offsets, BilinearForm &Mbf_,
                     BilinearForm &_ml, Vector &_lumpedM,
                     ParBilinearForm &Kbf_,
                     ParBilinearForm &M_HO_, ParBilinearForm &K_HO_,
                     GridFunction &pos, GridFunction *sub_pos,
                     GridFunction &vel, GridFunction &sub_vel,
                     Assembly &_asmbl, LowOrderMethod &_lom, DofInfo &_dofs,
                     HOSolver *hos, LOSolver *los, FCTSolver *fct,
                     MonolithicSolver *mos, bool gpu);

   void MultUnlimited(const Vector &x, Vector &y) const override;

   void ComputeMask(const Vector &x, Array<bool> &mask) const override;

   void LimitMult(const Vector &x, Vector &y) const override;

   void SetTimeStepControl(TimeStepControl tsc)
   {
      if (tsc == TimeStepControl::LOBoundsError)
      {
         MFEM_VERIFY(lo_solver,
                     "The selected time step control requires a LO solver.");
      }
      dt_control = tsc;
   }

   void SetDt(real_t _dt) override
   {
      LimitedTimeDependentOperator::SetDt(_dt);
      dt_est = dt;
      if (lo_solver)  { lo_solver->UpdateTimeStep(dt); }
      if (fct_solver) { fct_solver->UpdateTimeStep(dt); }
   }

   real_t GetTimeStepEstimate() { return dt_est; }
   void ResetTimeStepRatio() { dt_ratio = infinity(); }
   real_t GetTimeStepRatio() { return dt_ratio; }

   void SetRemapStartPos(const Vector &m_pos, const Vector &sm_pos)
   {
      start_mesh_pos    = m_pos;
      start_submesh_pos = sm_pos;
   }

   void PrintTimingData(int steps) const;
   bool verify_bounds = false;

   virtual ~AdvectionOperator() { }
};

#ifndef MFEM_USE_CMAKE_TESTS
int remhos(int, char *[], double &);

int main(int argc, char *argv[])
{
   double final_mass_u = M_PI; // unused
   return remhos(argc, argv, final_mass_u);
}
#endif // MFEM_USE_CMAKE_TESTS

MFEM_EXPORT int remhos(int argc, char *argv[], double &final_mass_u)
{
   // Initialize MPI (skip if already initialized, e.g. when called from a test harness).
   if (!mfem::Mpi::IsInitialized()) { mfem::Mpi::Init(argc, argv); }
   const int myid = mfem::Mpi::WorldRank();

   const char *mesh_file = "default";
   int dim = 3;
   int elem_per_mpi = 1;
   int rs_levels = 2;
   int rp_levels = 0;
   int order = 3;
   int mesh_order = 2;
   int ode_solver_type = 3;
   HOSolverType ho_type           = HOSolverType::LocalInverse;
   LOSolverType lo_type           = LOSolverType::None;
   FCTSolverType fct_type         = FCTSolverType::None;
   MonolithicSolverType mono_type = MonolithicSolverType::None;
   int bounds_type = 0;
   bool pa = false;
   bool next_gen_full = false;
   int smth_ind_type = 0;
   double t_final = 4.0;
   TimeStepControl dt_control = TimeStepControl::FixedTimeStep;
   double dt = 0.005;
   int max_tsteps = -1;
   bool visualization = true;
   bool save_meshes_and_solution = false;
   bool visit = false;
   bool verify_bounds = false;
   // Check that the numerics stay sane. Only some solvers use this flag.
   bool verify_numerics = false;
   bool product_sync = false;
   int vis_steps = 100;
   const char *device_config = "cpu";
   bool gpu_aware_mpi = false;
   int dev_pool_size = 4;

   int precision = 8;
   cout.precision(precision);

   OptionsParser args(argc, argv);
   args.AddOption(&mesh_file, "-m", "--mesh",
                  "Mesh file to use.");
   args.AddOption(&dim, "-dim", "--dimension", "Dimension of the problem.");
   args.AddOption(&elem_per_mpi, "-epm", "--elem-per-mpi",
                  "Number of element per mpi task.");
   args.AddOption(&problem_num, "-p", "--problem",
                  "Problem setup to use. See options in velocity_function().");
   args.AddOption(&rs_levels, "-rs", "--refine-serial",
                  "Number of times to refine the mesh uniformly in serial.");
   args.AddOption(&rp_levels, "-rp", "--refine-parallel",
                  "Number of times to refine the mesh uniformly in parallel.");
   args.AddOption(&order, "-o", "--order",
                  "Order (degree) of the finite element solution.");
   args.AddOption(&mesh_order, "-mo", "--mesh-order",
                  "Order (degree) of the mesh.");
   args.AddOption(&ode_solver_type, "-s", "--ode-solver",
                  "ODE solver: 1 - Forward Euler,\n\t"
                  "            2 - RK2 SSP, 3 - RK3 SSP, 4 - RK4, 6 - RK6.");
   args.AddOption((int*)(&ho_type), "-ho", "--ho-type",
                  "High-Order Solver: 0 - No HO solver,\n\t"
                  "                   1 - Neumann iteration,\n\t"
                  "                   2 - CG solver,\n\t"
                  "                   3 - Local inverse.");
   args.AddOption((int*)(&lo_type), "-lo", "--lo-type",
                  "Low-Order Solver: 0 - No LO solver,\n\t"
                  "                  1 - Discrete Upwind,\n\t"
                  "                  2 - Preconditioned Discrete Upwind,\n\t"
                  "                  3 - Residual Distribution,\n\t"
                  "                  4 - Subcell Residual Distribution,\n\t"
                  "                  5 - Mass-Based Element Average.");
   args.AddOption((int*)(&fct_type), "-fct", "--fct-type",
                  "Correction type: 0 - No nonlinear correction,\n\t"
                  "                 1 - Flux-based FCT,\n\t"
                  "                 2 - Local clip + scale,\n\t"
                  "                 3 - Local clip + nonlinear penalization.");
   args.AddOption((int*)(&mono_type), "-mono", "--mono-type",
                  "Monolithic solver: 0 - No monolithic solver,\n\t"
                  "                   1 - Residual Distribution,\n\t"
                  "                   2 - Subcell Residual Distribution.");
   args.AddOption(&bounds_type, "-bt", "--bounds-type",
                  "Bounds stencil type: 0 - overlapping elements,\n\t"
                  "                     1 - matrix sparsity pattern.");
   args.AddOption(&pa, "-pa", "--partial-assembly", "-no-pa",
                  "--no-partial-assembly",
                  "Enable or disable partial assembly for the HO solution.");
   args.AddOption(&next_gen_full, "-full", "--next-gen-full", "-no-full",
                  "--no-next-gen-full",
                  "Enable or disable next gen full assembly for the HO solution.");
   args.AddOption(&device_config, "-d", "--device",
                  "Device configuration string, see Device::Configure().");
   args.AddOption(&gpu_aware_mpi, "-gam", "--gpu-aware-mpi", "-no-gam",
                  "--no-gpu-aware-mpi", "Enable GPU aware MPI communications.");
   args.AddOption(&smth_ind_type, "-si", "--smth_ind",
                  "Smoothness indicator: 0 - no smoothness indicator,\n\t"
                  "                      1 - approx_quadratic,\n\t"
                  "                      2 - exact_quadratic.");
   args.AddOption(&t_final, "-tf", "--t-final",
                  "Final time; start time is 0.");
   args.AddOption((int*)(&dt_control), "-dtc", "--dt-control",
                  "Time Step Control: 0 - Fixed time step, set with -dt,\n\t"
                  "                   1 - Bounds violation of the LO sltn.");
   args.AddOption(&dt, "-dt", "--time-step",
                  "Initial time step size (dt might change based on -dtc).");
   args.AddOption(&max_tsteps, "-ms", "--max-steps",
                  "Maximum number of steps (negative means no restriction).");
   args.AddOption(&visualization, "-vis", "--visualization", "-no-vis",
                  "--no-visualization",
                  "Enable or disable GLVis visualization.");
   args.AddOption(&save_meshes_and_solution, "-save", "--save-meshes-and-solution",
                  "-no-save", "--save-meshes-and-solution",
                  "Print the final meshes and solution.");
   args.AddOption(&visit, "-visit", "--visit-datafiles", "-no-visit",
                  "--no-visit-datafiles",
                  "Save data files for VisIt (visit.llnl.gov) visualization.");
   args.AddOption(&verify_bounds, "-vb", "--verify-bounds", "-no-vb",
                  "--no-verify-bounds",
                  "Verify solution bounds after each time step.");
   args.AddOption(&verify_numerics, "-vn", "--verify-numerics", "-no-vn",
                  "--no-verify-numerics",
                  "Check solver numerics (nans, conservation, etc).");
   args.AddOption(&product_sync, "-ps", "--product-sync", "-no-ps",
                  "--no-product-sync",
                  "Enable remap of synchronized product fields.");
   args.AddOption(&vis_steps, "-vs", "--visualization-steps",
                  "Visualize every n-th timestep.");
   args.AddOption(&dev_pool_size, "-pool", "--dev-pool-size",
                  "Size (in GB) for the umpire device pool");
   args.Parse();
   if (!args.Good())
   {
      if (myid == 0) { args.PrintUsage(cout); }
      return 1;
   }
   if (myid == 0) { args.PrintOptions(cout); }

#ifdef REMHOS_USE_DEVICE_UMPIRE
   auto &rm = umpire::ResourceManager::getInstance();
   const char * allocator_name = REMHOS_DEVICE_ALLOCATOR_NAME;
   size_t umpire_dev_pool_size = ((size_t) dev_pool_size) * 1024 * 1024 * 1024;
   size_t umpire_dev_block_size = 1024 * 1024;
   if (!rm.isAllocator(allocator_name))
   {
      rm.makeAllocator<umpire::strategy::QuickPool>(allocator_name,
                                                    rm.getAllocator("DEVICE"),
                                                    umpire_dev_pool_size,
                                                    umpire_dev_block_size);
   }

#ifdef HYPRE_USING_UMPIRE
   HYPRE_SetUmpireDevicePoolName(allocator_name);
#endif // HYPRE_USING_UMPIRE

#ifdef MFEM_USE_UMPIRE
   MemoryManager::SetUmpireDeviceAllocatorName(allocator_name);
   // the umpire host memory type is slow compared to the native host memory type
   Device::SetMemoryTypes(MemoryType::HOST, MemoryType::DEVICE_UMPIRE);
#endif // MFEM_USING_UMPIRE
#endif // REMHOS_USE_DEVICE_UMPIRE

//setup caliper config manager
#ifdef REMHOS_USE_CALIPER
   setupCaliper();

   cali::ConfigManager calimgr;
   if (calimgr.error())
       std::cerr << "caliper config error: " << calimgr.error_msg() << std::endl;
   calimgr.start();

   MPI_Comm adiak_mpi_comm = MPI_COMM_WORLD;
   void* adiak_mpi_comm_ptr = &adiak_mpi_comm;
   adiak::init(adiak_mpi_comm_ptr);
   adiak::collect_all();
#endif

   // Enable hardware devices such as GPUs, and programming models such as
   // CUDA, OCCA, RAJA and OpenMP based on command line options.
   Device device(device_config);
   device.SetGPUAwareMPI(gpu_aware_mpi);
   if (myid == 0) { device.Print(); }

#ifdef REMHOS_USE_DEVICE_UMPIRE
   // Warm up the device pool on the configured GPU to avoid first-use latency.
   auto allocator = rm.getAllocator(allocator_name);
   void *tmp_device_ptr = allocator.allocate(umpire_dev_block_size);
   allocator.deallocate(tmp_device_ptr);
#endif

   const bool gpu_setup = device.Allows(Backend::DEVICE_MASK);
   if (gpu_setup)
   {
      MFEM_VERIFY(ho_type  == HOSolverType::LocalInverse &&
                  lo_type  == LOSolverType::MassBased &&
                  fct_type == FCTSolverType::ClipScale, "Wrong GPU setup.");
   }

   // Prepare the missing kernels.
   if (myid == 0) { KernelReporter::Enable(); }
   using TENS = QuadratureInterpolator::TensorEvalKernels;
   using DET  = QuadratureInterpolator::DetKernels;
   using GRAD = QuadratureInterpolator::GradKernels;
   // 2D Q1.
   TENS::Specialization<2,QVectorLayout::byNODES,1,2,3>::Opt<1>::Add();
   TENS::Specialization<2,QVectorLayout::byVDIM,2,3,3>::Opt<1>::Add();
   DET::Specialization<2,2,3,3>::Add();
   DGTraceIntegrator::AddSpecialization<2,2,3>();
   DGMassInverse::CGKernels::Specialization<2,2,3>::Add();
   // 2D Q2.
   DGTraceIntegrator::AddSpecialization<2,3,4>();
   DGMassInverse::CGKernels::Specialization<2,3,4>::Add();
   // 2D Q3.
   TENS::Specialization<2,QVectorLayout::byNODES,1,4,5>::Opt<1>::Add();
   TENS::Specialization<2,QVectorLayout::byVDIM,2,3,5>::Opt<1>::Add();
   DET::Specialization<2,2,3,5>::Add();
   GRAD::Specialization<2,QVectorLayout::byNODES,0,2,3,5>::Add();
   DGTraceIntegrator::AddSpecialization<2,4,5>();
   DGMassInverse::CGKernels::Specialization<2,4,5>::Add();
   // 3D Q1.
   DGTraceIntegrator::AddSpecialization<3,2,4>();
   ConvectionIntegrator::AddSpecialization<3,2,4>();
   DGMassInverse::CGKernels::Specialization<3,2,4>::Add();
   // 3D Q2.
   TENS::Specialization<3,QVectorLayout::byNODES,1,3,5>::Opt<1>::Add();
   TENS::Specialization<3,QVectorLayout::byVDIM,3,3,5>::Opt<1>::Add();
   GRAD::Specialization<3,QVectorLayout::byNODES,0,3,2,2>::Add();
   GRAD::Specialization<3,QVectorLayout::byVDIM,0,3,2,2>::Add();
   MassIntegrator::AddSpecialization<3,3,5>();
   DGTraceIntegrator::AddSpecialization<3,3,5>();
   ConvectionIntegrator::AddSpecialization<3,3,5>();
   // 3D Q3.
   TENS::Specialization<3,QVectorLayout::byNODES,1,4,6>::Opt<1>::Add();
   DGTraceIntegrator::AddSpecialization<3,4,6>();
   ConvectionIntegrator::AddSpecialization<3,4,6>();

   // When not using lua, exec mode is derived from problem number convention
   if (problem_num < 10)      { exec_mode = 0; }
   else if (problem_num < 20) { exec_mode = 1; }
   else { MFEM_ABORT("Unspecified execution mode."); }

   Mesh mesh;
   Array<int> mpi_partitioning;
   if (strncmp(mesh_file, "default", 7) != 0)
   {
      // Read the serial mesh from the given mesh file on all processors.
      // Refine the mesh in serial to increase the resolution.
      mesh = Mesh::LoadFromFile(mesh_file, 1, 1);
      for (int lev = 0; lev < rs_levels; lev++) { mesh.UniformRefinement(); }
   }
   else
   {
      mesh = PartitionMPI(dim, Mpi::WorldSize(), elem_per_mpi, myid == 0,
                          rp_levels, mpi_partitioning);
   }
   dim = mesh.Dimension();
   mesh.GetBoundingBox(bb_min, bb_max, max(order, 1));

   // Parallel partitioning of the mesh.
   // Refine the mesh further in parallel to increase the resolution.
   ParMesh pmesh(MPI_COMM_WORLD, mesh, mpi_partitioning.GetData());
   mesh.Clear();
   for (int lev = 0; lev < rp_levels; lev++) { pmesh.UniformRefinement(); }
   MPI_Comm comm = pmesh.GetComm();
   const int NE  = pmesh.GetNE();

   if (strncmp(mesh_file, "default", 7) == 0)
   {
      MFEM_VERIFY(pmesh.GetGlobalNE() == Mpi::WorldSize() * elem_per_mpi,
                  "Mesh generation error.");
      MFEM_VERIFY(NE == elem_per_mpi, "Mesh generation error.");
   }

   // Only standard assembly in 1D (some mfem functions just abort in 1D).
   if ((pa || next_gen_full) && dim == 1)
   {
      MFEM_WARNING("Disabling PA / FA for 1D.");
      pa = false;
      next_gen_full = false;
   }

   // Define the ODE solver used for time integration. Several explicit
   // Runge-Kutta methods are available.
   IDPODESolver *idp_ode_solver = nullptr;
   ODESolver *ode_solver = nullptr;
   switch (ode_solver_type)
   {
      case 1: ode_solver = new ForwardEulerSolver(); break;
      case 2: ode_solver = new RK2Solver(1.0); break;
      case 3: ode_solver = new RK3SSPSolver(); break;
      case 4: ode_solver = new RK4Solver(); break;
      case 6: ode_solver = new RK6Solver(); break;
      case 11: idp_ode_solver = new ForwardEulerIDPSolver(); break;
      case 12: idp_ode_solver = new RK2IDPSolver(); break;
      case 13: idp_ode_solver = new RK3IDPSolver(); break;
      case 14: idp_ode_solver = new RK4IDPSolver(); break;
      case 16: idp_ode_solver = new RK6IDPSolver(); break;
      default:
         cout << "Unknown ODE solver type: " << ode_solver_type << '\n';
         return 3;
   }
   if (ode_solver_type > 10)
   {
      auto rk_idp = dynamic_cast<RKIDPSolver *>(idp_ode_solver);
      if (rk_idp) { rk_idp->UseMask(false); }
      ode_solver = idp_ode_solver;
   }

   // Check if the input mesh is periodic.
   const bool periodic = pmesh.GetNodes() != NULL &&
                         dynamic_cast<const L2_FECollection *>
                         (pmesh.GetNodes()->FESpace()->FEColl()) != NULL;
   pmesh.SetCurvature(mesh_order, periodic);

   FiniteElementCollection *mesh_fec;
   if (periodic)
   {
      mesh_fec = new L2_FECollection(mesh_order, dim, BasisType::GaussLobatto);
   }
   else
   {
      mesh_fec = new H1_FECollection(mesh_order, dim, BasisType::GaussLobatto);
   }
   // Current mesh positions.
   ParFiniteElementSpace mesh_pfes(&pmesh, mesh_fec, dim);
   ParGridFunction x(&mesh_pfes);
   pmesh.SetNodalGridFunction(&x);

   // Store initial mesh positions.
   Vector x0(x.Size());
   x0 = x;

   // Velocity for the problem. Depending on the execution mode, this is the
   // advective velocity (transport) or mesh velocity (remap).
   VectorFunctionCoefficient velocity(dim, velocity_function);

   // Initial time step estimate (CFL-based).
   if (dt < 0.0)
   {
      dt = std::numeric_limits<double>::infinity();
      Vector vel_e(dim);
      for (int e = 0; e < NE; e++)
      {
         double length_e = pmesh.GetElementSize(e);
         auto Tr = pmesh.GetElementTransformation(e);
         auto ip = Geometries.GetCenter(pmesh.GetElementBaseGeometry(e));
         Tr->SetIntPoint(&ip);
         velocity.Eval(vel_e, *Tr, ip);
         double speed_e = sqrt(vel_e * vel_e + 1e-14);
         dt = fmin(dt, 0.25 * length_e / speed_e);
      }
      MPI_Allreduce(MPI_IN_PLACE, &dt, 1, MPI_DOUBLE, MPI_MIN, comm);
   }

   // Mesh velocity.
   // If remap is on, obtain the mesh velocity by moving the mesh to the final
   // mesh positions, and taking the displacement vector.
   // The mesh motion resembles a time-dependent deformation, e.g., similar to
   // a deformation that is obtained by a Lagrangian simulation.
   GridFunction v_gf(x.FESpace());
   VectorGridFunctionCoefficient v_mesh_coeff(&v_gf);
   if (exec_mode == 1)
   {
      apply_mesh_motion(x, x0, v_gf, dt, t_final, gpu_setup);
   }

   // Define the discontinuous DG finite element space of the given
   // polynomial order on the refined mesh.
   const int btype = BasisType::Positive;
   DG_FECollection fec(order, dim, btype);
   ParFiniteElementSpace pfes(&pmesh, &fec);

   // Check for meaningful combinations of parameters.
   const bool forced_bounds = lo_type   != LOSolverType::None ||
                              mono_type != MonolithicSolverType::None;
   if (forced_bounds)
   {
      MFEM_VERIFY(btype == 2,
                  "Monotonicity treatment requires Bernstein basis.");

      if (order == 0)
      {
         // Disable monotonicity treatment for piecewise constants.
         if (myid == 0)
         { mfem_warning("For -o 0, monotonicity treatment is disabled."); }
         lo_type = LOSolverType::None;
         fct_type = FCTSolverType::None;
         mono_type = MonolithicSolverType::None;
      }
   }
   const bool use_subcell_RD =
      ( lo_type   == LOSolverType::ResDistSubcell ||
        mono_type == MonolithicSolverType::ResDistMonoSubcell );
   if (use_subcell_RD)
   {
      MFEM_VERIFY(order > 1, "Subcell schemes require FE order > 2.");
   }
   if (dt_control == TimeStepControl::LOBoundsError)
   {
      MFEM_VERIFY(bounds_type == 1, "Error: -dtc 1 requires -bt 1.");
   }

   const int prob_size = pfes.GlobalTrueVSize();
   if (myid == 0) { cout << "Number of unknowns: " << prob_size << endl; }

   // Fields related to inflow BC.
   FunctionCoefficient inflow(inflow_function);
   ParGridFunction inflow_gf(&pfes);
   if (problem_num == 7) // Convergence test: use high order projection.
   {
      L2_FECollection l2_fec(order, dim);
      ParFiniteElementSpace l2_fes(&pmesh, &l2_fec);
      ParGridFunction l2_inflow(&l2_fes);
      l2_inflow.ProjectCoefficient(inflow);
      inflow_gf.ProjectGridFunction(l2_inflow);
   }
   else { inflow_gf.ProjectCoefficient(inflow); }

   // Set up the bilinear and linear forms corresponding to the DG
   // discretization.
   ParBilinearForm m(&pfes);
   m.AddDomainIntegrator(new MassIntegrator);

   ParBilinearForm M_HO(&pfes);
   M_HO.AddDomainIntegrator(new MassIntegrator);

   ParBilinearForm k(&pfes);
   ParBilinearForm K_HO(&pfes);
   if (exec_mode == 0)
   {
      k.AddDomainIntegrator(new ConvectionIntegrator(velocity, -1.0));
      K_HO.AddDomainIntegrator(new ConvectionIntegrator(velocity, -1.0));
   }
   else if (exec_mode == 1)
   {
      k.AddDomainIntegrator(new ConvectionIntegrator(v_mesh_coeff));
      K_HO.AddDomainIntegrator(new ConvectionIntegrator(v_mesh_coeff));
   }

   if (ho_type == HOSolverType::CG ||
       ho_type == HOSolverType::LocalInverse ||
       fct_type == FCTSolverType::FluxBased)
   {
      if (exec_mode == 0)
      {
         DGTraceIntegrator *dgt_i = new DGTraceIntegrator(velocity, 1.0, -0.5);
         DGTraceIntegrator *dgt_b = new DGTraceIntegrator(velocity, 1.0, -0.5);
         K_HO.AddInteriorFaceIntegrator(new TransposeIntegrator(dgt_i));
         K_HO.AddBdrFaceIntegrator(new TransposeIntegrator(dgt_b));
      }
      else if (exec_mode == 1)
      {
         auto dgt_i = new DGTraceIntegrator(v_mesh_coeff, -1.0, -0.5);
         auto dgt_b = new DGTraceIntegrator(v_mesh_coeff, -1.0, -0.5);
         K_HO.AddInteriorFaceIntegrator(new TransposeIntegrator(dgt_i));
         K_HO.AddBdrFaceIntegrator(new TransposeIntegrator(dgt_b));
      }

      K_HO.KeepNbrBlock(true);
   }

   if (pa)
   {
      M_HO.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      K_HO.SetAssemblyLevel(AssemblyLevel::PARTIAL);

      k.SetAssemblyLevel(AssemblyLevel::PARTIAL);
      m.SetAssemblyLevel(AssemblyLevel::PARTIAL);
   }

   if (next_gen_full)
   {
      K_HO.SetAssemblyLevel(AssemblyLevel::FULL);
   }

   M_HO.Assemble();
   K_HO.Assemble(0);

   if (pa == false)
   {
      M_HO.Finalize();
      K_HO.Finalize(0);
   }

   // Compute the lumped mass matrix.
   ParBilinearForm ml(&pfes);
   ml.AddDomainIntegrator(new LumpedIntegrator(new MassIntegrator));
   if (!pa)
   {
      ml.Assemble();
      ml.Finalize();
   }

   m.Assemble();
   m.Finalize();
   int skip_zeros = 0;
   k.Assemble(skip_zeros);
   k.Finalize(skip_zeros);

   Vector lumpedM;
   if (!pa) { ml.SpMat().GetDiag(lumpedM); }
   else
   {
      lumpedM.SetSize(m.Height());
      Vector ones(m.Height());
      ones = 1.0;
      m.Mult(ones, lumpedM);
   }

   // Store topological dof data.
   DofInfo dofs(pfes, bounds_type);

   // Precompute data required for high and low order schemes. This could be put
   // into a separate routine. I am using a struct now because the various
   // schemes require quite different information.
   LowOrderMethod lom;
   lom.subcell_scheme = use_subcell_RD;

   lom.pk = NULL;
   if (lo_type == LOSolverType::DiscrUpwind)
   {
      lom.smap = SparseMatrix_Build_smap(k.SpMat());
      lom.D = k.SpMat();

      if (exec_mode == 0)
      {
         ComputeDiscreteUpwindingMatrix(k.SpMat(), lom.smap, lom.D);
      }
   }
   else if (lo_type == LOSolverType::DiscrUpwindPrec)
   {
      lom.pk = new ParBilinearForm(&pfes);
      if (exec_mode == 0)
      {
         lom.pk->AddDomainIntegrator(
            new PrecondConvectionIntegrator(velocity, -1.0) );
      }
      else if (exec_mode == 1)
      {
         lom.pk->AddDomainIntegrator(
            new PrecondConvectionIntegrator(v_mesh_coeff) );
      }
      lom.pk->Assemble(skip_zeros);
      lom.pk->Finalize(skip_zeros);

      lom.smap = SparseMatrix_Build_smap(lom.pk->SpMat());
      lom.D = lom.pk->SpMat();

      if (exec_mode == 0)
      {
         ComputeDiscreteUpwindingMatrix(lom.pk->SpMat(), lom.smap, lom.D);
      }
   }
   if (exec_mode == 1) { lom.coef = &v_mesh_coeff; }
   else                { lom.coef = &velocity; }

   // Face integration rule.
   const FaceElementTransformations *ft =
      pmesh.GetFaceElementTransformations(0);
   const int el_order = pfes.GetFE(0)->GetOrder();
   int ft_order = ft->Elem1->OrderW() + 2 * el_order;
   if (pfes.GetFE(0)->Space() == FunctionSpace::Pk) { ft_order++; }
   lom.irF = &IntRules.Get(ft->FaceGeom, ft_order);

   DG_FECollection fec0(0, dim, btype);
   DG_FECollection fec1(1, dim, btype);

   ParMesh *subcell_mesh = NULL;
   lom.SubFes0 = NULL;
   lom.SubFes1 = NULL;
   FiniteElementCollection *fec_sub = NULL;
   ParFiniteElementSpace *pfes_sub = NULL;;
   ParGridFunction *xsub = NULL;
   ParGridFunction v_sub_gf;
   VectorGridFunctionCoefficient v_sub_coef;
   Vector x0_sub;

   if (use_subcell_RD)
   {
      // Get a uniformly refined mesh.
      const int btype = BasisType::ClosedUniform;
      subcell_mesh = new ParMesh(ParMesh::MakeRefined(pmesh, order, btype));

      // Check if the mesh is periodic.
      const L2_FECollection *L2_coll = dynamic_cast<const L2_FECollection *>
                                       (pmesh.GetNodes()->FESpace()->FEColl());
      if (L2_coll == NULL)
      {
         // Standard non-periodic mesh.
         // Note that the fine mesh is always linear.
         fec_sub = new H1_FECollection(1, dim, BasisType::ClosedUniform);
         pfes_sub = new ParFiniteElementSpace(subcell_mesh, fec_sub, dim);
         xsub = new ParGridFunction(pfes_sub);
         subcell_mesh->SetCurvature(1);
         subcell_mesh->SetNodalGridFunction(xsub);
      }
      else
      {
         // Periodic mesh - the node positions must be corrected after the call
         // to the above Mesh constructor. Note that the fine mesh is always
         // linear.
         const bool disc_nodes = true;
         subcell_mesh->SetCurvature(1, disc_nodes);

         fec_sub = new L2_FECollection(1, dim, BasisType::ClosedUniform);
         pfes_sub = new ParFiniteElementSpace(subcell_mesh, fec_sub, dim);
         xsub = new ParGridFunction(pfes_sub);
         subcell_mesh->SetNodalGridFunction(xsub);

         GridFunction *coarse = pmesh.GetNodes();
         InterpolationGridTransfer transf(*coarse->FESpace(), *pfes_sub);
         transf.ForwardOperator().Mult(*coarse, *xsub);
      }

      lom.SubFes0 = new FiniteElementSpace(subcell_mesh, &fec0);
      lom.SubFes1 = new FiniteElementSpace(subcell_mesh, &fec1);

      // Submesh velocity.
      v_sub_gf.SetSpace(pfes_sub);
      v_sub_gf.ProjectCoefficient(velocity);

      // Zero it out on boundaries (not moving boundaries).
      Array<int> ess_bdr, ess_vdofs;
      if (subcell_mesh->bdr_attributes.Size() > 0)
      {
         ess_bdr.SetSize(subcell_mesh->bdr_attributes.Max());
      }
      ess_bdr = 1;
      xsub->ParFESpace()->GetEssentialVDofs(ess_bdr, ess_vdofs);
      for (int i = 0; i < ess_vdofs.Size(); i++)
      {
         if (ess_vdofs[i] == -1) { v_sub_gf(i) = 0.0; }
      }
      v_sub_coef.SetGridFunction(&v_sub_gf);

      // Store initial submesh positions.
      x0_sub = *xsub;

      // Integrator on the submesh.
      if (exec_mode == 0)
      {
         lom.subcellCoeff = &velocity;
         lom.VolumeTerms = new MixedConvectionIntegrator(velocity, -1.0);
      }
      else if (exec_mode == 1)
      {
         lom.subcellCoeff = &v_sub_coef;
         lom.VolumeTerms = new MixedConvectionIntegrator(v_sub_coef);
      }
   }
   else { subcell_mesh = &pmesh; }

   Assembly asmbl(dofs, lom, inflow_gf, pfes, subcell_mesh, exec_mode);

   // Setup the initial conditions.
   const int vsize = pfes.GetVSize();
   Array<int> offset((product_sync) ? 3 : 2);
   for (int i = 0; i < offset.Size(); i++) { offset[i] = i*vsize; }
   BlockVector S(offset, Device::GetMemoryType());
   // Primary scalar field is u.
   ParGridFunction u(&pfes);
   u.MakeRef(&pfes, S, offset[0]);
   FunctionCoefficient u0(u0_function);
   u.ProjectCoefficient(u0);
   u.SyncAliasMemory(S);
   // For the case of product remap, we also solve for s and u_s.
   ParGridFunction s, us;
   Array<bool> u_bool_el, u_bool_dofs;
   if (product_sync)
   {
      s.SetSpace(&pfes);
      ComputeBoolIndicators(pmesh.GetNE(), u, u_bool_el, u_bool_dofs);
      BoolFunctionCoefficient sc(s0_function, u_bool_el);
      s.ProjectCoefficient(sc);

      us.MakeRef(&pfes, S, offset[1]);
      double *h_us = us.HostWrite();
      const double *h_u = u.HostRead();
      const double *h_s = s.HostRead();
      // Simple - we don't target conservation at initialization.
      for (int i = 0; i < s.Size(); i++) { h_us[i] = h_u[i] * h_s[i]; }
      us.SyncAliasMemory(S);
   }

   // Smoothness indicator.
   SmoothnessIndicator *smth_indicator = NULL;
   if (smth_ind_type)
   {
      smth_indicator = new SmoothnessIndicator(smth_ind_type, *subcell_mesh,
                                               pfes, u, dofs);
   }

   // Setup of the high-order solver (if any).
   HOSolver *ho_solver = NULL;
   if (ho_type == HOSolverType::Neumann)
   {
      ho_solver = new NeumannHOSolver(pfes, m, k, lumpedM, asmbl);
   }
   else if (ho_type == HOSolverType::CG)
   {
      ho_solver = new CGHOSolver(pfes, M_HO, K_HO);
   }
   else if (ho_type == HOSolverType::LocalInverse)
   {
      ho_solver = new LocalInverseHOSolver(pfes, M_HO, K_HO);
   }

   // Setup the low order solver (if any).
   LOSolver *lo_solver = NULL;
   Array<int> lo_smap;
   const bool time_dep = (exec_mode == 0) ? false : true;
   if (lo_type == LOSolverType::DiscrUpwind)
   {
      lo_smap = SparseMatrix_Build_smap(k.SpMat());
      lo_solver = new DiscreteUpwind(pfes, k.SpMat(), lo_smap,
                                     lumpedM, asmbl, time_dep);
   }
   else if (lo_type == LOSolverType::DiscrUpwindPrec)
   {
      lo_smap = SparseMatrix_Build_smap(lom.pk->SpMat());
      lo_solver = new DiscreteUpwind(pfes, lom.pk->SpMat(), lo_smap,
                                     lumpedM, asmbl, time_dep);
   }
   else if (lo_type == LOSolverType::ResDist)
   {
      const bool subcell_scheme = false;
      if (pa)
      {
         lo_solver = new PAResidualDistribution(pfes, k, asmbl, lumpedM,
                                                subcell_scheme, time_dep);
         if (exec_mode == 0)
         {
            const PAResidualDistribution *RD_ptr =
               dynamic_cast<const PAResidualDistribution*>(lo_solver);
            RD_ptr->SampleVelocity(FaceType::Interior);
            RD_ptr->SampleVelocity(FaceType::Boundary);
            RD_ptr->SetupPA(FaceType::Interior);
            RD_ptr->SetupPA(FaceType::Boundary);
         }
      }
      else
      {
         lo_solver = new ResidualDistribution(pfes, k, asmbl, lumpedM,
                                              subcell_scheme, time_dep);
      }
   }
   else if (lo_type == LOSolverType::ResDistSubcell)
   {
      const bool subcell_scheme = true;
      if (pa)
      {
         lo_solver = new PAResidualDistributionSubcell(pfes, k, asmbl, lumpedM,
                                                       subcell_scheme, time_dep);
         if (exec_mode == 0)
         {
            const PAResidualDistributionSubcell *RD_ptr =
               dynamic_cast<const PAResidualDistributionSubcell*>(lo_solver);
            RD_ptr->SampleVelocity(FaceType::Interior);
            RD_ptr->SampleVelocity(FaceType::Boundary);
            RD_ptr->SetupPA(FaceType::Interior);
            RD_ptr->SetupPA(FaceType::Boundary);
         }
      }
      else
      {
         lo_solver = new ResidualDistribution(pfes, k, asmbl, lumpedM,
                                              subcell_scheme, time_dep);
      }
   }
   else if (lo_type == LOSolverType::MassBased)
   {
      MFEM_VERIFY(ho_solver != nullptr,
                  "Mass-Based LO solver requires a choice of a HO solver.");
      lo_solver = new MassBasedAvg(pfes, *ho_solver,
                                   (exec_mode == 1) ? &v_gf : nullptr);
   }

   // Setup of the monolithic solver (if any).
   MonolithicSolver *mono_solver = NULL;
   bool mass_lim = (problem_num != 6 && problem_num != 7) ? true : false;
   if (mono_type == MonolithicSolverType::ResDistMono)
   {
      const bool subcell_scheme = false;
      mono_solver = new MonoRDSolver(pfes, k.SpMat(), m.SpMat(), lumpedM,
                                     asmbl, smth_indicator, velocity,
                                     subcell_scheme, time_dep, mass_lim);
   }
   else if (mono_type == MonolithicSolverType::ResDistMonoSubcell)
   {
      const bool subcell_scheme = true;
      mono_solver = new MonoRDSolver(pfes, k.SpMat(), m.SpMat(), lumpedM,
                                     asmbl, smth_indicator, velocity,
                                     subcell_scheme, time_dep, mass_lim);
   }

   // Print the starting meshes and initial condition.
   if (save_meshes_and_solution)
   {
      ofstream meshHO("meshHO_init.mesh");
      meshHO.precision(precision);
      pmesh.PrintAsOne(meshHO);
      if (subcell_mesh)
      {
         ofstream meshLO("meshLO_init.mesh");
         meshLO.precision(precision);
         subcell_mesh->PrintAsOne(meshLO);
      }
      ofstream sltn("sltn_init.gf");
      sltn.precision(precision);
      u.SaveAsOne(sltn);
   }

   // Create data collection for solution output: either VisItDataCollection for
   // ASCII data files, or SidreDataCollection for binary data files.
   DataCollection *dc = NULL;
   if (visit)
   {
      dc = new VisItDataCollection("Remhos", &pmesh);
      dc->SetPrecision(precision);
      dc->RegisterField("solution", &u);
      dc->SetCycle(0);
      dc->SetTime(0.0);
      dc->Save();
   }

   socketstream sout, vis_s, vis_us;
   char vishost[] = "localhost";
   int  visport   = 19916;
   if (visualization)
   {
      // Make sure all MPI ranks have sent their 'v' solution before initiating
      // another set of GLVis connections (one from each rank):
      MPI_Barrier(pmesh.GetComm());

      sout.precision(8);
      vis_s.precision(8);
      vis_us.precision(8);

      int Wx = 0, Wy = 0; // window position
      const int Ww = 400, Wh = 400; // window size
      u.HostRead();
      s.HostRead();
      VisualizeField(sout, vishost, visport, u, "Solution u", Wx, Wy, Ww, Wh);
      if (product_sync)
      {
         VisualizeField(vis_s, vishost, visport, s, "Solution s",
                        Wx + Ww, Wy, Ww, Wh);
         VisualizeField(vis_us, vishost, visport, us, "Solution u_s",
                        Wx + 2*Ww, Wy, Ww, Wh);
      }
   }

   // Record the initial mass.
   Vector masses(lumpedM);
   const double mass0_u_loc = lumpedM * u;
   double mass0_u, mass0_us;
   MPI_Allreduce(&mass0_u_loc, &mass0_u, 1, MPI_DOUBLE, MPI_SUM, comm);
   if (product_sync)
   {
      const double mass0_us_loc = lumpedM * us;
      MPI_Allreduce(&mass0_us_loc, &mass0_us, 1, MPI_DOUBLE, MPI_SUM, comm);
   }

   // Setup of the FCT solver (if any).
   Array<int> K_HO_smap;
   FCTSolver *fct_solver = NULL;
   if (fct_type == FCTSolverType::FluxBased)
   {
      MFEM_VERIFY(pa == false, "Flux-based FCT and PA are incompatible.");
      K_HO.SpMat().HostReadI();
      K_HO.SpMat().HostReadJ();
      K_HO.SpMat().HostReadData();
      K_HO_smap = SparseMatrix_Build_smap(K_HO.SpMat());
      const int fct_iterations = 1;
      fct_solver = new FluxBasedFCT(pfes, smth_indicator, dt, K_HO.SpMat(),
                                    K_HO_smap, M_HO.SpMat(), fct_iterations);
   }
   else if (fct_type == FCTSolverType::ClipScale)
   {
      fct_solver = new ClipScaleSolver(pfes, smth_indicator, dt);
   }
   else if (fct_type == FCTSolverType::NonlinearPenalty)
   {
      fct_solver = new NonlinearPenaltySolver(pfes, smth_indicator, dt);
   }
   else if (fct_type == FCTSolverType::FCTProject)
   {
      fct_solver = new ElementFCTProjection(pfes, dt);
   }

   AdvectionOperator adv(offset, m, ml, lumpedM, k, M_HO, K_HO,
                         x, xsub, v_gf, v_sub_gf, asmbl, lom, dofs,
                         ho_solver, lo_solver, fct_solver, mono_solver,
                         gpu_setup);

   adv.verify_bounds = verify_bounds;
   if (ho_solver)
   {
      ho_solver->verify_numerics = verify_numerics;
      if (ho_type != HOSolverType::LocalInverse && myid == 0)
      {
         MFEM_WARNING("Numerics will not be checked for the HO solver.");
      }
   }
   if (lo_solver)
   {
      lo_solver->verify_numerics = verify_numerics;
      if (lo_type != LOSolverType::MassBased && myid == 0)
      {
         MFEM_WARNING("Numerics will not be checked for the LO solver.");
      }
   }
   if (fct_solver)
   {
      fct_solver->verify_bounds = verify_bounds;
      fct_solver->verify_numerics = verify_numerics;
      if (fct_type != FCTSolverType::ClipScale && myid == 0)
      {
         MFEM_WARNING("Numerics will not be checked for the FCT solver.");
      }
   }

   double t = 0.0;
   adv.SetTime(t);
   adv.SetTimeStepControl(dt_control);
   ode_solver->Init(adv);

   double u_min, u_max;
   GetMinMax(u, u_min, u_max);
   double s_min = -1.0, s_max = -1.0;
   if (product_sync) { ComputeMinMaxS(NE, us, u, s_min, s_max); }

   if (exec_mode == 1)
   {
      adv.SetRemapStartPos(x0, x0_sub);

      // For remap, the pseudo-time always evolves from 0 to 1.
      t_final = 1.0;
   }

   ParGridFunction res = u;
   double residual = 0.0;

   // Time-integration (loop over the time iterations, ti, with a time-step dt).
   bool done = false;
   BlockVector Sold(S);
   int ti_total = 0, ti = 0;
#ifdef REMHOS_USE_CALIPER
   CALI_CXX_MARK_LOOP_BEGIN(mainloop, "rem.mainloop");
#endif
   while (done == false)
   {
#ifdef REMHOS_USE_CALIPER
      CALI_CXX_MARK_LOOP_ITERATION(mainloop, ti_total);
#endif
      double dt_real = min(dt, t_final - t);

      // This also resets the time step estimate when automatic dt is on.
      adv.SetDt(dt_real);
      adv.ResetTimeStepRatio();

#ifdef REMHOS_FCT_PRODUCT_DEBUG
      if (product_sync)
      {
         double s_min_debug, s_max_debug;
         ComputeMinMaxS(pmesh.GetNE(), us, u, s_min_debug, s_max_debug);
         if (myid == 0)
         {
            std::cout << "   --- Full time step" << std::endl;
            std::cout << "   in:  ";
            std::cout << std::scientific << std::setprecision(5);
            std::cout << "min_s: " << s_min_debug
                      << "; max_s: " << s_max_debug << std::endl;
         }
      }
#endif

      Sold = S;
      ode_solver->Step(S, t, dt_real);
      ti++;
      ti_total++;

      if (dt_control != TimeStepControl::FixedTimeStep)
      {
         real_t dt_ratio = adv.GetTimeStepRatio();
         if (dt_ratio < 1.)
         {
            // Repeat with the proper time step.
            if (myid == 0)
            {
               cout << "Repeat / decrease dt: "
                    << dt_real << " --> " << 0.85 * dt << endl;
            }
            ti--;
            t -= dt_real;
            S  = Sold;
            dt = 0.85 * dt;
            if (dt < 1e-12) { MFEM_ABORT("The time step crashed!"); }
            continue;
         }
         else if (dt_ratio > 1.25) { dt *= 1.02; }
      }

      // S has been modified, update the alias
      u.SyncMemory(S);

      if (product_sync)
      {
         us.SyncMemory(S);
#ifdef REMHOS_FCT_PRODUCT_DEBUG
         double s_min_debug, s_max_debug;
         ComputeMinMaxS(NE, us, u, s_min_debug, s_max_debug);
         if (myid == 0)
         {
            std::cout << "   out: ";
            std::cout << std::scientific << std::setprecision(5);
            std::cout << "min_s: " << s_min_debug
                      << "; max_s: " << s_max_debug << std::endl;
         }
#endif
      }

      // Monotonicity check for debug purposes mainly.
      if (verify_bounds && forced_bounds && smth_indicator == NULL)
      {
         const double eps = 1e-10;
         double u_min_new, u_max_new,
                s_min_new = s_min, s_max_new = s_max;
         GetMinMax(u, u_min_new, u_max_new);
         if (product_sync)
         {
            ComputeMinMaxS(NE, us, u, s_min_new, s_max_new);
         }

         if (problem_num % 10 != 6 && problem_num % 10 != 7)
         {
            if (myid == 0)
            {
               MFEM_VERIFY(u_min_new > u_min - eps,
                           "Undershoot of " << u_min - u_min_new);
               MFEM_VERIFY(u_max_new < u_max + eps,
                           "Overshoot of " << u_max_new - u_max);
               MFEM_VERIFY(s_min_new > s_min - eps,
                           "Undershoot in s of " << s_min - s_min_new);
               MFEM_VERIFY(s_max_new < s_max + eps,
                           "Overshoot in s of " << s_max_new - s_max);
            }
            u_min = u_min_new;
            u_max = u_max_new;
         }
         else
         {
            if (myid == 0)
            {
               MFEM_VERIFY(u_min_new > 0.0 - eps,
                           "Undershoot of " << 0.0 - u_min_new);
               MFEM_VERIFY(u_max_new < 1.0 + eps,
                           "Overshoot of " << u_max_new - 1.0);
               MFEM_VERIFY(s_min_new > 0.0 - eps,
                           "Undershoot in s of " << 0.0 - s_min_new);
               MFEM_VERIFY(s_max_new < 1.0 + eps,
                           "Overshoot in s of " << s_max_new - 1.0);
            }
         }
      }

      if (exec_mode == 1)
      {
         x0.HostReadWrite(); v_sub_gf.HostReadWrite();
         x.HostReadWrite();
         add(x0, t, v_gf, x);
         if (use_subcell_RD)
         {
            x0_sub.HostReadWrite(); v_sub_gf.HostReadWrite();
            MFEM_VERIFY(xsub != NULL, "Subcell mesh not defined!");
            xsub->HostReadWrite();
            add(x0_sub, t, v_sub_gf, *xsub);
         }
      }

      if (problem_num != 6 && problem_num != 7 && problem_num != 8)
      {
         done = (t >= t_final - 1.e-8*dt);
      }
      else
      {
         // Steady state problems - stop at convergence.
         double res_loc = 0.;
         lumpedM.HostReadWrite(); u.HostReadWrite(); res.HostReadWrite();
         for (int i = 0; i < res.Size(); i++)
         {
            res_loc += pow( (lumpedM(i) * u(i) / dt) - (lumpedM(i) * res(i) / dt), 2. );
         }
         MPI_Allreduce(&res_loc, &residual, 1, MPI_DOUBLE, MPI_SUM, comm);

         residual = sqrt(residual);
         if (residual < 1.e-12 && t >= 1.) { done = true; u = res; }
         else { res = u; }
      }

      if (ti_total == max_tsteps) { done = true; }

      if (verify_numerics)
      {
         const int nd = pfes.GetTypicalFE()->GetDof();
         const auto values = u.Read();
         const real_t u_max_allowed = u_max + 0.10 * abs(u_max);
         mfem::forall(NE, [=] MFEM_HOST_DEVICE (int e)
         {
            for (int i = e*nd; i < (e+1)*nd; i++)
            {
               MFEM_VERIFY_KERNEL(NumericsFinite(values[i]),
                                  "Final solution: NaN or infinity in element %d\n", e);
               MFEM_VERIFY_KERNEL(values[i] <= u_max_allowed,
                                  "Final solution: overshoot in element %d\n", e);
            }
         });
         if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
         {
            // Surface any failed kernel check before accepting this step.
            MFEM_DEVICE_SYNC;
         }
      }

      if (done || ti % vis_steps == 0)
      {
         if (myid == 0)
         {
            cout << "time step: " << ti << ", time: " << t
                 << ", dt: " << dt << ", residual: " << residual << endl;
         }

         if (visualization)
         {
            int Wx = 0, Wy = 0; // window position
            int Ww = 400, Wh = 400; // window size
            VisualizeField(sout, vishost, visport, u, "Solution",
                           Wx, Wy, Ww, Wh);
            if (product_sync)
            {
               // Recompute s = u_s / u.
               ComputeRatio(pmesh.GetNE(), us, u, s, u_bool_el, u_bool_dofs);
               VisualizeField(vis_s, vishost, visport, s, "Solution s",
                              Wx + Ww, Wy, Ww, Wh);
               VisualizeField(vis_us, vishost, visport, us, "Solution u_s",
                              Wx + 2*Ww, Wy, Ww, Wh);
            }
         }

         if (visit)
         {
            dc->SetCycle(ti);
            dc->SetTime(t);
            dc->Save();
         }
      }
   }
#ifdef REMHOS_USE_CALIPER
   CALI_CXX_MARK_LOOP_END(mainloop);
#endif

#ifdef REMHOS_USE_CALIPER
   adiak::value("steps", ti_total);
   adiak::value("repeated_steps", ti_total-ti);
#endif

   int steps = ti_total;
   switch (ode_solver_type)
   {
   case 2: steps *= 2; break;
   case 3: steps *= 3; break;
   case 4: steps *= 4; break;
   case 6: steps *= 6; break;
   }
   adv.PrintTimingData(steps);

   if (dt_control != TimeStepControl::FixedTimeStep && myid == 0)
   {
      cout << "Total time steps: " << ti_total
           << " (" << ti_total-ti << " repeated)." << endl;
   }

   // Move to the final mesh position.
   // (use t instead of t_final in case we're taking at most max_tsteps steps).
   if (exec_mode == 1)
   {
      add(x0, t, v_gf, x);
      // Reset precomputed geometric data.
      pmesh.DeleteGeometricFactors();
   }

   // Print the final meshes and solution.
   if (save_meshes_and_solution)
   {
      ofstream meshHO("meshHO_final.mesh");
      meshHO.precision(precision);
      pmesh.PrintAsOne(meshHO);
      if (subcell_mesh)
      {
         ofstream meshLO("meshLO_final.mesh");
         meshLO.precision(precision);
         subcell_mesh->PrintAsOne(meshLO);
      }
      ofstream sltn("sltn_final.gf");
      sltn.precision(precision);
      u.SaveAsOne(sltn);
   }

   // Check for mass conservation.
   double mass_u_loc = 0.0, mass_us_loc = 0.0;
   if (exec_mode == 1)
   {
      // Using lumped diagonal for mass conservation.
      if (!pa)
      {
         ml.BilinearForm::operator=(0.0);
         ml.Assemble();
         lumpedM.HostRead();
         ml.SpMat().GetDiag(lumpedM);
      }
      else
      {
         ParBilinearForm m(&pfes);
         m.AddDomainIntegrator(new MassIntegrator);
         m.Assemble();
         Vector ones(m.Height());
         ones = 1.0;
         m.Mult(ones, lumpedM);
      }
      mass_u_loc = lumpedM * u;
      if (product_sync) { mass_us_loc = lumpedM * us; }
   }
   else
   {
      mass_u_loc = masses * u;
      if (product_sync) { mass_us_loc = masses * us; }
   }
   double mass_u, mass_us = 0.0;
   MPI_Allreduce(&mass_u_loc, &mass_u, 1, MPI_DOUBLE, MPI_SUM, comm);
   final_mass_u = mass_u;
   const double umax_loc = u.Max();
   MPI_Allreduce(&umax_loc, &u_max, 1, MPI_DOUBLE, MPI_MAX, comm);
   if (product_sync)
   {
      ComputeRatio(pmesh.GetNE(), us, u, s, u_bool_el, u_bool_dofs);
      const double s_max_loc = s.Max();
      MPI_Allreduce(&mass_us_loc, &mass_us, 1, MPI_DOUBLE, MPI_SUM, comm);
      MPI_Allreduce(&s_max_loc, &s_max, 1, MPI_DOUBLE, MPI_MAX, comm);
   }
   if (myid == 0)
   {
      cout << setprecision(10)
           << "Final mass u:  " << mass_u << endl
           << "Max value u:   " << u_max << endl << setprecision(6)
           << "Mass loss u:   " << abs(mass0_u - mass_u) << endl;
      if (product_sync)
      {
         cout << setprecision(10)
              << "Final mass us: " << mass_us << endl
              << "Max value s:   " << s_max << endl << setprecision(6)
              << "Mass loss us:  " << abs(mass0_us - mass_us) << endl;
      }
   }

   // Compute errors, if the initial condition is equal to the final solution
   if (problem_num == 4) // solid body rotation
   {
      double err = u.ComputeLpError(1., u0);
      if (myid == 0) { cout << "L1-error: " << err << "." << endl; }
   }
   else if (problem_num == 7)
   {
      FunctionCoefficient u_ex(inflow_function);
      double e1 = u.ComputeLpError(1., u_ex);
      double e2 = u.ComputeLpError(2., u_ex);
      double eInf = u.ComputeLpError(numeric_limits<double>::infinity(), u_ex);
      if (myid == 0)
      {
         cout << "L1-error: " << e1 << "." << endl;

         // write output
         ofstream file("errors.txt", ios_base::app);

         if (!file)
         {
            MFEM_ABORT("Error opening file.");
         }
         else
         {
            ostringstream strs;
            strs << e1 << " " << e2 << " " << eInf << "\n";
            string str = strs.str();
            file << str;
            file.close();
         }
      }
   }

   if (smth_indicator && save_meshes_and_solution)
   {
      // Print the values of the smoothness indicator.
      ParGridFunction si_val;
      smth_indicator->ComputeSmoothnessIndicator(u, si_val);
      {
         ofstream smth("si_final.gf");
         smth.precision(precision);
         si_val.SaveAsOne(smth);
      }
   }

   // Free the used memory.
   delete mono_solver;
   delete fct_solver;
   delete smth_indicator;
   delete lo_solver;
   delete ho_solver;

   delete ode_solver;
   delete mesh_fec;
   delete lom.pk;
   delete dc;

   if (use_subcell_RD)
   {
      delete subcell_mesh;
      delete fec_sub;
      delete pfes_sub;
      delete xsub;
      delete lom.SubFes0;
      delete lom.SubFes1;
      delete lom.VolumeTerms;
   }
#ifdef REMHOS_USE_CALIPER
   adiak::fini();
   calimgr.flush();
#endif

#ifdef REMHOS_USE_DEVICE_UMPIRE
   if (myid == 0)
   {
      cout << "Umpire device memory pool size: " << dev_pool_size << " GB" << endl;
      cout << "Umpire device memory high water mark: " << getDeviceMemoryHighWatermark() << " GB" << endl;
#ifdef REMHOS_USE_CALIPER
      adiak::value("umpire_device_pool_size", dev_pool_size);
      adiak::value("umpire_device_high_water_mark", getDeviceMemoryHighWatermark());
#endif
   }
#endif
   if (verify_numerics && myid == 0) { cout << "Numerics verification: PASS" << endl; }
   return 0;
}

AdvectionOperator::AdvectionOperator(const Array<int> &offsets,
                                     BilinearForm &Mbf_,
                                     BilinearForm &_ml, Vector &_lumpedM,
                                     ParBilinearForm &Kbf_,
                                     ParBilinearForm &M_HO_, ParBilinearForm &K_HO_,
                                     GridFunction &pos, GridFunction *sub_pos,
                                     GridFunction &vel, GridFunction &sub_vel,
                                     Assembly &_asmbl,
                                     LowOrderMethod &_lom, DofInfo &_dofs,
                                     HOSolver *hos, LOSolver *los,
                                     FCTSolver *fct, MonolithicSolver *mos,
                                     bool gpu) :
   LimitedTimeDependentOperator(offsets.Last()), block_offsets(offsets),
   Mbf(Mbf_), ml(_ml), Kbf(Kbf_),
   M_HO(M_HO_), K_HO(K_HO_),
   lumpedM(_lumpedM),
   ones(lumpedM.Size()),
   start_mesh_pos(pos.Size()), start_submesh_pos(sub_vel.Size()),
   mesh_pos(pos), submesh_pos(sub_pos),
   mesh_vel(vel), submesh_vel(sub_vel),
   x_gf(Kbf.ParFESpace()),
   asmbl(_asmbl), lom(_lom), dofs(_dofs),
   ho_solver(hos), lo_solver(los), fct_solver(fct), mono_solver(mos),
   timer(M_HO.Size()), gpu_setup(gpu)
{
   if (ho_solver)  { ho_solver->timer  = &timer; }
   if (lo_solver)  { lo_solver->timer  = &timer; }
   if (fct_solver) { fct_solver->timer = &timer; }

   ones = 1.0;
}

void check_violation(const Vector &u_new,
                     const Vector &u_min, const Vector &u_max,
                     string info, double tol, const Array<bool> *active_dofs)
{
   const int size = u_new.Size();
   for (int i = 0; i < size; i++)
   {
      if (active_dofs && (*active_dofs)[i] == false) { continue; }

      if (u_new(i) + tol < u_min(i) || u_new(i) > u_max(i) + tol)
      {
         cout << info << " bounds violation: " << i << " "
              << u_min(i) << " " << u_new(i) << " " << u_max(i) << endl;
         cout << u_max(i) - u_new(i) << " " << u_new(i) - u_min(i) << endl;
         MFEM_ABORT("Aborted due to bounds violation.");
      }
   }
}

void check_violation(const Vector &u, double dt, const Vector &du_new,
                     const Vector &u_min, const Vector &u_max,
                     string info, double tol, const Array<bool> *active_dofs)
{
   const int size = u.Size();
   for (int i = 0; i < size; i++)
   {
      if (active_dofs && (*active_dofs)[i] == false) { continue; }

      const double u_new = u(i) + dt * du_new(i);
      if (u_new + tol < u_min(i) || u_new > u_max(i) + tol)
      {
         cout << info << " bounds violation: " << i << " "
              << u_min(i) << " " << u_new << " " << u_max(i) << endl;
         cout << u_max(i) - u_new << " " << u_new - u_min(i) << endl;
         MFEM_ABORT("Aborted due to bounds violation.");
      }
   }
}

void AdvectionOperator::MultUnlimited(const Vector &X, Vector &Y) const
{
   if (exec_mode == 1)
   {
      // Move the mesh positions.
      const double t = GetTime();
      add(start_mesh_pos, t, mesh_vel, mesh_pos);
      if (submesh_pos)
      {
         add(start_submesh_pos, t, submesh_vel, *submesh_pos);
      }
      // Reset precomputed geometric data.
      Mbf.FESpace()->GetMesh()->DeleteGeometricFactors();

      if (gpu_setup == false)
      {
         // Reassemble on the new mesh. Element contributions.
         // Currently needed to have the sparse matrices used by the LO methods.
         Mbf.BilinearForm::operator=(0.0);
         Mbf.Assemble();
         Kbf.BilinearForm::operator=(0.0);
         Kbf.Assemble(0);
      }

      timer.sw_L2inv.Start();
      M_HO.BilinearForm::operator=(0.0);
      M_HO.Assemble();
      timer.sw_L2inv.Stop();

      if (Mbf.GetAssemblyLevel() != AssemblyLevel::PARTIAL)
      {
         ml.BilinearForm::operator=(0.0);
         ml.Assemble();
         lumpedM.HostReadWrite();
         ml.SpMat().GetDiag(lumpedM);
      }
      else { M_HO.Mult(ones, lumpedM); }

      timer.sw_rhs.Start();
      K_HO.BilinearForm::operator=(0.0);
      K_HO.Assemble(0);
      timer.sw_rhs.Stop();

      if (lom.pk)
      {
         lom.pk->BilinearForm::operator=(0.0);
         lom.pk->Assemble();
      }

      if (gpu_setup == false)
      {
         // Face contributions.
         asmbl.bdrInt = 0.;
         Mesh *mesh = M_HO.FESpace()->GetMesh();
         const int dim = mesh->Dimension(), ne = mesh->GetNE();
         Array<int> bdrs, orientation;
         FaceElementTransformations *Trans;

         if (auto RD_ptr = dynamic_cast<const PAResidualDistribution*>(lo_solver))
         {
            RD_ptr->SampleVelocity(FaceType::Interior);
            RD_ptr->SampleVelocity(FaceType::Boundary);
            RD_ptr->SetupPA(FaceType::Interior);
            RD_ptr->SetupPA(FaceType::Boundary);
         }
         else
         {
            for (int k = 0; k < ne; k++)
            {
               if (dim == 1)      { mesh->GetElementVertices(k, bdrs); }
               else if (dim == 2) { mesh->GetElementEdges(k, bdrs, orientation); }
               else if (dim == 3) { mesh->GetElementFaces(k, bdrs, orientation); }

               for (int i = 0; i < dofs.numBdrs; i++)
               {
                  Trans = mesh->GetFaceElementTransformations(bdrs[i]);
                  asmbl.ComputeFluxTerms(k, i, Trans, lom);
               }
            }
         }
      }
   }

   // Needed because X and Y are allocated on the host by the ODESolver.
   X.Read(); Y.Read();

   const BlockVector block_X(const_cast<Vector&>(X), block_offsets);
   BlockVector block_Y(Y, block_offsets);
   const Vector &u = block_X.GetBlock(0);
   Vector &d_u = block_Y.GetBlock(0);

   if (mono_solver) { mono_solver->CalcSolution(u, d_u); }
   else if (fct_solver)
   {
      MFEM_VERIFY(ho_solver && lo_solver, "FCT requires HO and LO solvers.");

      ho_solver->CalcHOSolution(u, d_u);

      // Limiting is deferred to LimitMult()
   }
   else if (lo_solver)
   {
      lo_solver->CalcLOSolution(u, d_u);

      if (dt_control == TimeStepControl::LOBoundsError)
      {
         dofs.ComputeElementsMinMax(u, dofs.xe_min, dofs.xe_max, NULL, NULL);
         dofs.ComputeBounds(dofs.xe_min, dofs.xe_max, dofs.xi_min, dofs.xi_max);
         UpdateTimeStepEstimate(u, d_u, dofs.xi_min, dofs.xi_max);
      }
   }
   // The HO option must be last, since some LO solvers use the HO. Then if the
   // user only wants to run LO, this order will give him the LO solution.
   else if (ho_solver) { ho_solver->CalcHOSolution(u, d_u); }
   else { MFEM_ABORT("No solver was chosen."); }

   d_u.SyncAliasMemory(Y);

   // Remap the product field, if there is a product field.
   if (block_offsets.Size() > 2)
   {
      MFEM_VERIFY(exec_mode == 1, "Products are processed only in remap mode.");
      MFEM_VERIFY(dt_control == TimeStepControl::FixedTimeStep,
                  "Automatic time step is not implemented for product remap.");

      const Vector &us = block_X.GetBlock(1);
      Vector &d_us = block_Y.GetBlock(1);

      if (mono_solver) { mono_solver->CalcSolution(us, d_us); }
      else if (fct_solver)
      {
         MFEM_VERIFY(ho_solver && lo_solver, "FCT requires HO and LO solvers.");

         ho_solver->CalcHOSolution(us, d_us);

         // Limiting is deferred to LimitMult()
      }
      else if (lo_solver) { lo_solver->CalcLOSolution(us, d_us); }
      else if (ho_solver) { ho_solver->CalcHOSolution(us, d_us); }
      else { MFEM_ABORT("No solver was chosen."); }

      d_us.SyncAliasMemory(Y);
   }
}

void AdvectionOperator::ComputeMask(const Vector &x, Array<bool> &mask) const
{
   const int NE = Mbf.FESpace()->GetNE();
   Array<bool> bool_els;

   if (block_offsets.Size() <= 2)
   {
      // Only product fields must be masked
      mask.SetSize(x.Size());
      mask = true;
      return;
   }

   const BlockVector bx(const_cast<Vector&>(x), block_offsets);
   Array<bool> bool_dofs;
   ComputeBoolIndicators(NE, bx.GetBlock(0), bool_els, bool_dofs);

   // All DOFs must be active for consistency of update
   const int ndof_el = bx.GetBlock(0).Size() / NE;
   for (int k = 0; k < NE; k++)
   {
      if (!bool_els[k]) { continue; }

      bool dofs_active = true;
      for (int j = 0; j < ndof_el; j++)
      {
         if (!bool_dofs[j+ndof_el*k])
         {
            dofs_active = false;
            break;
         }
      }

      if (!dofs_active)
      {
         for (int j = 0; j < ndof_el; j++)
         {
            bool_dofs[j+ndof_el*k] = false;
         }
      }
   }

   // Apply the u mask to all product fields
   const int ndofs = bool_dofs.Size();
   const int ndim = block_offsets.Size() - 1;
   mask.SetSize(ndofs * ndim);
   for (int i = 0; i < ndofs; i++)
   {
      for (int d = 0; d < ndim; d++)
      {
         // Note that this puts a mask on the first field as well, meaning
         // that propagation in new elements will be through Forward Euler.
         mask[i+ndofs*d] = bool_dofs[i];
      }
   }
}

void AdvectionOperator::LimitMult(const Vector &X, Vector &Y) const
{
   // Needed because X and Y are allocated on the host by the ODESolver.
   X.Read(); Y.Read();

   const BlockVector block_X(const_cast<Vector&>(X), block_offsets);
   BlockVector block_Y(Y, block_offsets);
   const Vector &u = block_X.GetBlock(0);
   Vector &d_u = block_Y.GetBlock(0);

   if (fct_solver)
   {
      MFEM_VERIFY(ho_solver && lo_solver, "FCT requires HO and LO solvers.");

      x_gf = u;
      x_gf.ExchangeFaceNbrData();

      Vector du_HO(d_u), du_LO(u.Size());

      auto mba = dynamic_cast<MassBasedAvg *>(lo_solver);
      if (mba) { mba->SetHOSolution(du_HO); }
      lo_solver->CalcLOSolution(u, du_LO);

      dofs.ComputeElementsMinMax(u, dofs.xe_min, dofs.xe_max, NULL, NULL);
      dofs.ComputeBounds(dofs.xe_min, dofs.xe_max, dofs.xi_min, dofs.xi_max);

      if (verify_bounds)
      {
         check_violation(u, dt, du_LO, dofs.xi_min, dofs.xi_max,
                         "LimitMult LO u", 1e-12, nullptr);
      }

      fct_solver->CalcFCTSolution(x_gf, lumpedM, du_HO, du_LO,
                                  dofs.xi_min, dofs.xi_max, d_u);

      if (verify_bounds)
      {
         check_violation(u, dt, d_u, dofs.xi_min, dofs.xi_max,
                         "LimitMult FCT solution u", 1e-12, nullptr);
      }

      if (dt_control == TimeStepControl::LOBoundsError)
      {
         UpdateTimeStepEstimate(u, du_LO, dofs.xi_min, dofs.xi_max);
      }
   }

   d_u.SyncAliasMemory(Y);

   // Remap the product field, if there is a product field.
   if (block_offsets.Size() > 2)
   {
      MFEM_VERIFY(exec_mode == 1, "Products are processed only in remap mode.");
      MFEM_VERIFY(dt_control == TimeStepControl::FixedTimeStep,
                  "Automatic time step is not implemented for product remap.");

      const Vector &us = block_X.GetBlock(1);
      Vector &d_us = block_Y.GetBlock(1);

      if (fct_solver)
      {
         MFEM_VERIFY(ho_solver && lo_solver, "FCT requires HO and LO solvers.");

         x_gf = us;
         x_gf.ExchangeFaceNbrData();

         Vector d_us_HO(d_us), d_us_LO;

         if (fct_solver->NeedsLOProductInput())
         {
            d_us_LO.SetSize(us.Size());
            lo_solver->CalcLOSolution(us, d_us_LO);
         }

         const int size = Kbf.ParFESpace()->GetVSize();
         const int NE   = Kbf.ParFESpace()->GetNE();

         // Compute the ratio s = us_old / u_old, and old active dofs.
         Vector s(size);
         Array<bool> s_bool_el, s_bool_dofs;
         ComputeRatio(NE, us, u, s, s_bool_el, s_bool_dofs);
#ifdef REMHOS_FCT_PRODUCT_DEBUG
         const int myid = x_gf.ParFESpace()->GetMyRank();
         if (myid == 0) { std::cout << "      --- RK stage" << std::endl; }
         if (myid == 0) { std::cout << "      in:  "; }
         ComputeMinMaxS(s, s_bool_dofs, myid);
#endif

         // Bounds for s, based on the old values (and old active dofs).
         // This doesn't consider s values from the old inactive dofs, because
         // there were no bounds restriction on them at the previous time step.
         dofs.ComputeElementsMinMax(s, dofs.xe_min, dofs.xe_max,
                                    &s_bool_el, &s_bool_dofs);
         dofs.ComputeBounds(dofs.xe_min, dofs.xe_max,
                            dofs.xi_min, dofs.xi_max, &s_bool_el);

         // Evolve u and get the new active dofs.
         Vector u_new(size);
         add(1.0, u, dt, d_u, u_new);
         Array<bool> s_bool_el_new, s_bool_dofs_new;
         ComputeBoolIndicators(NE, u_new, s_bool_el_new, s_bool_dofs_new);

         fct_solver->CalcFCTProduct(x_gf, lumpedM, d_us_HO, d_us_LO,
                                    dofs.xi_min, dofs.xi_max,
                                    u_new,
                                    s_bool_el_new, s_bool_dofs_new, d_us);

#ifdef REMHOS_FCT_PRODUCT_DEBUG
         Vector us_new(size), s_new(size);
         add(1.0, us, dt, d_us, us_new);
         if (myid == 0) { std::cout << "      out: "; }
         ComputeRatio(NE, us_new, u_new, s_new, s_bool_el_new, s_bool_dofs_new);
         ComputeMinMaxS(s_new, s_bool_dofs_new, myid);
#endif
      }

      d_us.SyncAliasMemory(Y);
   }
}

void AdvectionOperator::PrintTimingData(int steps) const
{
   const MPI_Comm com = M_HO.ParFESpace()->GetComm();
   const int myid = M_HO.ParFESpace()->GetMyRank();

   auto ho  = dynamic_cast<LocalInverseHOSolver *>(ho_solver);
   auto lo  = dynamic_cast<MassBasedAvg *>(lo_solver);
   auto fct = dynamic_cast<ClipScaleSolver *>(fct_solver);
   if (!ho || !lo || !fct) { return; }

   double my_rt[5], T[5];
   my_rt[0] = timer.sw_rhs.RealTime();
   my_rt[1] = timer.sw_L2inv.RealTime();
   my_rt[2] = timer.sw_LO.RealTime();
   my_rt[3] = timer.sw_FCT.RealTime();
   my_rt[4] = my_rt[0] + my_rt[2] + my_rt[3];
   MPI_Reduce(my_rt, T, 5, MPI_DOUBLE, MPI_MAX, 0, com);

   const HYPRE_BigInt dofs_steps = M_HO.ParFESpace()->GlobalVSize() * steps;

   if (myid == 0)
   {
      std::cout << "---" << std::endl;
      std::cout << "RHS   kernel time: " << T[0] << std::endl
                << "L2inv kernel time: " << T[1] << std::endl
                << "LO    kernel time: " << T[2] << std::endl
                << "FCT   kernel time: " << T[3] << std::endl
                << "Total kernel time: " << T[4] << std::endl;
      std::cout << "---" << std::endl;
      std::cout << "FOM RHS: " << 1e-6 * dofs_steps / T[0] << std::endl
                << "FOM INV: " << 1e-6 * dofs_steps / T[1] << std::endl
                << "FOM LO:  " << 1e-6 * dofs_steps / T[2] << std::endl
                << "FOM FCT: " << 1e-6 * dofs_steps / T[3] << std::endl
                << "FOM:     " << 1e-6 * dofs_steps / T[4] << std::endl;
      std::cout << "(megadofs x time steps / second)\n---" << std::endl;
#ifdef REMHOS_USE_CALIPER
      adiak::value("rhs", T[0]);
      adiak::value("l2inv", T[1]);
      adiak::value("lo", T[2]);
      adiak::value("fct", T[3]);
      adiak::value("total_time", T[4]);
      adiak::value("fom_rhs", 1e-6 * dofs_steps / T[0]);
      adiak::value("fom_inv", 1e-6 * dofs_steps / T[1]);
      adiak::value("fom_lo", 1e-6 * dofs_steps / T[2]);
      adiak::value("fom_fct", 1e-6 * dofs_steps / T[3]);
      adiak::value("fom", 1e-6 * dofs_steps / T[4]);
#endif
   }
}

void AdvectionOperator::UpdateTimeStepEstimate(const Vector &x,
                                               const Vector &dx,
                                               const Vector &x_min,
                                               const Vector &x_max) const
{
   if (dt_control == TimeStepControl::FixedTimeStep) { return; }

   // x_min <= x + dt * dx <= x_max.
   int n = x.Size();
   const double eps = 1e-12;
   double dt = numeric_limits<double>::infinity();
   x_min.HostRead(), x_max.HostRead(), x.HostRead(), dx.HostRead();

   for (int i = 0; i < n; i++)
   {
      if (dx(i) > eps)
      {
         dt = fmin(dt, (x_max(i) - x(i)) / dx(i) );
      }
      else if (dx(i) < -eps)
      {
         dt = fmin(dt, (x_min(i) - x(i)) / dx(i) );
      }
   }

   MPI_Allreduce(MPI_IN_PLACE, &dt, 1, MPI_DOUBLE, MPI_MIN,
                 Kbf.ParFESpace()->GetComm());

   dt_est = fmin(dt_est, dt);
   dt_ratio = fmin(dt_ratio, (GetDt() != 0.)?(dt / GetDt()):(0.));
}

void apply_mesh_motion(ParGridFunction &x, Vector &x0, GridFunction &v_gf,
                     double dt, double t_final, bool gpu)
{
   ParFiniteElementSpace &mesh_pfes = *x.ParFESpace();
   const int dim = mesh_pfes.GetVDim();

   const int prob_exec = problem_num % 20;
   const bool taylor_green =
      prob_exec == 10 || (prob_exec >= 12 && prob_exec <= 17);
   double t = 0.0;
   if (gpu && taylor_green &&
       mesh_pfes.GetOrdering() == Ordering::byNODES &&
       (dim == 2 || dim == 3))
   {
      const int ndofs = mesh_pfes.GetNDofs();
      x.UseDevice(true);
      x0.UseDevice(true);
      v_gf.UseDevice(true);

      real_t *X = x.ReadWrite();
      const real_t bmin[3] = { bb_min[0], bb_min[1],
                               (dim == 3) ? bb_min[2] : 0.0 };
      const real_t bmax[3] = { bb_max[0], bb_max[1],
                               (dim == 3) ? bb_max[2] : 1.0 };

      while (t < t_final)
      {
         const real_t dt_step = std::min(dt, t_final - t);
         if (dt_step <= 0.0) { break; }

         mfem::forall(ndofs, [=] MFEM_HOST_DEVICE (int i)
         {
            const real_t x_loc[3] = { X[i], X[ndofs + i],
                                      (dim == 3) ? X[2 * ndofs + i] : 0.0 };
            real_t v_loc[3];
            velocity_function_gpu(prob_exec, dim, x_loc, bmin, bmax, v_loc);
            X[i] += dt_step * v_loc[0];
            X[ndofs + i] += dt_step * v_loc[1];
            if (dim == 3) { X[2 * ndofs + i] += dt_step * v_loc[2]; }
         });

         t += dt_step;
      }
   }
   else
   {
      ParGridFunction v(&mesh_pfes);
      VectorFunctionCoefficient vcoeff(dim, velocity_function);
      v.ProjectCoefficient(vcoeff);

      while (t < t_final)
      {
         const double dt_step = std::min(dt, t_final - t);
         if (dt_step <= 0.0) { break; }

         // Move the mesh nodes.
         x.Add(dt_step, v);
         t += dt_step;
         // Update the node velocities.
         v.ProjectCoefficient(vcoeff);
      }
   }

   // Pseudotime velocity.
   add(x, -1.0, x0, v_gf);

   // Return the mesh to the initial configuration.
   x = x0;
}

MFEM_HOST_DEVICE inline void velocity_function_gpu(int prob_exec, int dim,
                                                   const real_t x[3],
                                                   const real_t bmin[3],
                                                   const real_t bmax[3],
                                                   real_t v[3])
{
   v[0] = 0.0;
   v[1] = 0.0;
   v[2] = 0.0;

   switch (prob_exec)
   {
      case 10:
      case 12:
      case 13:
      case 14:
      case 15:
      case 16:
      case 17:
      {
         // Taylor-Green deformation used for mesh motion in remap tests.
         const real_t pi = 3.14159265358979323846;
         const real_t X0 = (x[0] - bmin[0]) / (bmax[0] - bmin[0]);
         const real_t X1 = (x[1] - bmin[1]) / (bmax[1] - bmin[1]);
         v[0] =  sin(pi * X0) * cos(pi * X1);
         v[1] = -cos(pi * X0) * sin(pi * X1);
         if (dim == 3)
         {
            const real_t X2 = (x[2] - bmin[2]) / (bmax[2] - bmin[2]);
            const real_t c2 = cos(pi * X2);
            v[0] *= c2;
            v[1] *= c2;
         }
         break;
      }
   }
}

// Velocity coefficient
void velocity_function(const Vector &x, Vector &v)
{
   int dim = x.Size();

   // map to the reference [-1,1] domain
   Vector X(dim);
   for (int i = 0; i < dim; i++)
   {
      double center = (bb_min[i] + bb_max[i]) * 0.5;
      X(i) = 2 * (x(i) - center) / (bb_max[i] - bb_min[i]);
   }

   int ProbExec = problem_num % 20;

   switch (ProbExec)
   {
      case 0:
      {
         // Translations in 1D, 2D, and 3D
         switch (dim)
         {
            case 1: v(0) = 1.0; break;
            case 2: v(0) = sqrt(2./3.); v(1) = sqrt(1./3.); break;
            case 3: v(0) = sqrt(3./6.); v(1) = sqrt(2./6.); v(2) = sqrt(1./6.);
               break;
         }
         break;
      }
      case 1:
      case 2:
      case 4:
      {
         // Clockwise rotation in 2D around the origin
         const double w = M_PI/2;
         switch (dim)
         {
            case 1: v(0) = 1.0; break;
            case 2: v(0) = -w*X(1); v(1) = w*X(0); break;
            case 3: v(0) = -w*X(1); v(1) = w*X(0); v(2) = 0.0; break;
         }
         break;
      }
      case 3:
      {
         // Clockwise twisting rotation in 2D around the origin
         const double w = M_PI/2;
         double d = max((X(0)+1.)*(1.-X(0)),0.) * max((X(1)+1.)*(1.-X(1)),0.);
         d = d*d;
         switch (dim)
         {
            case 1: v(0) = 1.0; break;
            case 2: v(0) = d*w*X(1); v(1) = -d*w*X(0); break;
            case 3: v(0) = d*w*X(1); v(1) = -d*w*X(0); v(2) = 0.0; break;
         }
         break;
      }
      case 5:
      {
         switch (dim)
         {
            case 1: v(0) = 1.0; break;
            case 2: v(0) = 1.0; v(1) = 1.0; break;
            case 3: v(0) = 1.0; v(1) = 1.0; v(2) = 1.0; break;
         }
         break;
      }
      case 6:
      case 7:
      {
         switch (dim)
         {
            case 1: v(0) = 1.0; break;
            case 2: v(0) = x(1); v(1) = -x(0); break;
            case 3: v(0) = x(1); v(1) = -x(0); v(2) = 0.0; break;
         }
         break;
      }
      case 11:
      {
         // Gresho deformation used for mesh motion in remap tests.
         const double r = sqrt(x(0)*x(0) + x(1)*x(1));
         if (r < 0.2)
         {
            v(0) =  5.0 * x(1);
            v(1) = -5.0 * x(0);
         }
         else if (r < 0.4)
         {
            v(0) =  2.0 * x(1) / r - 5.0 * x(1);
            v(1) = -2.0 * x(0) / r + 5.0 * x(0);
         }
         else { v = 0.0; }
         break;
      }
      case 10:
      case 12:
      case 13:
      case 14:
      case 15:
      case 16:
      case 17:
      {
         // Taylor-Green deformation used for mesh motion in remap tests.

         // Map [-1,1] to [0,1].
         for (int d = 0; d < dim; d++) { X(d) = X(d) * 0.5 + 0.5; }

         if (dim == 1) { MFEM_ABORT("Not implemented."); }
         v(0) =  sin(M_PI*X(0)) * cos(M_PI*X(1));
         v(1) = -cos(M_PI*X(0)) * sin(M_PI*X(1));
         if (dim == 3)
         {
            v(0) *= cos(M_PI*X(2));
            v(1) *= cos(M_PI*X(2));
            v(2) = 0.0;
         }
         break;
      }
   }
}

double box(std::pair<double,double> p1, std::pair<double,double> p2,
           double theta,
           std::pair<double,double> origin, double x, double y)
{
   double xmin=p1.first;
   double xmax=p2.first;
   double ymin=p1.second;
   double ymax=p2.second;
   double ox=origin.first;
   double oy=origin.second;

   double pi = M_PI;
   double s=std::sin(theta*pi/180);
   double c=std::cos(theta*pi/180);

   double xn=c*(x-ox)-s*(y-oy)+ox;
   double yn=s*(x-ox)+c*(y-oy)+oy;

   if (xn>xmin && xn<xmax && yn>ymin && yn<ymax)
   {
      return 1.0;
   }
   else
   {
      return 0.0;
   }
}

double box3D(double xmin, double xmax, double ymin, double ymax, double zmin,
             double zmax, double theta, double ox, double oy, double x,
             double y, double z)
{
   double pi = M_PI;
   double s=std::sin(theta*pi/180);
   double c=std::cos(theta*pi/180);

   double xn=c*(x-ox)-s*(y-oy)+ox;
   double yn=s*(x-ox)+c*(y-oy)+oy;

   if (xn>xmin && xn<xmax && yn>ymin && yn<ymax && z>zmin && z<zmax)
   {
      return 1.0;
   }
   else
   {
      return 0.0;
   }
}

double get_cross(double rect1, double rect2)
{
   double intersection=rect1*rect2;
   return rect1+rect2-intersection; //union
}

double ring(double rin, double rout, Vector c, Vector y)
{
   double r = 0.;
   int dim = c.Size();
   if (dim != y.Size())
   {
      mfem_error("Origin vector and variable have to be of the same size.");
   }
   for (int i = 0; i < dim; i++)
   {
      r += pow(y(i)-c(i), 2.);
   }
   r = sqrt(r);
   if (r>rin && r<rout)
   {
      return 1.0;
   }
   else
   {
      return 0.0;
   }
}

// Initial condition: lua function or hard-coded functions
double u0_function(const Vector &x)
{
   int dim = x.Size();

   // map to the reference [-1,1] domain
   Vector X(dim);
   for (int i = 0; i < dim; i++)
   {
      double center = (bb_min[i] + bb_max[i]) * 0.5;
      X(i) = 2 * (x(i) - center) / (bb_max[i] - bb_min[i]);
   }

   int ProbExec = problem_num % 10;

   switch (ProbExec)
   {
      case 0:
      case 1:
      {
         switch (dim)
         {
            case 1:
               return exp(-40.*pow(X(0)-0.5,2));
            case 2:
            case 3:
            {
               double rx = 0.45, ry = 0.25, cx = 0., cy = -0.2, w = 10.;
               if (dim == 3)
               {
                  const double s = (1. + 0.25*cos(2*M_PI*X(2)));
                  rx *= s;
                  ry *= s;
               }
               return ( erfc(w*(X(0)-cx-rx))*erfc(-w*(X(0)-cx+rx)) *
                        erfc(w*(X(1)-cy-ry))*erfc(-w*(X(1)-cy+ry)) )/16;
            }
         }
      }
      case 2:
      {
         double x_ = X(0), y_ = X(1), rho, phi;
         rho = hypot(x_, y_);
         phi = atan2(y_, x_);
         return pow(sin(M_PI*rho),2)*sin(3*phi);
      }
      case 3:
      {
         return .5*(sin(M_PI*X(0))*sin(M_PI*X(1)) + 1.);
      }
      case 4:
      {
         double scale = 0.0225;
         double coef = (0.5/sqrt(scale));
         double slit = (X(0) <= -0.05) || (X(0) >= 0.05) || (X(1) >= 0.7);
         double cone = coef * sqrt(pow(X(0), 2.) + pow(X(1) + 0.5, 2.));
         double hump = coef * sqrt(pow(X(0) + 0.5, 2.) + pow(X(1), 2.));

         return (slit && ((pow(X(0),2.) + pow(X(1)-.5,2.))<=4.*scale)) ? 1. : 0.
                + (1. - cone) * (pow(X(0), 2.) + pow(X(1)+.5, 2.) <= 4.*scale)
                + .25 * (1. + cos(M_PI*hump))
                * ((pow(X(0)+.5, 2.) + pow(X(1), 2.)) <= 4.*scale);
      }
      case 5:
      {
         Vector y(dim);
         for (int i = 0; i < dim; i++) { y(i) = 50. * (x(i) + 1.); }

         if (dim==1)
         {
            mfem_error("This test is not supported in 1D.");
         }
         else if (dim==2)
         {
            std::pair<double, double> p1;
            std::pair<double, double> p2;
            std::pair<double, double> origin;

            // cross
            p1.first=14.; p1.second=3.;
            p2.first=17.; p2.second=26.;
            origin.first = 15.5;
            origin.second = 11.5;
            double rect1=box(p1,p2,-45.,origin,y(0),y(1));
            p1.first=7.; p1.second=10.;
            p2.first=32.; p2.second=13.;
            double rect2=box(p1,p2,-45.,origin,y(0),y(1));
            double cross=get_cross(rect1,rect2);
            // rings
            Vector c(dim);
            c(0) = 40.; c(1) = 40;
            double ring1 = ring(7., 10., c, y);
            c(1) = 20.;
            double ring2 = ring(3., 7., c, y);

            return cross + ring1 + ring2;
         }
         else
         {
            // cross
            double rect1 = box3D(7.,32.,10.,13.,10.,13.,-45.,15.5,11.5,
                                 y(0),y(1),y(2));
            double rect2 = box3D(14.,17.,3.,26.,10.,13.,-45.,15.5,11.5,
                                 y(0),y(1),y(2));
            double rect3 = box3D(14.,17.,10.,13.,3.,26.,-45.,15.5,11.5,
                                 y(0),y(1),y(2));

            double cross = get_cross(get_cross(rect1, rect2), rect3);

            // rings
            Vector c1(dim), c2(dim);
            c1(0) = 40.; c1(1) = 40; c1(2) = 40.;
            c2(0) = 40.; c2(1) = 20; c2(2) = 20.;

            double shell1 = ring(7., 10., c1, y);
            double shell2 = ring(3., 7., c2, y);

            double dom2 = cross + shell1 + shell2;

            // cross
            rect1 = box3D(2.,27.,30.,33.,30.,33.,0.,0.,0.,y(0),y(1),y(2));
            rect2 = box3D(9.,12.,23.,46.,30.,33.,0.,0.,0.,y(0),y(1),y(2));
            rect3 = box3D(9.,12.,30.,33.,23.,46.,0.,0.,0.,y(0),y(1),y(2));

            cross = get_cross(get_cross(rect1, rect2), rect3);

            double ball1 = ring(0., 7., c1, y);
            double ball2 = ring(0., 3., c2, y);
            double shell3 = ring(7., 10., c2, y);

            double dom3 = cross + ball1 + ball2 + shell3;

            double dom1 = 1. - get_cross(dom2, dom3);

            return dom1 + 2.*dom2 + 3.*dom3;
         }
      }
      case 6:
      {
         double r = x.Norml2();
         if (r >= 0.15 && r < 0.45) { return 1.; }
         else if (r >= 0.55 && r < 0.85)
         {
            return pow(cos(10.*M_PI * (r - 0.7) / 3.), 2.);
         }
         else { return 0.; }
      }
      case 7:
      {
         double r = x.Norml2();
         double a = 0.5, b = 3.e-2, c = 0.1;
         return 0.25*(1.+tanh((r+c-a)/b))*(1.-tanh((r-c-a)/b));
      }
   }
   return 0.0;
}

double s0_function(const Vector &x)
{
   // Simple nonlinear function.
   return 2.0 + sin(2*M_PI * x(0)) * sin(2*M_PI * x(1));
}

double inflow_function(const Vector &x)
{
   double r = x.Norml2();
   if ((problem_num % 10) == 6 && x.Size() == 2)
   {
      if (r >= 0.15 && r < 0.45) { return 1.; }
      else if (r >= 0.55 && r < 0.85)
      {
         return pow(cos(10.*M_PI * (r - 0.7) / 3.), 2.);
      }
      else { return 0.; }
   }
   else if ((problem_num % 10) == 7)
   {
      double a = 0.5, b = 3.e-2, c = 0.1;
      return 0.25*(1.+tanh((r+c-a)/b))*(1.-tanh((r-c-a)/b));
   }
   else { return 0.0; }
}

void setupCaliper()
{
#ifdef REMHOS_USE_CALIPER
#ifdef HAVE_MPI
   cali_mpi_init();
#endif

   cali_config_preset("CALI_LOG_VERBOSITY", "0");
   cali_config_preset("CALI_CALIPER_ATTRIBUTE_DEFAULT_SCOPE", "process");

   //cali_set_global_string_byname("rem.git_vers", GIT_VERS);
   //cali_set_global_string_byname("rem.git_hash", GIT_HASH);
#endif
}
