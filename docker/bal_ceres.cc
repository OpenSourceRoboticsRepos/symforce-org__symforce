// Ceres baseline on a BAL problem: same residual, start and settings as the Caspar run.
// Usage: bal_ceres problem.bin cuda_cgnr|cpu_cgnr|cpu_schur out_prefix [threads] [max_seconds]
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include <ceres/ceres.h>
#include <ceres/rotation.h>

struct Reprojection {
  Reprojection(double u, double v) : u(u), v(v) {}
  template <typename T>
  bool operator()(const T* cam, const T* pt, T* res) const {
    T p[3];
    ceres::AngleAxisRotatePoint(cam, pt, p);
    const T x = -(p[0] + cam[3]) / (p[2] + cam[5]);
    const T y = -(p[1] + cam[4]) / (p[2] + cam[5]);
    const T r2 = x * x + y * y;
    const T s = cam[6] * (1.0 + r2 * (cam[7] + cam[8] * r2));
    res[0] = s * x - u;
    res[1] = s * y - v;
    return true;
  }
  double u, v;
};

template <typename T>
std::vector<T> Read(std::ifstream& in, size_t n) {
  std::vector<T> out(n);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * sizeof(T)));
  return out;
}

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  std::ifstream in(argv[1], std::ios::binary);
  const auto dims = Read<int64_t>(in, 3);
  const size_t nc = dims[0], np = dims[1], no = dims[2];
  const auto cam_ids = Read<int32_t>(in, no);
  const auto pt_ids = Read<int32_t>(in, no);
  const auto pixels = Read<double>(in, 2 * no);
  auto cams = Read<double>(in, 9 * nc);
  auto pts = Read<double>(in, 3 * np);
  if (!in) return 3;

  ceres::Problem problem;
  for (size_t i = 0; i < no; ++i) {
    problem.AddResidualBlock(new ceres::AutoDiffCostFunction<Reprojection, 2, 9, 3>(
                                 new Reprojection(pixels[2 * i], pixels[2 * i + 1])),
                             nullptr, &cams[9 * cam_ids[i]], &pts[3 * pt_ids[i]]);
  }
  const std::string mode = argv[2];
  ceres::Solver::Options opt;
  opt.max_num_iterations = 100;
  opt.initial_trust_region_radius = 100;
  opt.eta = 1e-3;
  opt.max_linear_solver_iterations = 20;
  opt.num_threads = argc > 4 ? std::stoi(argv[4]) : 2;
  opt.max_solver_time_in_seconds = argc > 5 ? std::stod(argv[5]) : 300;
  opt.logging_type = ceres::SILENT;
  if (mode == "cpu_schur") {
    opt.linear_solver_type = ceres::ITERATIVE_SCHUR;
    opt.preconditioner_type = ceres::SCHUR_JACOBI;
  } else {
    opt.linear_solver_type = ceres::CGNR;
    opt.preconditioner_type = ceres::JACOBI;
    if (mode == "cuda_cgnr") opt.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
  }
  ceres::Solver::Summary summary;
  ceres::Solve(opt, &problem, &summary);
  std::printf("%s\n", summary.FullReport().c_str());

  const std::string prefix = argv[3];
  std::ofstream csv(prefix + ".csv");
  csv.precision(12);
  csv << "iteration,cost,time_s,cg_iterations,accepted\n";
  for (const auto& it : summary.iterations) {
    csv << it.iteration << ',' << it.cost << ',' << it.cumulative_time_in_seconds << ','
        << it.linear_solver_iterations << ',' << it.step_is_successful << '\n';
  }
  std::ofstream out(prefix + ".params", std::ios::binary);
  out.write(reinterpret_cast<const char*>(cams.data()), static_cast<std::streamsize>(cams.size() * 8));
  out.write(reinterpret_cast<const char*>(pts.data()), static_cast<std::streamsize>(pts.size() * 8));
  return summary.IsSolutionUsable() ? 0 : 1;
}
