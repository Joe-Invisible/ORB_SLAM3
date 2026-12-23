// Checks the zero-mean bias priors of the IMU initialization
// (EdgePriorAcc, EdgePriorGyro): their Jacobians against finite differences,
// and that optimizing a prior alone brings the bias back to the prior.

#include <iostream>

#include "G2oTypes.h"
#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/jacobian_workspace.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/sparse_optimizer.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_eigen.h"

namespace
{

const Eigen::Vector3f kPrior(0.01f, -0.02f, 0.03f);
const Eigen::Vector3d kBias(0.97, 0.41, 0.06);

template <typename Edge>
bool JacobianMatchesFiniteDifferences()
{
    typename Edge::VertexXiType vertex;
    vertex.setEstimate(kBias);

    Edge edge(kPrior);
    edge.setVertex(0, &vertex);
    edge.computeError();
    const Eigen::Vector3d error = edge.error();

    // The Jacobian is stored in a workspace that the optimizer normally owns.
    g2o::JacobianWorkspace workspace;
    workspace.updateSize(&edge);
    workspace.allocate();
    static_cast<g2o::OptimizableGraph::Edge&>(edge).linearizeOplus(workspace);
    const Eigen::Matrix3d analytic = edge.jacobianOplusXi();

    const double step = 1e-6;
    Eigen::Matrix3d numeric;
    for(int i = 0; i < 3; ++i)
    {
        Eigen::Vector3d update = Eigen::Vector3d::Zero();
        update(i) = step;
        vertex.setEstimate(kBias);
        vertex.oplus(update.data());
        edge.computeError();
        numeric.col(i) = (edge.error() - error) / step;
    }

    return (analytic - numeric).norm() < 1e-6;
}

template <typename Edge>
bool OptimizationReachesPrior()
{
    g2o::SparseOptimizer optimizer;
    auto* linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();
    auto* blockSolver = new g2o::BlockSolverX(linearSolver);
    optimizer.setAlgorithm(new g2o::OptimizationAlgorithmLevenberg(blockSolver));

    auto* vertex = new typename Edge::VertexXiType();
    vertex->setId(0);
    vertex->setEstimate(kBias);
    optimizer.addVertex(vertex);

    // The information of the accelerometer prior in VIBA 1.
    Edge* edge = new Edge(kPrior);
    edge->setVertex(0, vertex);
    edge->setInformation(1e5 * Eigen::Matrix3d::Identity());
    optimizer.addEdge(edge);

    optimizer.initializeOptimization();
    optimizer.optimize(20);
    return (vertex->estimate() - kPrior.cast<double>()).norm() < 1e-6;
}

bool Report(const char* name, bool passed)
{
    std::cout << (passed ? "PASS " : "FAIL ") << name << std::endl;
    return passed;
}

} // namespace

int main()
{
    bool passed = true;
    passed &= Report("acc prior Jacobian", JacobianMatchesFiniteDifferences<ORB_SLAM3::EdgePriorAcc>());
    passed &= Report("gyro prior Jacobian", JacobianMatchesFiniteDifferences<ORB_SLAM3::EdgePriorGyro>());
    passed &= Report("acc prior optimization", OptimizationReachesPrior<ORB_SLAM3::EdgePriorAcc>());
    passed &= Report("gyro prior optimization", OptimizationReachesPrior<ORB_SLAM3::EdgePriorGyro>());
    return passed ? 0 : 1;
}
