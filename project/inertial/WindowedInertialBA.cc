#include "WindowedInertialBA.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>

#include "Thirdparty/g2o/g2o/core/block_solver.h"
#include "Thirdparty/g2o/g2o/core/optimization_algorithm_levenberg.h"
#include "Thirdparty/g2o/g2o/core/robust_kernel_impl.h"
#include "Thirdparty/g2o/g2o/core/sparse_optimizer.h"
#include "Thirdparty/g2o/g2o/solvers/linear_solver_eigen.h"
#include "Thirdparty/g2o/g2o/types/types_sba.h"

namespace ORB_SLAM3
{
namespace
{

// 95 % chi-square thresholds, as in Optimizer::FullInertialBA.
const double kHuberMono = std::sqrt(5.991);
const double kVisualChi2Threshold = 5.991;

// Tolerance of the fixed gauge distance, relative to the distance.
const double kGaugeRelativeSigma = 1e-4;

// Keeps the distance of a body position to a fixed origin.
class EdgeGaugeDistance : public g2o::BaseUnaryEdge<1, double, VertexPose>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    explicit EdgeGaugeDistance(const Eigen::Vector3d& origin) : mOrigin(origin) {}

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void computeError() override
    {
        const VertexPose* pose = static_cast<const VertexPose*>(_vertices[0]);
        _error(0) = (pose->estimate().twb - mOrigin).norm() - _measurement;
    }

    void linearizeOplus() override
    {
        // VertexPose updates the position in the body frame: twb += Rwb * dt.
        const ImuCamPose& pose = static_cast<const VertexPose*>(_vertices[0])->estimate();
        const Eigen::Vector3d direction = (pose.twb - mOrigin).normalized();

        _jacobianOplusXi.setZero();
        _jacobianOplusXi.block<1, 3>(0, 3) = direction.transpose() * pose.Rwb;
    }

    const JacobianXiOplusType& jacobian() const { return _jacobianOplusXi; }

private:
    Eigen::Vector3d mOrigin;
};

// Zero-mean prior on an accelerometer bias. Written separately because
// upstream's EdgePriorAcc had the wrong sign in its Jacobian (since fixed in
// src/G2oTypes.cc).
class EdgeAccBiasPrior : public g2o::BaseUnaryEdge<3, Eigen::Vector3d, VertexAccBias>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void computeError() override
    {
        _error = static_cast<const VertexAccBias*>(_vertices[0])->estimate();
    }

    void linearizeOplus() override { _jacobianOplusXi.setIdentity(); }
};

// Prior on the logarithm of the scale, centred on scale 1. The Jacobian is the
// identity because VertexScale is updated as scale * exp(delta).
class EdgeScalePrior : public g2o::BaseUnaryEdge<1, double, VertexScale>
{
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    bool read(std::istream&) override { return false; }
    bool write(std::ostream&) const override { return false; }

    void computeError() override
    {
        _error(0) = std::log(static_cast<const VertexScale*>(_vertices[0])->estimate());
    }

    void linearizeOplus() override { _jacobianOplusXi.setIdentity(); }
};

struct Graph
{
    std::vector<VertexPose*> poses;
    std::vector<VertexVelocity*> velocities;
    std::vector<VertexGyroBias*> gyroBiases;
    std::vector<VertexAccBias*> accBiases;
    std::vector<g2o::VertexSBAPointXYZ*> points;
    VertexGDir* gravity = nullptr;
    VertexScale* scale = nullptr;

    std::vector<EdgeMono*> visualEdges;
    std::vector<EdgeInertialWindow*> inertialEdges;
    std::vector<EdgeGyroRW*> gyroWalkEdges;
    std::vector<EdgeAccRW*> accWalkEdges;
    EdgeGaugeDistance* gaugeEdge = nullptr;
    EdgeAccBiasPrior* accBiasPrior = nullptr; // optional
    EdgeScalePrior* scalePrior = nullptr;     // optional
};

template <typename Edge>
void SetHuberKernel(Edge* edge, double delta)
{
    g2o::RobustKernelHuber* kernel = new g2o::RobustKernelHuber;
    kernel->setDelta(delta);
    edge->setRobustKernel(kernel);
}

template <typename Edge>
double RobustWeight(const Edge* edge)
{
    if (!edge->robustKernel())
        return 1.0;

    Eigen::Vector3d rho;
    edge->robustKernel()->robustify(edge->chi2(), rho);
    return rho[1];
}

int FarthestKeyFrame(const std::vector<WindowedBAKeyFrame>& keyFrames)
{
    int farthest = 0;
    double maxDistance = 0.0;
    for (size_t i = 1; i < keyFrames.size(); ++i)
    {
        const double distance = (keyFrames[i].pose.twb - keyFrames[0].pose.twb).norm();
        if (distance > maxDistance)
        {
            maxDistance = distance;
            farthest = static_cast<int>(i);
        }
    }
    return farthest;
}

void AddVertices(const std::vector<WindowedBAKeyFrame>& keyFrames,
                 const std::vector<Eigen::Vector3d>& points, bool fixGravity,
                 g2o::SparseOptimizer& optimizer, Graph& graph)
{
    int id = 0;
    const auto add = [&](auto* vertex, const auto& estimate) {
        vertex->setId(id++);
        vertex->setEstimate(estimate);
        optimizer.addVertex(vertex);
        return vertex;
    };

    for (const WindowedBAKeyFrame& keyFrame : keyFrames)
    {
        graph.poses.push_back(add(new VertexPose(), keyFrame.pose));
        graph.velocities.push_back(add(new VertexVelocity(), keyFrame.velocity));
        graph.gyroBiases.push_back(add(new VertexGyroBias(), keyFrame.gyroBias));
        graph.accBiases.push_back(add(new VertexAccBias(), keyFrame.accBias));
    }
    graph.poses.front()->setFixed(true);

    graph.gravity = add(new VertexGDir(), GDirection(Eigen::Matrix3d::Identity()));
    graph.gravity->setFixed(fixGravity);
    graph.scale = add(new VertexScale(), 1.0);

    for (const Eigen::Vector3d& point : points)
    {
        graph.points.push_back(add(new g2o::VertexSBAPointXYZ(), point));
        graph.points.back()->setMarginalized(true);
    }
}

void AddInertialEdges(const std::vector<WindowedBAKeyFrame>& keyFrames,
                      double huberDelta, g2o::SparseOptimizer& optimizer, Graph& graph)
{
    for (size_t i = 1; i < keyFrames.size(); ++i)
    {
        IMU::Preintegrated* preintegrated = keyFrames[i].fromPrevious;

        EdgeInertialWindow* inertial = new EdgeInertialWindow(preintegrated);
        inertial->setVertex(0, graph.poses[i - 1]);
        inertial->setVertex(1, graph.velocities[i - 1]);
        inertial->setVertex(2, graph.gyroBiases[i - 1]);
        inertial->setVertex(3, graph.accBiases[i - 1]);
        inertial->setVertex(4, graph.poses[i]);
        inertial->setVertex(5, graph.velocities[i]);
        inertial->setVertex(6, graph.gravity);
        inertial->setVertex(7, graph.scale);
        if (huberDelta > 0.0)
            SetHuberKernel(inertial, huberDelta);
        optimizer.addEdge(inertial);
        graph.inertialEdges.push_back(inertial);

        EdgeGyroRW* gyroWalk = new EdgeGyroRW();
        gyroWalk->setVertex(0, graph.gyroBiases[i - 1]);
        gyroWalk->setVertex(1, graph.gyroBiases[i]);
        gyroWalk->setInformation(preintegrated->C.block<3, 3>(9, 9).cast<double>().inverse());
        optimizer.addEdge(gyroWalk);
        graph.gyroWalkEdges.push_back(gyroWalk);

        EdgeAccRW* accWalk = new EdgeAccRW();
        accWalk->setVertex(0, graph.accBiases[i - 1]);
        accWalk->setVertex(1, graph.accBiases[i]);
        accWalk->setInformation(preintegrated->C.block<3, 3>(12, 12).cast<double>().inverse());
        optimizer.addEdge(accWalk);
        graph.accWalkEdges.push_back(accWalk);
    }
}

void AddVisualEdges(const std::vector<WindowedBAObservation>& observations,
                    g2o::SparseOptimizer& optimizer, Graph& graph)
{
    for (const WindowedBAObservation& observation : observations)
    {
        EdgeMono* edge = new EdgeMono(0);
        edge->setVertex(0, graph.points[observation.point]);
        edge->setVertex(1, graph.poses[observation.keyFrame]);
        edge->setMeasurement(observation.pixel);
        edge->setInformation(Eigen::Matrix2d::Identity() * observation.inverseSigma2);
        SetHuberKernel(edge, kHuberMono);
        optimizer.addEdge(edge);
        graph.visualEdges.push_back(edge);
    }
}

void AddGaugeEdge(const std::vector<WindowedBAKeyFrame>& keyFrames, int farthest,
                  g2o::SparseOptimizer& optimizer, Graph& graph)
{
    const Eigen::Vector3d origin = keyFrames.front().pose.twb;
    const double distance = (keyFrames[farthest].pose.twb - origin).norm();
    const double sigma = kGaugeRelativeSigma * distance;

    EdgeGaugeDistance* edge = new EdgeGaugeDistance(origin);
    edge->setVertex(0, graph.poses[farthest]);
    edge->setMeasurement(distance);
    edge->setInformation(Eigen::Matrix<double, 1, 1>::Constant(1.0 / (sigma * sigma)));
    optimizer.addEdge(edge);
    graph.gaugeEdge = edge;
}

void AddAccBiasPrior(double sigma, g2o::SparseOptimizer& optimizer, Graph& graph)
{
    EdgeAccBiasPrior* edge = new EdgeAccBiasPrior();
    edge->setVertex(0, graph.accBiases.front());
    edge->setInformation(Eigen::Matrix3d::Identity() / (sigma * sigma));
    optimizer.addEdge(edge);
    graph.accBiasPrior = edge;
}

void AddScalePrior(double sigma, g2o::SparseOptimizer& optimizer, Graph& graph)
{
    EdgeScalePrior* edge = new EdgeScalePrior();
    edge->setVertex(0, graph.scale);
    edge->setInformation(Eigen::Matrix<double, 1, 1>::Constant(1.0 / (sigma * sigma)));
    optimizer.addEdge(edge);
    graph.scalePrior = edge;
}

// Moves outlier observations to a level that is not optimized.
void RejectVisualOutliers(Graph& graph)
{
    for (EdgeMono* edge : graph.visualEdges)
    {
        edge->computeError();
        if (edge->chi2() > kVisualChi2Threshold || !edge->isDepthPositive())
            edge->setLevel(1);
        edge->setRobustKernel(nullptr);
    }
}

void SummarizeInertialErrors(const Graph& graph, WindowedBAResult& result)
{
    std::vector<double> chi2;
    for (const EdgeInertialWindow* edge : graph.inertialEdges)
    {
        chi2.push_back(edge->chi2() / 9.0);
        result.imuChi2PerComponent += chi2.back();

        const Matrix9d covariance = edge->mpInt->C.block<9, 9>(0, 0).cast<double>();
        for (int part = 0; part < 3; ++part)
        {
            const Eigen::Vector3d error = edge->error().segment<3>(3 * part);
            const Eigen::Matrix3d marginal = covariance.block<3, 3>(3 * part, 3 * part);
            result.imuChi2Parts(part) += error.dot(marginal.ldlt().solve(error)) / 3.0;
        }
    }

    result.imuChi2PerComponent /= chi2.size();
    result.imuChi2Parts /= static_cast<double>(chi2.size());
    std::nth_element(chi2.begin(), chi2.begin() + chi2.size() / 2, chi2.end());
    result.imuChi2Median = chi2[chi2.size() / 2];
}

void SummarizeVisualErrors(const Graph& graph, WindowedBAResult& result)
{
    size_t inliers = 0;
    for (EdgeMono* edge : graph.visualEdges)
    {
        edge->computeError();
        if (edge->chi2() > kVisualChi2Threshold)
            continue;
        ++inliers;
        result.visualChi2PerComponent += edge->chi2() / 2.0;
    }
    if (inliers > 0)
        result.visualChi2PerComponent /= inliers;
    result.visualOutlierShare = 1.0 - static_cast<double>(inliers) / graph.visualEdges.size();
}

// Hessian of the whole problem at the current estimate. The marginal
// variance of the scale is its entry in the inverse.
class ScaleUncertainty
{
public:
    explicit ScaleUncertainty(const Graph& graph) : mGraph(graph) {}

    double RelativeSigma()
    {
        AssignColumns();
        Assemble();

        Eigen::SparseMatrix<double> hessian(mSize, mSize);
        hessian.setFromTriplets(mEntries.begin(), mEntries.end());

        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(hessian);
        if (solver.info() != Eigen::Success || solver.vectorD().minCoeff() <= 0.0)
            return std::numeric_limits<double>::infinity();

        const int scaleColumn = mColumns.at(mGraph.scale);
        Eigen::VectorXd unit = Eigen::VectorXd::Zero(mSize);
        unit(scaleColumn) = 1.0;

        const double variance = solver.solve(unit)(scaleColumn);
        if (!std::isfinite(variance) || variance <= 0.0)
            return std::numeric_limits<double>::infinity();

        // The variable is the logarithm of the scale, so its standard
        // deviation is already relative.
        return std::sqrt(variance);
    }

private:
    struct Block
    {
        const g2o::HyperGraph::Vertex* vertex;
        Eigen::MatrixXd jacobian;
    };

    template <typename Vertex>
    void AddColumns(const Vertex* vertex)
    {
        if (vertex->fixed())
            return;
        mColumns[vertex] = mSize;
        mSize += vertex->dimension();
    }

    void AssignColumns()
    {
        for (const auto* vertex : mGraph.poses)
            AddColumns(vertex);
        for (const auto* vertex : mGraph.velocities)
            AddColumns(vertex);
        for (const auto* vertex : mGraph.gyroBiases)
            AddColumns(vertex);
        for (const auto* vertex : mGraph.accBiases)
            AddColumns(vertex);
        AddColumns(mGraph.gravity);
        AddColumns(mGraph.scale);
        for (const auto* vertex : mGraph.points)
            AddColumns(vertex);
    }

    void AddTerm(const std::vector<Block>& blocks, const Eigen::MatrixXd& information)
    {
        for (const Block& a : blocks)
        {
            const auto columnA = mColumns.find(a.vertex);
            if (columnA == mColumns.end())
                continue;

            const Eigen::MatrixXd weighted = a.jacobian.transpose() * information;
            for (const Block& b : blocks)
            {
                const auto columnB = mColumns.find(b.vertex);
                if (columnB == mColumns.end())
                    continue;

                const Eigen::MatrixXd entry = weighted * b.jacobian;
                for (int row = 0; row < entry.rows(); ++row)
                    for (int col = 0; col < entry.cols(); ++col)
                        mEntries.emplace_back(columnA->second + row, columnB->second + col, entry(row, col));
            }
        }
    }

    void Assemble()
    {
        for (EdgeMono* edge : mGraph.visualEdges)
        {
            if (edge->level() != 0)
                continue;

            const Eigen::Matrix<double, 2, 9> jacobian = edge->GetJacobian();
            AddTerm({{edge->vertex(0), jacobian.leftCols<3>()}, {edge->vertex(1), jacobian.rightCols<6>()}},
                    RobustWeight(edge) * edge->information());
        }

        for (EdgeInertialWindow* edge : mGraph.inertialEdges)
        {
            edge->linearizeOplus();
            std::vector<Block> blocks;
            for (int i = 0; i < 8; ++i)
                blocks.push_back({edge->vertex(i), edge->Jacobian(i)});
            AddTerm(blocks, RobustWeight(edge) * edge->information());
        }

        const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
        for (const EdgeGyroRW* edge : mGraph.gyroWalkEdges)
            AddTerm({{edge->vertex(0), -identity}, {edge->vertex(1), identity}}, edge->information());
        for (const EdgeAccRW* edge : mGraph.accWalkEdges)
            AddTerm({{edge->vertex(0), -identity}, {edge->vertex(1), identity}}, edge->information());

        if (mGraph.accBiasPrior)
            AddTerm({{mGraph.accBiasPrior->vertex(0), identity}}, mGraph.accBiasPrior->information());
        if (mGraph.scalePrior)
            AddTerm({{mGraph.scale, Eigen::MatrixXd::Identity(1, 1)}}, mGraph.scalePrior->information());

        mGraph.gaugeEdge->linearizeOplus();
        AddTerm({{mGraph.gaugeEdge->vertex(0), mGraph.gaugeEdge->jacobian()}}, mGraph.gaugeEdge->information());
    }

    const Graph& mGraph;
    std::map<const g2o::HyperGraph::Vertex*, int> mColumns;
    std::vector<Eigen::Triplet<double>> mEntries;
    int mSize = 0;
};

} // namespace

void EdgeInertialWindow::linearizeOplus()
{
    EdgeInertialGS::linearizeOplus();

    const int scaleVertex = 7;
    const double scale = static_cast<const VertexScale*>(_vertices[scaleVertex])->estimate();
    _jacobianOplus[scaleVertex] *= scale;
}

WindowedBAResult SolveWindowedInertialBA(std::vector<WindowedBAKeyFrame>& keyFrames,
                                         std::vector<Eigen::Vector3d>& points,
                                         const std::vector<WindowedBAObservation>& observations,
                                         const WindowedBAOptions& options)
{
    WindowedBAResult result;
    if (keyFrames.size() < 3 || points.empty() || observations.empty())
        return result;
    for (size_t i = 1; i < keyFrames.size(); ++i)
        if (!keyFrames[i].fromPrevious || keyFrames[i].fromPrevious->dT <= 0.f)
            return result;

    const int farthest = FarthestKeyFrame(keyFrames);
    if (farthest == 0)
        return result;

    // g2o takes ownership of the solver, vertices and edges.
    auto* linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>();
    auto* algorithm = new g2o::OptimizationAlgorithmLevenberg(new g2o::BlockSolverX(linearSolver));
    algorithm->setUserLambdaInit(1e-5);

    g2o::SparseOptimizer optimizer;
    optimizer.setAlgorithm(algorithm);
    optimizer.setVerbose(false);

    Graph graph;
    AddVertices(keyFrames, points, options.fixGravity, optimizer, graph);
    AddInertialEdges(keyFrames, options.inertialHuber, optimizer, graph);
    AddVisualEdges(observations, optimizer, graph);
    AddGaugeEdge(keyFrames, farthest, optimizer, graph);
    if (options.accBiasSigma > 0.0)
        AddAccBiasPrior(options.accBiasSigma, optimizer, graph);
    if (options.scaleSigma > 0.0)
        AddScalePrior(options.scaleSigma, optimizer, graph);

    optimizer.initializeOptimization();
    optimizer.computeActiveErrors();
    result.initialCost = optimizer.activeRobustChi2();

    optimizer.optimize(options.iterations);
    if (options.rejectVisualOutliers)
    {
        RejectVisualOutliers(graph);
        optimizer.initializeOptimization();
        optimizer.optimize(options.iterations);
    }
    optimizer.computeActiveErrors();
    result.finalCost = optimizer.activeRobustChi2();

    result.scale = graph.scale->estimate();
    result.Rwg = graph.gravity->estimate().Rwg;
    if (!std::isfinite(result.finalCost) || !std::isfinite(result.scale) || result.scale <= 0.0)
        return result;

    SummarizeInertialErrors(graph, result);
    SummarizeVisualErrors(graph, result);
    result.relativeScaleSigma = ScaleUncertainty(graph).RelativeSigma();

    for (size_t i = 0; i < keyFrames.size(); ++i)
    {
        keyFrames[i].pose = graph.poses[i]->estimate();
        keyFrames[i].velocity = graph.velocities[i]->estimate();
        keyFrames[i].gyroBias = graph.gyroBiases[i]->estimate();
        keyFrames[i].accBias = graph.accBiases[i]->estimate();
    }
    for (size_t i = 0; i < points.size(); ++i)
        points[i] = graph.points[i]->estimate();

    result.valid = true;
    return result;
}

bool ScaleIsCertain(const WindowedBAResult& result, double maxRelativeSigma)
{
    if (maxRelativeSigma <= 0.0)
        return true;
    // Also false for an infinite or undefined sigma.
    return result.relativeScaleSigma <= maxRelativeSigma;
}

} // namespace ORB_SLAM3
