// Synthetic tests of the windowed visual-inertial BA. A person walks through
// a corridor-sized cloud of points carrying a camera and an IMU. The solver is
// given a visual map with the wrong scale, a tilted gravity direction, noisy
// poses and points, and no knowledge of the IMU bias.

#include "project/inertial/WindowedBAFile.h"
#include "project/inertial/WindowedInertialBA.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "CameraModels/Pinhole.h"
#include "Thirdparty/g2o/g2o/core/jacobian_workspace.h"

using namespace ORB_SLAM3;
using Eigen::AngleAxisd;
using Eigen::Matrix3d;
using Eigen::Vector3d;

namespace
{

constexpr double kPi = 3.14159265358979323846;
constexpr double kImuRate = 200.0;
constexpr double kKeyFramePeriod = 0.2;

// Continuous-time noise densities, about those of a phone.
constexpr double kGyroNoise = 1e-4;
constexpr double kAccNoise = 1e-3;
constexpr double kGyroWalk = 1e-5;
constexpr double kAccWalk = 4e-5;

void Require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void RequireNear(double actual, double expected, double tolerance, const std::string& message)
{
    Require(std::abs(actual - expected) <= tolerance,
            message + ": expected " + std::to_string(expected) + " +- " + std::to_string(tolerance) +
                ", got " + std::to_string(actual));
}

struct Motion
{
    std::function<Vector3d(double)> position;
    std::function<Matrix3d(double)> rotation;

    Vector3d Velocity(double t) const
    {
        const double h = 1e-4;
        return (position(t + h) - position(t - h)) / (2 * h);
    }

    Vector3d Acceleration(double t) const
    {
        const double h = 1e-3;
        return (position(t + h) - 2 * position(t) + position(t - h)) / (h * h);
    }

    Vector3d AngularVelocity(double t) const
    {
        const double h = 1e-4;
        const AngleAxisd step(rotation(t - h).transpose() * rotation(t + h));
        return step.axis() * step.angle() / (2 * h);
    }
};

// Camera and body share one orientation: z forward (world x), x right, y down.
Matrix3d ForwardLooking()
{
    Matrix3d R;
    R << 0, 0, 1,
        -1, 0, 0,
        0, -1, 0;
    return R;
}

Motion Walking()
{
    Motion motion;
    motion.position = [](double t) {
        return Vector3d(1.0 * t, 0.08 * std::sin(2 * kPi * 0.9 * t), 0.03 * std::sin(2 * kPi * 1.8 * t));
    };
    motion.rotation = [](double t) -> Matrix3d {
        return AngleAxisd(0.25 * std::sin(0.8 * t), Vector3d::UnitZ()).toRotationMatrix() *
               ForwardLooking() * AngleAxisd(0.08 * std::sin(1.3 * t), Vector3d::UnitX()).toRotationMatrix();
    };
    return motion;
}

Motion ConstantVelocity()
{
    Motion motion;
    motion.position = [](double t) { return Vector3d(1.0 * t, 0, 0); };
    motion.rotation = [](double) { return ForwardLooking(); };
    return motion;
}

struct Scenario
{
    std::vector<WindowedBAKeyFrame> keyFrames;
    std::vector<Vector3d> points;
    std::vector<WindowedBAObservation> observations;
    std::vector<std::unique_ptr<IMU::Preintegrated>> preintegrations;
};

struct ScenarioOptions
{
    double scale = 1.25; // metric length / visual length
    double tiltDegrees = 3.0;
    int numKeyFrames = 40;
    int numPoints = 600;
    Vector3d gyroBias = Vector3d(0.002, -0.003, 0.001);
    Vector3d accBias = Vector3d(0.05, -0.08, 0.06);
};

ImuCamPose MakePose(const Matrix3d& Rwb, const Vector3d& twb, GeometricCamera* camera)
{
    ImuCamPose pose;
    pose.its = 0;
    pose.bf = 0.0;
    pose.Rwb = Rwb;
    pose.twb = twb;
    pose.Rbc = {Matrix3d::Identity()};
    pose.Rcb = {Matrix3d::Identity()};
    pose.tbc = {Vector3d(0.03, 0.02, 0.0)};
    pose.tcb = {Vector3d(-0.03, -0.02, 0.0)};
    pose.Rcw = {Rwb.transpose()};
    pose.tcw = {-Rwb.transpose() * twb + pose.tcb[0]};
    pose.pCamera = {camera};
    pose.Rwb0 = Rwb;
    pose.DR.setIdentity();
    return pose;
}

Scenario MakeScenario(const Motion& motion, const ScenarioOptions& options, GeometricCamera* camera, unsigned seed)
{
    std::mt19937 generator(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const auto noise = [&](double sigma) {
        return Vector3d(sigma * normal(generator), sigma * normal(generator), sigma * normal(generator));
    };

    Scenario scenario;
    const Matrix3d Rvw = AngleAxisd(options.tiltDegrees * kPi / 180, Vector3d(0.6, 0.8, 0)).toRotationMatrix();
    const auto toVisual = [&](const Vector3d& metric) -> Vector3d { return Rvw * metric / options.scale; };

    // The lever arm is not scaled by the solver, as in ORB-SLAM3, so the true
    // projections use camera positions computed in the visual frame.
    std::vector<ImuCamPose> truePoses;
    for (int i = 0; i < options.numKeyFrames; ++i)
    {
        const double t = i * kKeyFramePeriod;
        truePoses.push_back(MakePose(Rvw * motion.rotation(t), toVisual(motion.position(t)), camera));

        WindowedBAKeyFrame keyFrame;
        const Vector3d w = noise(0.002);
        const Matrix3d rotationNoise = AngleAxisd(w.norm(), w.normalized()).toRotationMatrix();
        // The first pose defines the visual frame, so it stays exact.
        keyFrame.pose = i == 0 ? truePoses.back()
                               : MakePose(truePoses.back().Rwb * rotationNoise,
                                          truePoses.back().twb + noise(0.005), camera);
        keyFrame.velocity = toVisual(motion.Velocity(t)) + noise(0.05);
        scenario.keyFrames.push_back(keyFrame);
    }

    const double rootRate = std::sqrt(kImuRate);
    const IMU::Calib calibration(Sophus::SE3f(), kGyroNoise * rootRate, kAccNoise * rootRate,
                                 kGyroWalk / rootRate, kAccWalk / rootRate);
    const Vector3d gravity(0, 0, -IMU::GRAVITY_VALUE);
    const int samplesPerKeyFrame = static_cast<int>(std::lround(kKeyFramePeriod * kImuRate));
    for (int i = 1; i < options.numKeyFrames; ++i)
    {
        scenario.preintegrations.emplace_back(new IMU::Preintegrated(IMU::Bias(), calibration));
        for (int k = 0; k < samplesPerKeyFrame; ++k)
        {
            const double t = (i - 1) * kKeyFramePeriod + (k + 0.5) / kImuRate;
            const Vector3d acc = motion.rotation(t).transpose() * (motion.Acceleration(t) - gravity) +
                                 options.accBias + noise(kAccNoise * rootRate);
            const Vector3d gyro = motion.AngularVelocity(t) + options.gyroBias + noise(kGyroNoise * rootRate);
            scenario.preintegrations.back()->IntegrateNewMeasurement(acc.cast<float>(), gyro.cast<float>(),
                                                                     1.f / kImuRate);
        }
        scenario.keyFrames[i].fromPrevious = scenario.preintegrations.back().get();
    }

    const double length = options.numKeyFrames * kKeyFramePeriod + 12.0;
    while (static_cast<int>(scenario.points.size()) < options.numPoints)
    {
        const Vector3d metric(length * uniform(generator), 6 * uniform(generator) - 3, 3 * uniform(generator) - 1.5);
        const Vector3d point = toVisual(metric);

        std::vector<WindowedBAObservation> seen;
        for (int i = 0; i < options.numKeyFrames; ++i)
        {
            const Vector3d inCamera = truePoses[i].Rcw[0] * point + truePoses[i].tcw[0];
            if (inCamera.z() < 0.5 || inCamera.z() > 12.0)
                continue;

            const Eigen::Vector2d pixel = truePoses[i].Project(point);
            if (pixel.x() < 0 || pixel.x() >= 1280 || pixel.y() < 0 || pixel.y() >= 720)
                continue;

            WindowedBAObservation observation;
            observation.keyFrame = i;
            observation.point = static_cast<int>(scenario.points.size());
            observation.pixel = pixel + noise(1.0).head<2>();
            seen.push_back(observation);
        }
        if (seen.size() < 3)
            continue;

        scenario.points.push_back(point + noise(0.02));
        scenario.observations.insert(scenario.observations.end(), seen.begin(), seen.end());
    }
    return scenario;
}

WindowedBAResult Solve(Scenario& scenario, int iterations = 20)
{
    WindowedBAOptions options;
    options.iterations = iterations;
    return SolveWindowedInertialBA(scenario.keyFrames, scenario.points, scenario.observations, options);
}

// Upstream ORB-SLAM3 uses the parent edge with fixed poses only, so the pose
// Jacobians are checked here too, against central differences.
void TestInertialJacobians(GeometricCamera* camera)
{
    Scenario scenario = MakeScenario(Walking(), ScenarioOptions(), camera, 7);
    const WindowedBAKeyFrame& first = scenario.keyFrames[10];
    const WindowedBAKeyFrame& second = scenario.keyFrames[11];

    VertexPose pose1, pose2;
    VertexVelocity velocity1, velocity2;
    VertexGyroBias gyroBias;
    VertexAccBias accBias;
    VertexGDir gravity(AngleAxisd(0.1, Vector3d(0.6, 0.8, 0)).toRotationMatrix());
    VertexScale scale(1.3);
    pose1.setEstimate(first.pose);
    pose2.setEstimate(second.pose);
    velocity1.setEstimate(first.velocity);
    velocity2.setEstimate(second.velocity);
    gyroBias.setEstimate(Vector3d(0.001, 0.002, -0.001));
    accBias.setEstimate(Vector3d(0.02, 0.01, -0.03));

    EdgeInertialWindow edge(second.fromPrevious);
    const std::vector<g2o::OptimizableGraph::Vertex*> vertices = {&pose1, &velocity1, &gyroBias, &accBias,
                                                                  &pose2, &velocity2, &gravity, &scale};
    for (int i = 0; i < 8; ++i)
        edge.setVertex(i, vertices[i]);
    // Outside an optimizer, the edge needs its own memory for the Jacobians.
    g2o::JacobianWorkspace workspace;
    workspace.updateSize(&edge);
    workspace.allocate();
    edge.computeError();
    edge.linearizeOplus(workspace);

    // The bias terms go through single-precision preintegration and need a
    // larger step.
    for (int i = 0; i < 8; ++i)
    {
        const bool isBias = i == 2 || i == 3;
        const double step = isBias ? 1e-2 : 1e-6;
        const double tolerance = isBias ? 2e-3 : 1e-5;
        const Eigen::MatrixXd analytic = edge.Jacobian(i);

        for (int d = 0; d < vertices[i]->dimension(); ++d)
        {
            Eigen::VectorXd update = Eigen::VectorXd::Zero(vertices[i]->dimension());
            const auto errorAt = [&](double value) {
                update(d) = value;
                vertices[i]->push();
                vertices[i]->oplus(update.data());
                edge.computeError();
                const Vector9d error = edge.error();
                vertices[i]->pop();
                return error;
            };
            const Vector9d numeric = (errorAt(step) - errorAt(-step)) / (2 * step);
            const double difference = (numeric - analytic.col(d)).cwiseAbs().maxCoeff();
            Require(difference < tolerance, "inertial Jacobian of vertex " + std::to_string(i) + ", component " +
                                                std::to_string(d) + " differs by " + std::to_string(difference));
        }
    }
}

void TestRecoversScaleGravityAndBias(GeometricCamera* camera)
{
    for (const double trueScale : {0.7, 1.0, 1.25, 2.0})
    {
        ScenarioOptions options;
        options.scale = trueScale;
        Scenario scenario = MakeScenario(Walking(), options, camera, 1);

        const auto start = std::chrono::steady_clock::now();
        const WindowedBAResult result = Solve(scenario);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

        const Matrix3d Rvw =
            AngleAxisd(options.tiltDegrees * kPi / 180, Vector3d(0.6, 0.8, 0)).toRotationMatrix();
        const double gravityError =
            std::acos(std::min(1.0, result.Rwg.col(2).dot(Rvw.col(2)))) * 180 / kPi;
        const Vector3d accBias = scenario.keyFrames.back().accBias;

        std::cout << "scale " << trueScale << ": estimated " << result.scale << ", relative sigma "
                  << result.relativeScaleSigma << ", gravity error " << gravityError << " deg, accelerometer bias ["
                  << accBias.transpose() << "], IMU chi2 " << result.imuChi2PerComponent << ", " << ms << " ms\n";

        Require(result.valid, "solver failed");
        RequireNear(result.scale / trueScale, 1.0, 0.02, "scale ratio");
        RequireNear(gravityError, 0.0, 0.2, "gravity error in degrees");
        RequireNear((accBias - options.accBias).norm(), 0.0, 0.03, "accelerometer bias error");
        Require(result.finalCost < result.initialCost, "cost did not decrease");
    }
}

// The reported uncertainty should match the spread of the actual errors.
void TestScaleSigmaIsCalibrated(GeometricCamera* camera)
{
    const int runs = 30;
    double sumSquares = 0.0;
    for (int seed = 0; seed < runs; ++seed)
    {
        ScenarioOptions options;
        options.numKeyFrames = 25;
        options.numPoints = 250;
        Scenario scenario = MakeScenario(Walking(), options, camera, 100 + seed);
        const WindowedBAResult result = Solve(scenario);
        Require(result.valid, "solver failed");

        const double normalized = std::log(result.scale / options.scale) / result.relativeScaleSigma;
        sumSquares += normalized * normalized;
    }
    const double rms = std::sqrt(sumSquares / runs);
    std::cout << "normalized scale error, RMS over " << runs << " runs: " << rms << " (ideal 1)\n";
    Require(rms > 0.5 && rms < 2.0, "scale sigma is not calibrated, RMS " + std::to_string(rms));
}

void TestConstantVelocityIsUncertain(GeometricCamera* camera)
{
    ScenarioOptions options;
    Scenario walking = MakeScenario(Walking(), options, camera, 3);
    Scenario constant = MakeScenario(ConstantVelocity(), options, camera, 3);
    const double walkingSigma = Solve(walking).relativeScaleSigma;
    const WindowedBAResult result = Solve(constant);
    std::cout << "relative scale sigma: walking " << walkingSigma << ", constant velocity "
              << result.relativeScaleSigma << " (estimated scale " << result.scale << ")\n";
    Require(result.relativeScaleSigma > 20 * walkingSigma, "constant velocity should leave the scale uncertain");
}

void TestScaleLimit(GeometricCamera*)
{
    WindowedBAResult result;
    result.relativeScaleSigma = 0.05;
    Require(ScaleIsCertain(result, 0.0), "without a limit, every window counts");
    Require(ScaleIsCertain(result, 0.1), "5 % is within a limit of 10 %");
    Require(!ScaleIsCertain(result, 0.02), "5 % is beyond a limit of 2 %");

    result.relativeScaleSigma = std::numeric_limits<double>::infinity();
    Require(ScaleIsCertain(result, 0.0), "without a limit, an unobservable scale counts as before");
    Require(!ScaleIsCertain(result, 0.1), "an unobservable scale is beyond every limit");

    result.relativeScaleSigma = std::numeric_limits<double>::quiet_NaN();
    Require(!ScaleIsCertain(result, 0.1), "an undefined sigma is beyond every limit");
}

// A tight prior should hold the accelerometer bias near zero, and a loose one
// should change nothing.
void TestAccBiasPrior(GeometricCamera* camera)
{
    const auto solve = [&](double sigma, const Vector3d& trueBias) {
        ScenarioOptions scenarioOptions;
        scenarioOptions.accBias = trueBias;
        Scenario scenario = MakeScenario(Walking(), scenarioOptions, camera, 6);
        WindowedBAOptions options;
        options.iterations = 20;
        options.accBiasSigma = sigma;
        const WindowedBAResult result =
            SolveWindowedInertialBA(scenario.keyFrames, scenario.points, scenario.observations, options);
        Require(result.valid, "solver failed");
        std::cout << "accelerometer bias prior " << sigma << ": bias ["
                  << scenario.keyFrames.front().accBias.transpose() << "], scale " << result.scale
                  << ", relative sigma " << result.relativeScaleSigma << "\n";
        return std::make_pair(scenario.keyFrames.front().accBias, result.relativeScaleSigma);
    };

    const Vector3d trueBias = ScenarioOptions().accBias;
    const auto none = solve(0.0, trueBias);
    const auto loose = solve(10.0, trueBias);
    const auto tight = solve(1e-4, trueBias);
    RequireNear((loose.first - none.first).norm(), 0.0, 1e-3, "bias change from a loose prior");
    RequireNear(tight.first.norm(), 0.0, 0.01, "bias with a tight prior");

    // A correct prior adds information. A wrong one, as above, need not reduce
    // the uncertainty: it raises the IMU errors, and the robust kernel then
    // gives the IMU less weight.
    const auto unbiasedNone = solve(0.0, Vector3d::Zero());
    const auto unbiasedTight = solve(1e-4, Vector3d::Zero());
    Require(unbiasedTight.second < unbiasedNone.second, "a correct prior should reduce the scale uncertainty");
}

// The scale prior should decide when the window says little about the scale
// (constant velocity), and give way when the window measures it well.
void TestScalePrior(GeometricCamera* camera)
{
    const auto solve = [&](const auto& motion, double sigma) {
        ScenarioOptions scenarioOptions;
        scenarioOptions.scale = 1.25;
        Scenario scenario = MakeScenario(motion, scenarioOptions, camera, 8);
        WindowedBAOptions options;
        options.iterations = 20;
        options.scaleSigma = sigma;
        const WindowedBAResult result =
            SolveWindowedInertialBA(scenario.keyFrames, scenario.points, scenario.observations, options);
        Require(result.valid, "solver failed");
        std::cout << "scale prior " << sigma << ": scale " << result.scale << ", relative sigma "
                  << result.relativeScaleSigma << "\n";
        return result;
    };

    const double sigma = 0.02;
    const WindowedBAResult walking = solve(Walking(), sigma);
    RequireNear(walking.scale / 1.25, 1.0, 0.02, "scale of a well measured window with a prior");

    const WindowedBAResult constant = solve(ConstantVelocity(), sigma);
    Require(constant.relativeScaleSigma <= sigma, "the prior should bound the scale uncertainty");
    RequireNear(std::log(constant.scale), 0.0, 3 * sigma, "scale of a poorly measured window with a prior");
}

// With the map's gravity right, holding it fixed should keep Rwg at the
// identity and still recover the scale and the accelerometer bias.
void TestFixedGravity(GeometricCamera* camera)
{
    ScenarioOptions scenarioOptions;
    scenarioOptions.scale = 1.25;
    scenarioOptions.tiltDegrees = 0.0;
    Scenario scenario = MakeScenario(Walking(), scenarioOptions, camera, 7);

    WindowedBAOptions options;
    options.iterations = 20;
    options.fixGravity = true;
    const WindowedBAResult result =
        SolveWindowedInertialBA(scenario.keyFrames, scenario.points, scenario.observations, options);
    const Vector3d accBias = scenario.keyFrames.back().accBias;
    std::cout << "fixed gravity: scale " << result.scale << ", relative sigma " << result.relativeScaleSigma
              << ", accelerometer bias [" << accBias.transpose() << "]\n";

    Require(result.valid, "solver failed");
    Require(result.Rwg.isApprox(Matrix3d::Identity()), "gravity moved although it is fixed");
    RequireNear(result.scale / scenarioOptions.scale, 1.0, 0.02, "scale ratio");
    RequireNear((accBias - scenarioOptions.accBias).norm(), 0.0, 0.03, "accelerometer bias error");
}

void TestRejectsUnusableWindows(GeometricCamera* camera)
{
    Scenario scenario = MakeScenario(Walking(), ScenarioOptions(), camera, 4);
    scenario.keyFrames[5].fromPrevious = nullptr;
    const Vector3d before = scenario.keyFrames[6].pose.twb;
    Require(!Solve(scenario).valid, "a window with a missing IMU link must be rejected");
    Require(scenario.keyFrames[6].pose.twb == before, "a rejected window must stay unchanged");

    std::vector<WindowedBAKeyFrame> noKeyFrames;
    std::vector<Vector3d> noPoints;
    Require(!SolveWindowedInertialBA(noKeyFrames, noPoints, {}, WindowedBAOptions()).valid, "an empty window must be rejected");
}

void TestFileRoundTrip(GeometricCamera* camera)
{
    Scenario scenario = MakeScenario(Walking(), ScenarioOptions(), camera, 5);
    WindowedBAFile saved;
    for (size_t i = 0; i < scenario.keyFrames.size(); ++i)
        saved.timestamps.push_back(i * kKeyFramePeriod);
    saved.keyFrames = scenario.keyFrames;
    saved.points = scenario.points;
    saved.observations = scenario.observations;

    const std::string path = "/tmp/test_windowed_ba_window.bin";
    SaveWindowedBAFile(path, saved);
    WindowedBAFile loaded = LoadWindowedBAFile(path);
    std::remove(path.c_str());

    Require(loaded.timestamps == saved.timestamps, "timestamps differ");
    const WindowedBAResult expected = Solve(scenario);
    const WindowedBAResult actual =
        SolveWindowedInertialBA(loaded.keyFrames, loaded.points, loaded.observations, [] {
            WindowedBAOptions options;
            options.iterations = 20;
            return options;
        }());
    RequireNear(actual.scale, expected.scale, 1e-9, "scale from the saved window");
    RequireNear(actual.finalCost, expected.finalCost, 1e-6 * expected.finalCost, "cost from the saved window");
}

} // namespace

int main()
{
    Pinhole camera(std::vector<float>{861.f, 862.f, 640.f, 360.f});
    const std::vector<std::pair<std::string, std::function<void(GeometricCamera*)>>> tests = {
        {"inertial Jacobians", TestInertialJacobians},
        {"recovers scale, gravity and bias", TestRecoversScaleGravityAndBias},
        {"scale sigma is calibrated", TestScaleSigmaIsCalibrated},
        {"constant velocity is uncertain", TestConstantVelocityIsUncertain},
        {"limit of the scale sigma", TestScaleLimit},
        {"accelerometer bias prior", TestAccBiasPrior},
        {"scale prior", TestScalePrior},
        {"fixed gravity", TestFixedGravity},
        {"rejects unusable windows", TestRejectsUnusableWindows},
        {"file round trip", TestFileRoundTrip},
    };

    int failures = 0;
    for (const auto& test : tests)
    {
        try
        {
            test.second(&camera);
            std::cout << "PASS " << test.first << std::endl;
        }
        catch (const std::exception& error)
        {
            ++failures;
            std::cout << "FAIL " << test.first << ": " << error.what() << std::endl;
        }
    }
    return failures == 0 ? 0 : 1;
}
