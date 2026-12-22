// LocalMapping::ScaleGateAccepts (IMU.InitScaleGate): accepts the first IMU
// initialization only when a visual-inertial estimate with free poses
// observes the scale, after the initializer of DM-VIO (von Stumberg and
// Cremers, 2022), whose pose graph BA must report a small scale variance
// before the IMU is used.
//
// Until a window is accepted the map is not IMU-initialized, so tracking
// stays visual and a bad estimate cannot make it fail. Each attempt runs:
//   A. upstream's inertial-only optimization with fixed poses
//      (LocalMapping::InitializeIMU), used only as the starting point;
//   B. the windowed visual-inertial BA (WindowedInertialBA.h) on the same
//      keyframes, starting from A, with poses, points, velocities, biases,
//      gravity and one scale free. The accelerometer bias has the same
//      zero-mean prior as A (priorA). Without it, gravity and accelerometer
//      bias trade off (|ba| = g sin(tilt)): on KITTI 06, B tilted gravity by
//      15-34 degrees with biases of 3-5.5 m/s^2.
// The attempt is accepted if B converges with a relative scale standard
// deviation of at most IMU.InitMaxScaleSigma and, if IMU.InitMaxImuChi2 is
// set, a mean squared normalized IMU error per component of at most that.
// B's estimate then replaces A's.
//
// With IMU.InitGateMultiStart, B is also started from the fixed scales of
// Campos et al. (ICRA 2020) and the lowest-cost solution is kept: started
// from a collapsed A alone, B often stops in a wrong minimum.
//
// The second test is needed because the sigma is only the curvature at B's
// optimum. On KITTI 06, B started from a collapsed A often stops in a wrong
// minimum (scale 0.1-20 % of the truth) whose sigma is as small as that of a
// correct estimate, but whose IMU terms do not fit (error per component
// 20-130 against 0.1-3.3 for correct estimates).

#include "LocalMapping.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "KeyFrame.h"
#include "Tracking.h"
#include "WindowedBAWindow.h"
#include "WindowedInertialBA.h"

using namespace std;

namespace ORB_SLAM3
{
namespace
{

// Length of the path through the keyframes' camera centres, in map units.
double CameraPathLength(const vector<KeyFrame*>& vpKFs)
{
    double length = 0.0;
    for(size_t i = 1; i < vpKFs.size(); ++i)
        length += (vpKFs[i]->GetCameraCenter() - vpKFs[i - 1]->GetCameraCenter()).norm();
    return length;
}

double AngleDegrees(const Eigen::Matrix3d& rotation)
{
    return Eigen::AngleAxisd(rotation).angle() * 180.0 / M_PI;
}

// True if the keyframes already carry IMU terms (a refinement after the
// first initialization).
bool IsRefinement(const vector<KeyFrame*>& vpKF)
{
    return !vpKF.empty() && vpKF.back()->bImu;
}

// One solve of B, on a copy of the window mapped to x_new = startScale *
// RwgA^T * x, as Map::ApplyScaledRotation would. B starts there at scale 1,
// so the metric scale of the visual frame is startScale * result.scale.
struct GateSolution
{
    double startScale = 1.0;
    WindowedBAWindow window;
    WindowedBAResult result;

    bool Converged() const { return result.valid && result.finalCost <= result.initialCost; }
};

GateSolution SolveGateWindow(const vector<KeyFrame*>& vpWindow, double startScale,
                             const Eigen::Matrix3d& RwgA, const WindowedBAOptions& options)
{
    GateSolution solution;
    solution.startScale = startScale;
    solution.window.vpKFs = vpWindow;
    AddWindowKeyFrames(solution.window, startScale, RwgA.transpose());
    AddWindowPoints(solution.window, startScale, RwgA.transpose());
    solution.result = SolveWindowedInertialBA(solution.window.keyFrames, solution.window.points,
                                              solution.window.observations, options);
    return solution;
}

} // namespace

bool LocalMapping::ScaleGateAccepts(const vector<KeyFrame*>& vpWindow, const vector<KeyFrame*>& vpKF,
                                    float priorA, bool multiStart, double maxSigma)
{
    const chrono::steady_clock::time_point t0 = chrono::steady_clock::now();

    // A's gravity estimate and its scale.
    const double scaleA = mScale;
    const Eigen::Matrix3d RwgA = mRwg;

    // B starts from A's scale and, with IMU.InitGateMultiStart, also from the
    // fixed scales of Campos et al. (ICRA 2020, Sec. II-B: median scene
    // depth 1, 4 and 16 m, i.e. scale 1, 4, 16 for a map whose median depth
    // is one unit). The start with the lowest final cost is kept.
    vector<double> startScales = {scaleA};
    if(multiStart)
    {
        for(const double scale : {1.0, 4.0, 16.0})
            startScales.push_back(scale);
    }

    WindowedBAOptions options;
    options.accBiasSigma = priorA > 0.f ? 1.0 / std::sqrt(static_cast<double>(priorA)) : 0.0;

    GateSolution best;
    ostringstream starts;
    for(const double startScale : startScales)
    {
        GateSolution solution = SolveGateWindow(vpWindow, startScale, RwgA, options);
        starts << " " << startScale << ":" << solution.startScale * solution.result.scale
               << "/" << solution.result.finalCost;
        if(solution.Converged() && (!best.Converged() || solution.result.finalCost < best.result.finalCost))
            best = std::move(solution);
    }
    if(!best.Converged())
        best = SolveGateWindow(vpWindow, scaleA, RwgA, options); // for the log only

    const chrono::steady_clock::time_point t1 = chrono::steady_clock::now();

    const WindowedBAResult& result = best.result;
    const WindowedBAWindow& window = best.window;

    const double maxImuChi2 = mpTracker->InitMaxImuChi2();
    const bool observed = maxSigma > 0.0 && result.relativeScaleSigma <= maxSigma;
    const bool consistent = maxImuChi2 <= 0.0 || result.imuChi2PerComponent <= maxImuChi2;
    const bool accept = best.Converged() && observed && consistent;

    // B's estimate in the terms of InitializeIMU: the visual frame maps to
    // the metric, gravity-aligned frame by scale * Rwg^T.
    const double scale = best.startScale * result.scale;
    const Eigen::Matrix3d Rwg = RwgA * result.Rwg;

    // For comparison with ground truth: the camera path of the window in
    // metres according to A and to B, and B's speed at the newest keyframe.
    const double visualPath = CameraPathLength(vpWindow);
    const double speed = result.scale * window.keyFrames.back().velocity.norm();

    ostringstream log;
    log << setprecision(6);
    log << "[IMU INIT GATE] " << (IsRefinement(vpKF) ? "refine" : "init")
         << " t=" << vpWindow.back()->mTimeStamp
         << " t_first=" << vpWindow.front()->mTimeStamp
         << " map_span=" << vpWindow.back()->mTimeStamp - vpKF.front()->mTimeStamp
         << " KFs=" << vpWindow.size()
         << " points=" << window.points.size()
         << " obs=" << window.observations.size()
         << " path_A=" << scaleA * visualPath
         << " path_B=" << scale * visualPath
         << " speed_B=" << speed
         << " scale_B/A=" << scale / scaleA
         << " rel_sigma=" << result.relativeScaleSigma
         << " imu_chi2=" << result.imuChi2PerComponent
         << " visual_chi2=" << result.visualChi2PerComponent
         << " gravity_B-A_deg=" << AngleDegrees(result.Rwg)
         << " ba_B=" << window.keyFrames.back().accBias.norm()
         << " bg_B=" << window.keyFrames.back().gyroBias.norm()
         << " cost=" << result.initialCost << "->" << result.finalCost
         << " start=" << best.startScale
         << " starts=[" << starts.str() << " ]"
         << " ms=" << chrono::duration<double, milli>(t1 - t0).count()
         << (accept ? " -> accept" : " -> reject") << "\n";
    cout << log.str() << flush;

    if(!accept)
        return false;

    mdAcceptedScaleSigma = result.relativeScaleSigma;

    mScale = scale;
    mRwg = Rwg;

    // Biases of the newest keyframe, given to every keyframe as upstream
    // does with A's single bias pair.
    const WindowedBAKeyFrame& newest = window.keyFrames.back();
    mbg = newest.gyroBias;
    mba = newest.accBias;
    const IMU::Bias bias(mba(0), mba(1), mba(2), mbg(0), mbg(1), mbg(2));
    for(KeyFrame* pKF : vpKF)
    {
        if(pKF->isBad())
            continue;

        pKF->SetNewBias(bias);
        if(pKF->mpImuPreintegrated)
            pKF->mpImuPreintegrated->Reintegrate();
    }

    // Velocities back to the visual frame (v_new = startScale * RwgA^T * v),
    // so that ApplyScaledRotation with (scale, Rwg) gives B's metric values.
    for(size_t i = 0; i < vpWindow.size(); ++i)
    {
        const Eigen::Vector3d velocity = RwgA * window.keyFrames[i].velocity / best.startScale;
        vpWindow[i]->SetVelocity(velocity.cast<float>());
    }

    return true;
}

} // namespace ORB_SLAM3
