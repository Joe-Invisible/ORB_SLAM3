#include "DepthMotionCheck.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>

#include <Eigen/Eigenvalues>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace project_filtering {

namespace {

// The image is divided into blocks of this many pixels of the reduced image.
const int kBlockSize = 10;

// Only every second pixel in each direction is compared with earlier views.
const int kCompareStep = 2;

// Smallest share of the compared pixels of a patch that
const float kMinEntered = 0.4f;       // entered empty space, to count as moving
const float kMinEnteredToSpread = 0.9f;
const float kMinKnown = 0.3f;         // show the known room, to count as part of it
const float kMinMarkedBefore = 0.5f;  // were marked in the last image, to stay marked
const float kMinSteady = 0.5f;        // did not move for a short time, if never seen empty
const float kMinMarkedPlane = 0.5f;   // are marked on a flat surface, to mark all of it
const float kMinStill = 0.8f;         // did not move in the recent views, to be released

// Pixels without depth are marked up to this distance from a marked one.
const float kMaxFillDistance = 10.0f;

// Two patches are on the same plane if the cosine between their normals is larger.
const float kMinNormalCosine = 0.95f;
const int kMinPlanePixels = 15;

// Views farther away than this are not compared.
const float kMaxViewDistance = 1.5f;  // metres
const float kMaxViewAngle = 0.7f;     // radians

// One radian of rotation counts like this many metres when views are ranked.
const float kMetresPerRadian = 1.0f;

// Oldest views are dropped beyond this number.
const std::size_t kMaxStoredViews = 300;

// Points closer to the camera than this are ignored, in metres.
const float kMinDepth = 0.2f;

float AngleBetween(const Sophus::SE3f& a, const Sophus::SE3f& b)
{
    return (a.so3() * b.so3().inverse()).log().norm();
}

float DistanceBetween(const Sophus::SE3f& a, const Sophus::SE3f& b)
{
    return (a.inverse().translation() - b.inverse().translation()).norm();
}

}  // namespace

DepthMotionCheck::DepthMotionCheck(const cv::Matx33f& cameraMatrix,
                                   const std::vector<float>& distortion, cv::Size imageSize,
                                   const DepthMotionOptions& options)
    : options_(options),
      cameraMatrix_(cameraMatrix),
      distortion_(distortion),
      imageSize_(imageSize),
      size_(imageSize.width / options.reduction, imageSize.height / options.reduction)
{
    distortion_.resize(5, 0.0f);

    std::vector<cv::Point2f> pixels;
    for (int y = 0; y < size_.height; ++y)
        for (int x = 0; x < size_.width; ++x)
            pixels.emplace_back((x + 0.5f) * options_.reduction, (y + 0.5f) * options_.reduction);

    std::vector<cv::Point2f> undistorted;
    cv::undistortPoints(pixels, undistorted, cameraMatrix_, distortion_);

    rays_.reserve(undistorted.size());
    for (const cv::Point2f& point : undistorted)
    {
        rays_.emplace_back(point.x, point.y, 1.0f);
        maxSquaredRadius_ = std::max(maxSquaredRadius_, point.dot(point));
    }
}

// Pixel of the reduced image that shows a point in camera coordinates.
bool DepthMotionCheck::Project(const Eigen::Vector3f& cameraPoint, int& x, int& y) const
{
    if (cameraPoint.z() < kMinDepth)
        return false;

    const float a = cameraPoint.x() / cameraPoint.z();
    const float b = cameraPoint.y() / cameraPoint.z();
    const float r2 = a * a + b * b;

    // Outside the image the distortion model can fold back into it.
    if (r2 > maxSquaredRadius_)
        return false;

    const float radial = 1.0f + r2 * (distortion_[0] + r2 * (distortion_[1] + r2 * distortion_[4]));
    const float p1 = distortion_[2];
    const float p2 = distortion_[3];
    const float u = cameraMatrix_(0, 0) * (a * radial + 2 * p1 * a * b + p2 * (r2 + 2 * a * a)) + cameraMatrix_(0, 2);
    const float v = cameraMatrix_(1, 1) * (b * radial + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b) + cameraMatrix_(1, 2);

    x = static_cast<int>(std::floor(u / options_.reduction));
    y = static_cast<int>(std::floor(v / options_.reduction));
    return x >= 0 && y >= 0 && x < size_.width && y < size_.height;
}

void DepthMotionCheck::ReduceDepth(const cv::Mat& depth)
{
    depth_.create(size_, CV_32F);
    const int centre = options_.reduction / 2;

    for (int y = 0; y < size_.height; ++y)
    {
        const float* source = depth.ptr<float>(y * options_.reduction + centre);
        float* target = depth_.ptr<float>(y);

        for (int x = 0; x < size_.width; ++x)
        {
            const float value = source[x * options_.reduction + centre];
            target[x] = (value > 0.0f && value < options_.maxDepth) ? value : 0.0f;
        }
    }
}

// Marks pixels where the depth jumps and inner edges, such as the line between a
// foot and the floor.
//
// The inverse depth of a plane is linear in the image. Its second difference is
// therefore zero on planes, positive on inner edges and large at jumps.
cv::Mat DepthMotionCheck::FindEdges() const
{
    cv::Mat edges(size_, CV_8U, cv::Scalar(0));
    const cv::Rect image(cv::Point(0, 0), size_);
    const int reach = 2;

    for (int y = 0; y < size_.height; ++y)
    {
        for (int x = 0; x < size_.width; ++x)
        {
            const float z = depth_.at<float>(y, x);
            if (z <= 0.0f)
            {
                edges.at<unsigned char>(y, x) = 1;
                continue;
            }

            for (const cv::Point& step : {cv::Point(reach, 0), cv::Point(0, reach)})
            {
                const cv::Point before = cv::Point(x, y) - step;
                const cv::Point after = cv::Point(x, y) + step;
                if (!image.contains(before) || !image.contains(after))
                    continue;

                const float zBefore = depth_.at<float>(before);
                const float zAfter = depth_.at<float>(after);
                if (zBefore <= 0.0f || zAfter <= 0.0f)
                    continue;

                // Distance of the pixel from the line between its neighbours, in metres.
                const float expected = 2.0f / (1.0f / zBefore + 1.0f / zAfter);
                const float behind = z - expected;
                const float noise = 0.004f + 0.004f * z * z;

                const bool innerEdge = behind > 2.0f * noise;
                const bool jump = std::fabs(behind) > 0.03f + 2.0f * noise;
                if (innerEdge || jump)
                    edges.at<unsigned char>(y, x) = 1;
            }
        }
    }
    return edges;
}

// Numbers the connected surfaces between the edges, 0 where the depth is unknown.
cv::Mat DepthMotionCheck::FindSurfaces() const
{
    cv::Mat surfaces;
    cv::connectedComponents(FindEdges() == 0, surfaces, 4, CV_32S);

    // Pixels on edges join the neighbouring surface with the closest depth.
    const cv::Rect image(cv::Point(0, 0), size_);
    const int rounds = 3;
    for (int round = 0; round < rounds; ++round)
    {
        cv::Mat grown = surfaces.clone();
        for (int y = 0; y < size_.height; ++y)
        {
            for (int x = 0; x < size_.width; ++x)
            {
                const float z = depth_.at<float>(y, x);
                if (surfaces.at<int>(y, x) > 0 || z <= 0.0f)
                    continue;

                float smallest = 0.05f + 0.02f * z;
                for (const cv::Point& step : {cv::Point(1, 0), cv::Point(-1, 0), cv::Point(0, 1), cv::Point(0, -1)})
                {
                    const cv::Point next = cv::Point(x, y) + step;
                    if (!image.contains(next) || surfaces.at<int>(next) <= 0)
                        continue;

                    const float difference = std::fabs(depth_.at<float>(next) - z);
                    if (difference < smallest)
                    {
                        smallest = difference;
                        grown.at<int>(y, x) = surfaces.at<int>(next);
                    }
                }
            }
        }
        surfaces = grown;
    }
    return surfaces;
}

// Divides the surfaces into patches. An outline with a gap can join an object
// with the room. Patches keep the decisions local in this case.
void DepthMotionCheck::DividePatches()
{
    const cv::Mat surfaces = FindSurfaces();
    const int blocksPerRow = size_.width / kBlockSize + 1;

    patches_.create(size_, CV_32S);
    patchList_.clear();
    std::unordered_map<std::int64_t, int> numbers;

    for (int y = 0; y < size_.height; ++y)
    {
        for (int x = 0; x < size_.width; ++x)
        {
            const int surface = surfaces.at<int>(y, x);
            if (surface <= 0)
            {
                patches_.at<int>(y, x) = -1;
                continue;
            }

            const int block = (y / kBlockSize) * blocksPerRow + x / kBlockSize;
            const std::int64_t key = (static_cast<std::int64_t>(surface) << 32) | block;
            const auto number = numbers.emplace(key, static_cast<int>(patchList_.size()));
            if (number.second)
                patchList_.push_back(Patch());

            patches_.at<int>(y, x) = number.first->second;
            ++patchList_[number.first->second].pixels;
        }
    }

    // Patches are neighbours if they touch on the same surface.
    auto connect = [&](const cv::Point& a, const cv::Point& b) {
        const int first = patches_.at<int>(a);
        const int second = patches_.at<int>(b);
        if (first < 0 || second < 0 || first == second || surfaces.at<int>(a) != surfaces.at<int>(b))
            return;
        std::vector<int>& known = patchList_[first].neighbours;
        if (std::find(known.begin(), known.end(), second) != known.end())
            return;
        known.push_back(second);
        patchList_[second].neighbours.push_back(first);
    };
    for (int y = 0; y + 1 < size_.height; ++y)
    {
        for (int x = 0; x + 1 < size_.width; ++x)
        {
            connect({x, y}, {x + 1, y});
            connect({x, y}, {x, y + 1});
        }
    }
}

float DepthMotionCheck::DepthLimit(float depth) const
{
    return options_.limitBase + options_.limitPerMetre * depth;
}

// Compares a point in world coordinates with what an earlier view saw there.
DepthMotionCheck::Seen DepthMotionCheck::LookUp(const View& view, const Eigen::Vector3f& worldPoint) const
{
    const Eigen::Vector3f point = view.worldToCamera * worldPoint;
    int x = 0;
    int y = 0;
    if (!Project(point, x, y) || x < 1 || y < 1 || x >= size_.width - 1 || y >= size_.height - 1)
        return Seen::Unknown;

    // Neither the pose nor the outline of objects is exact: the closest and the
    // farthest depth nearby count.
    float closest = options_.maxDepth;
    float farthest = 0.0f;
    for (int v = y - 1; v <= y + 1; ++v)
    {
        const float* row = view.depth.ptr<float>(v);
        for (int u = x - 1; u <= x + 1; ++u)
        {
            if (row[u] <= 0.0f)
                return Seen::Unknown;
            closest = std::min(closest, row[u]);
            farthest = std::max(farthest, row[u]);
        }
    }

    const float limit = DepthLimit(point.z());
    if (closest - point.z() > limit)
        return Seen::Empty;
    if (point.z() - farthest > limit)
        return Seen::Unknown;
    return view.moving.at<unsigned char>(y, x) ? Seen::MovingSurface : Seen::RoomSurface;
}

// Stored views that are closest to the current one.
std::vector<const DepthMotionCheck::View*> DepthMotionCheck::ClosestViews() const
{
    std::vector<std::pair<float, const View*>> ranked;
    for (const View& view : views_)
    {
        const float distance = DistanceBetween(view.worldToCamera, worldToCamera_);
        const float angle = AngleBetween(view.worldToCamera, worldToCamera_);
        if (distance < kMaxViewDistance && angle < kMaxViewAngle)
            ranked.emplace_back(distance + kMetresPerRadian * angle, &view);
    }

    const std::size_t count = std::min<std::size_t>(ranked.size(), options_.comparedViews);
    std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end());

    std::vector<const View*> closest;
    for (std::size_t i = 0; i < count; ++i)
        closest.push_back(ranked[i].second);
    return closest;
}

// Counts for each patch what earlier views saw in its place.
void DepthMotionCheck::CompareWithViews()
{
    const std::vector<const View*> closest = ClosestViews();
    const Sophus::SE3f cameraToWorld = worldToCamera_.inverse();

    // Standing still can only be judged if the recent views cover the whole time.
    const bool enoughRecent = !recent_.empty() && time_ - recent_.front().time >= 0.9 * options_.stillSeconds;

    for (int y = kCompareStep / 2; y < size_.height; y += kCompareStep)
    {
        for (int x = kCompareStep / 2; x < size_.width; x += kCompareStep)
        {
            const int number = patches_.at<int>(y, x);
            if (number < 0)
                continue;

            Patch& patch = patchList_[number];
            ++patch.compared;
            const Eigen::Vector3f point = cameraToWorld * (depth_.at<float>(y, x) * rays_[y * size_.width + x]);

            int empty = 0;
            int room = 0;
            for (const View* view : closest)
            {
                const Seen seen = LookUp(*view, point);
                empty += seen == Seen::Empty;
                room += seen == Seen::RoomSurface;
            }

            int recentSame = 0;
            int recentEmpty = 0;
            double sameSince = time_;
            for (const View& view : recent_)
            {
                const Seen seen = LookUp(view, point);
                recentEmpty += seen == Seen::Empty;
                if (seen == Seen::RoomSurface || seen == Seen::MovingSurface)
                {
                    ++recentSame;
                    sameSince = std::min(sameSince, view.time);
                }
            }

            // One view alone can be wrong.
            const int emptyViews = empty + recentEmpty;
            if (emptyViews >= 2 && emptyViews > room)
                ++patch.entered;
            else if (room > 0)
                ++patch.known;

            if (enoughRecent && recentEmpty == 0 && recentSame > 0.7f * recent_.size())
                ++patch.still;
            if (recentEmpty == 0 && time_ - sameSince >= options_.steadySeconds)
                ++patch.steady;
        }
    }
}

void DepthMotionCheck::CompareWithLastImage()
{
    if (lastMoving_.empty())
        return;

    for (int y = 0; y < size_.height; ++y)
    {
        for (int x = 0; x < size_.width; ++x)
        {
            const int number = patches_.at<int>(y, x);
            const float lastZ = lastDepth_.at<float>(y, x);
            if (number < 0 || lastZ <= 0.0f)
                continue;

            // A mark ends where the object uncovered what is behind it.
            const float z = depth_.at<float>(y, x);
            const float limit = 0.10f + 0.03f * z;
            if (lastZ - z > limit)
                ++patchList_[number].covered;
            else if (z - lastZ < limit && lastMoving_.at<unsigned char>(y, x))
                ++patchList_[number].markedBefore;
        }
    }
}

// Plane through the points of each patch, in camera coordinates.
void DepthMotionCheck::FitPlanes()
{
    std::vector<Eigen::Matrix3f> squares(patchList_.size(), Eigen::Matrix3f::Zero());
    for (Patch& patch : patchList_)
        patch.centre.setZero();

    for (int y = 0; y < size_.height; ++y)
    {
        for (int x = 0; x < size_.width; ++x)
        {
            const int number = patches_.at<int>(y, x);
            if (number < 0)
                continue;
            const Eigen::Vector3f point = depth_.at<float>(y, x) * rays_[y * size_.width + x];
            patchList_[number].centre += point;
            squares[number] += point * point.transpose();
        }
    }

    for (std::size_t i = 0; i < patchList_.size(); ++i)
    {
        Patch& patch = patchList_[i];
        patch.centre /= patch.pixels;
        const Eigen::Matrix3f covariance = squares[i] / patch.pixels - patch.centre * patch.centre.transpose();
        patch.normal = Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f>(covariance).eigenvectors().col(0);
    }
}

bool DepthMotionCheck::OnSamePlane(const Patch& a, const Patch& b) const
{
    if (a.pixels < kMinPlanePixels || b.pixels < kMinPlanePixels)
        return false;

    const Eigen::Vector3f between = b.centre - a.centre;
    const float allowed = 0.02f + 0.01f * a.centre.z();
    return std::fabs(a.normal.dot(b.normal)) > kMinNormalCosine && std::fabs(a.normal.dot(between)) < allowed &&
           std::fabs(b.normal.dot(between)) < allowed;
}

// Patches that entered empty space count only if enough of them are connected.
std::vector<bool> DepthMotionCheck::FindEntered() const
{
    std::vector<bool> candidate(patchList_.size(), false);
    for (std::size_t i = 0; i < patchList_.size(); ++i)
        candidate[i] = patchList_[i].entered >= 3 && patchList_[i].entered > kMinEntered * patchList_[i].compared;

    std::vector<bool> entered(patchList_.size(), false);
    std::vector<bool> visited(patchList_.size(), false);
    for (std::size_t i = 0; i < patchList_.size(); ++i)
    {
        if (!candidate[i] || visited[i])
            continue;

        std::vector<int> group(1, static_cast<int>(i));
        visited[i] = true;
        int enteredPixels = 0;
        for (std::size_t next = 0; next < group.size(); ++next)
        {
            const Patch& patch = patchList_[group[next]];
            enteredPixels += patch.entered;
            for (int neighbour : patch.neighbours)
            {
                if (!candidate[neighbour] || visited[neighbour])
                    continue;
                visited[neighbour] = true;
                group.push_back(neighbour);
            }
        }

        if (enteredPixels >= options_.minEnteredPixels)
            for (int member : group)
                entered[member] = true;
    }
    return entered;
}

void DepthMotionCheck::DecideMoving()
{
    const std::vector<bool> enteredPatches = FindEntered();
    std::vector<bool> showsRoom(patchList_.size(), false);

    // Nothing can clear a wrong mark while the pose is unknown.
    const bool marksExpired = !tracked_ && time_ - lastTrackedTime_ > options_.maxSecondsWithoutPose;

    for (std::size_t i = 0; i < patchList_.size(); ++i)
    {
        Patch& patch = patchList_[i];
        const bool entered = enteredPatches[i];
        const bool known = patch.known > kMinKnown * patch.compared;
        const bool steady = tracked_ && patch.steady > kMinSteady * patch.compared;
        const bool markedBefore = patch.markedBefore > kMinMarkedBefore * patch.pixels && !marksExpired;

        patch.released = tracked_ && patch.still > kMinStill * patch.compared;
        patch.moving = !patch.released && (entered || (markedBefore && !known && !steady));
        showsRoom[i] = known && !patch.moving;
    }
    SpreadOnPlanes(showsRoom);
    CompleteMarkedPlanes();
}

// Marks the rest of large flat objects. A box that slides along its own plane
// enters empty space only with its front edge. Its middle looks as if it stood
// still, and other parts are in places that no earlier view has covered.
//
// Patches are marked if they continue the plane of a moving patch that is almost
// completely in empty space. Patches on an outline show two surfaces and do not
// count. Known parts of the room are never marked.
//
// Without a pose, a mark only grows over patches that were just covered by
// something closer. It would otherwise spread from the object to the floor.
void DepthMotionCheck::SpreadOnPlanes(const std::vector<bool>& showsRoom)
{
    std::vector<int> queue;
    for (std::size_t i = 0; i < patchList_.size(); ++i)
    {
        const Patch& patch = patchList_[i];
        const bool certain = !tracked_ || patch.entered > kMinEnteredToSpread * patch.compared;
        if (patch.moving && certain)
            queue.push_back(static_cast<int>(i));
    }

    for (std::size_t next = 0; next < queue.size(); ++next)
    {
        const int from = queue[next];
        for (int to : patchList_[from].neighbours)
        {
            if (patchList_[to].moving || showsRoom[to] || !OnSamePlane(patchList_[from], patchList_[to]))
                continue;
            const Patch& patch = patchList_[to];
            const bool growsHere = patch.markedBefore + patch.covered > kMinMarkedBefore * patch.pixels;
            if (!tracked_ && !growsHere)
                continue;

            patchList_[to].moving = true;
            patchList_[to].released = false;
            queue.push_back(to);
        }
    }
}

// Closes holes in marked flat objects: if most of a flat surface is marked, all
// of it is. Holes would otherwise grow while the pose is unknown, and features
// in them can pull the camera pose along with the object.
void DepthMotionCheck::CompleteMarkedPlanes()
{
    std::vector<bool> visited(patchList_.size(), false);
    for (std::size_t i = 0; i < patchList_.size(); ++i)
    {
        if (visited[i] || !patchList_[i].moving)
            continue;

        std::vector<int> plane(1, static_cast<int>(i));
        visited[i] = true;
        int pixels = 0;
        int movingPixels = 0;
        for (std::size_t next = 0; next < plane.size(); ++next)
        {
            const Patch& patch = patchList_[plane[next]];
            pixels += patch.pixels;
            movingPixels += patch.moving ? patch.pixels : 0;
            for (int neighbour : patch.neighbours)
            {
                if (visited[neighbour] || !OnSamePlane(patch, patchList_[neighbour]))
                    continue;
                visited[neighbour] = true;
                plane.push_back(neighbour);
            }
        }

        if (movingPixels <= kMinMarkedPlane * pixels)
            continue;
        for (int member : plane)
        {
            patchList_[member].moving = true;
            patchList_[member].released = false;
        }
    }
}

cv::Mat DepthMotionCheck::MovingPixels() const
{
    cv::Mat moving(size_, CV_8U, cv::Scalar(0));
    for (int y = 0; y < size_.height; ++y)
    {
        for (int x = 0; x < size_.width; ++x)
        {
            const int number = patches_.at<int>(y, x);
            if (number >= 0 && patchList_[number].moving)
                moving.at<unsigned char>(y, x) = 255;
        }
    }
    return moving;
}

// Pixels without depth take the label of the nearest pixel with depth, such as
// the shadow beside an object. Larger areas without depth stay unmarked.
cv::Mat DepthMotionCheck::FillUnknownDepth(const cv::Mat& moving) const
{
    const cv::Mat unknown = patches_ < 0;
    if (cv::countNonZero(unknown) == size_.area())
        return moving.clone();

    cv::Mat distance;
    cv::Mat nearest;
    cv::distanceTransform(unknown, distance, nearest, cv::DIST_L2, 3, cv::DIST_LABEL_PIXEL);

    std::vector<unsigned char> values(size_.area() + 1, 0);
    for (int y = 0; y < size_.height; ++y)
        for (int x = 0; x < size_.width; ++x)
            if (!unknown.at<unsigned char>(y, x))
                values[nearest.at<int>(y, x)] = moving.at<unsigned char>(y, x);

    cv::Mat filled(size_, CV_8U);
    for (int y = 0; y < size_.height; ++y)
    {
        for (int x = 0; x < size_.width; ++x)
        {
            const bool close = distance.at<float>(y, x) < kMaxFillDistance;
            filled.at<unsigned char>(y, x) = close ? values[nearest.at<int>(y, x)] : 0;
        }
    }
    return filled;
}

cv::Mat DepthMotionCheck::FindMoving(const cv::Mat& depth, double time, const Sophus::SE3f& worldToCamera,
                                     bool tracked)
{
    CV_Assert(depth.type() == CV_32F && depth.size() == imageSize_);

    time_ = time;
    worldToCamera_ = worldToCamera;
    tracked_ = tracked;

    ReduceDepth(depth);
    DividePatches();
    FitPlanes();
    if (tracked_)
        CompareWithViews();
    CompareWithLastImage();
    DecideMoving();

    cv::Mat mask = FillUnknownDepth(MovingPixels());
    movingShare_ = static_cast<float>(cv::countNonZero(mask)) / size_.area();

    if (options_.widen > 0)
    {
        const int side = 2 * options_.widen + 1;
        cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(side, side)));
    }

    cv::Mat fullMask;
    cv::resize(mask, fullMask, imageSize_, 0, 0, cv::INTER_NEAREST);
    return fullMask;
}

// An object that was put down becomes part of the room. Older views still show
// empty space there, which no longer holds.
void DepthMotionCheck::ForgetEmptySpace()
{
    const Sophus::SE3f cameraToWorld = worldToCamera_.inverse();
    for (int y = 0; y < size_.height; ++y)
    {
        for (int x = 0; x < size_.width; ++x)
        {
            const int number = patches_.at<int>(y, x);
            if (number < 0 || !patchList_[number].released || patchList_[number].entered == 0)
                continue;

            const Eigen::Vector3f point = cameraToWorld * (depth_.at<float>(y, x) * rays_[y * size_.width + x]);
            for (View& view : views_)
            {
                if (LookUp(view, point) != Seen::Empty)
                    continue;
                int u = 0;
                int v = 0;
                Project(view.worldToCamera * point, u, v);
                view.depth.at<float>(v, u) = 0.0f;
            }
        }
    }
}

void DepthMotionCheck::StoreView()
{
    View view;
    view.time = time_;
    view.worldToCamera = worldToCamera_;
    view.depth = depth_.clone();
    cv::dilate(lastMoving_, view.moving, cv::Mat::ones(5, 5, CV_8U));

    if (recent_.empty() || time_ - recent_.back().time >= options_.stillSeconds / options_.recentViews)
        recent_.push_back(view);
    while (time_ - recent_.front().time > options_.stillSeconds)
        recent_.pop_front();

    if (!views_.empty())
    {
        const View& last = views_.back();
        const bool moved = DistanceBetween(last.worldToCamera, worldToCamera_) > options_.viewDistance ||
                           AngleBetween(last.worldToCamera, worldToCamera_) > options_.viewAngle;
        if (!moved && time_ - last.time < options_.viewSeconds)
            return;
    }
    views_.push_back(view);
    if (views_.size() > kMaxStoredViews)
        views_.pop_front();
}

void DepthMotionCheck::Update(const Sophus::SE3f& worldToCamera, bool tracked)
{
    worldToCamera_ = worldToCamera;
    tracked_ = tracked;
    lastMoving_ = MovingPixels();
    depth_.copyTo(lastDepth_);

    if (tracked)
    {
        lastTrackedTime_ = time_;
        ForgetEmptySpace();
        StoreView();
    }
    else
    {
        // Without a pose it is unknown whether something stood still.
        recent_.clear();
    }
}

void DepthMotionCheck::MoveWorld(const Sophus::SE3f& newFromOld)
{
    const Sophus::SE3f oldFromNew = newFromOld.inverse();
    for (View& view : views_)
        view.worldToCamera = view.worldToCamera * oldFromNew;
    for (View& view : recent_)
        view.worldToCamera = view.worldToCamera * oldFromNew;
}

void DepthMotionCheck::ForgetRoom()
{
    views_.clear();
    recent_.clear();
}

}  // namespace project_filtering
