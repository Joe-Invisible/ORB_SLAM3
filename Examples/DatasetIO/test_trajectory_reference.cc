#include "TrajectoryReference.h"
#include "Map.h"
#include "KeyFrameDatabase.h"

#include <iostream>
#include <stdexcept>

using namespace ORB_SLAM3;

namespace
{
// Build real keyframe histories without feature extraction or map ownership.
class ReferenceKeyFrame : public KeyFrame
{
public:
    explicit ReferenceKeyFrame(Map* map, unsigned long id = 1,
                               KeyFrameDatabase* database = nullptr) : KeyFrame()
    {
        mpMap = map;
        mnId = id;
        mpKeyFrameDB = database;
        SetPose(Sophus::SE3f());
    }

    void Cull(KeyFrame* parent, const Sophus::SE3f& transform)
    {
        mbBad = true;
        mpParent = parent;
        mTcp = transform;
    }
};

void require(bool condition, const char* message)
{
    if(!condition)
        throw std::runtime_error(message);
}
}

int main()
{
    Map map(0), otherMap(100);
    ReferenceKeyFrame root(&map), parent(&map), child(&map), orphan(&map);
    const Sophus::SE3f first(Sophus::SO3f::exp(Eigen::Vector3f(0, 0, 0.3f)),
                             Eigen::Vector3f(1, 2, 3));
    const Sophus::SE3f second(Sophus::SO3f::exp(Eigen::Vector3f(0.2f, 0, 0)),
                              Eigen::Vector3f(-1, 0.5f, 2));

    require(ResolveTrajectoryReference(nullptr) == nullptr, "null reference");
    require(ResolveTrajectoryReference(&root) == &root, "live reference");

    // This reproduces the failed traversal: a bad keyframe's parent is null.
    orphan.Cull(nullptr, first);
    require(ResolveTrajectoryReference(&orphan) == nullptr, "culled orphan");
    child.Cull(&orphan, second);
    require(ResolveTrajectoryReference(&child) == nullptr, "chain ending at orphan");

    parent.Cull(&root, second);
    child.Cull(&parent, first);
    require(ResolveTrajectoryReference(&child) == &root, "live ancestor");
    Sophus::SE3f transform = second;
    require(ResolveTrajectoryReference(&child, &transform) == &root, "export ancestor");
    require((transform.matrix() - (second * first * second).matrix()).norm() < 1e-5f,
            "child-to-ancestor transform order");

    // A reset can detach a still allocated reference; it must not be exported.
    ReferenceKeyFrame detached(nullptr);
    require(ResolveTrajectoryReference(&detached) == nullptr, "detached keyframe");
    ReferenceKeyFrame other(&otherMap);
    require(ResolveTrajectoryReference(&other) == &other, "preserve other map history");

    // Reproduce culling of an unparented non-origin keyframe with a child.
    // SetBadFlag's fallback calls child.ChangeParent(nullptr).
    ORBVocabulary vocabulary;
    KeyFrameDatabase database(vocabulary);
    ReferenceKeyFrame unparented(&map, 10, &database), dependent(&map, 11, &database);
    dependent.ChangeParent(&unparented);
    require(unparented.hasChild(&dependent), "register child with live parent");
    unparented.SetBadFlag();
    require(unparented.isBad(), "cull unparented keyframe");
    require(dependent.GetParent() == nullptr, "detach child without dereferencing null");
    require(!dependent.isBad(), "preserve surviving child");
    require(ResolveTrajectoryReference(&unparented) == nullptr, "reject culled root history");
    require(ResolveTrajectoryReference(&dependent) == &dependent, "surviving root reference");

    std::cout << "Trajectory reference regressions passed: null, orphan, detached, "
                 "live ancestry, transform composition, other-map history and root culling.\n";
}
