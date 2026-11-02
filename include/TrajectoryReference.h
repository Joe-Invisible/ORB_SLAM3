#ifndef ORB_SLAM3_TRAJECTORY_REFERENCE_H
#define ORB_SLAM3_TRAJECTORY_REFERENCE_H

#include "KeyFrame.h"

namespace ORB_SLAM3
{

// Historical frames can reference culled keyframes. A culled keyframe with no
// surviving parent cannot anchor a pose; neither can a reset/detached keyframe.
// Optionally accumulate the original child-to-ancestor transform for export.
inline KeyFrame* ResolveTrajectoryReference(KeyFrame* reference,
                                            Sophus::SE3f* childToAncestor = nullptr)
{
    while(reference && reference->isBad())
    {
        if(childToAncestor)
            *childToAncestor = *childToAncestor * reference->mTcp;
        reference = reference->GetParent();
    }
    return reference && reference->GetMap() ? reference : nullptr;
}

} // namespace ORB_SLAM3

#endif
