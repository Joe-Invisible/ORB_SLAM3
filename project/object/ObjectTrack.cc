#include "project/object/ObjectTrack.h"

#include <stdexcept>
#include <string>

namespace project_object {

ObjectInstanceObservation ObserveInstance(const ObjectFrameObservation& frame, int label) {
    const project_filtering::InstanceSegmentation& segmentation = frame.segmentation;

    const bool labelInRange =
        label > 0 && static_cast<std::size_t>(label) < segmentation.instances.size();
    if (!labelInRange || !segmentation.instances[label].isValid()) {
        throw std::invalid_argument("ObserveInstance: label " + std::to_string(label) +
                                    " is not a valid instance of frame " +
                                    std::to_string(frame.frame));
    }

    ObjectInstanceObservation observation;
    observation.frame = frame.frame;
    observation.timestamp = frame.timestamp;
    observation.label = label;
    observation.instance = segmentation.instances[label];
    observation.image = frame.image;
    observation.hasPose = frame.hasPose;
    observation.Tcw = frame.Tcw;
    observation.map = frame.map;

    // Comparison yields 255 where the label matches, 0 elsewhere. The result
    // is a new matrix, so it does not keep the full label image alive.
    observation.mask = segmentation.labels(observation.instance.box) == label;

    for (const ObjectFeature& feature : frame.features) {
        if (feature.instance == label) {
            observation.features.push_back(feature);
        }
    }

    return observation;
}

}  // namespace project_object
