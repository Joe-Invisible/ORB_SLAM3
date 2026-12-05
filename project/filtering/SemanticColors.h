#pragma once

#include "SemanticBelief.h"

namespace project_filtering {

struct SemanticColor {
    unsigned char red;
    unsigned char green;
    unsigned char blue;
};

inline SemanticColor ColorForPoint(PointClassification classification) {
    switch (classification) {
        case PointClassification::Static: return {24, 170, 81};
        case PointClassification::Dynamic: return {230, 56, 75};
        case PointClassification::Unknown: return {58, 149, 231};
    }
    return {58, 149, 231};
}

}  // namespace project_filtering
