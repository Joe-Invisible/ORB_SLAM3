#include "project/analysis/ReprojectionError.h"

#include <iostream>
#include <stdexcept>

void Require(bool value) {
    if (!value) {
        throw std::runtime_error("Reprojection diagnostic regression");
    }
}

int main() {
    using namespace project_analysis;
    const PinholeCalibration camera{200, 210, 160, 120, 10};
    const Eigen::Vector3d point(1, 2, 4);
    // Projection: (210,225), virtual right u=207.5.
    const auto exact = ComputeReprojectionError(camera, point, 210, 225, 207.5, 1);
    Require(exact.valid && exact.usesDepth && exact.norm == 0 && exact.chi2Full == 0);
    const auto offset = ComputeReprojectionError(camera, point, 213, 229, 209.5, 0.25);
    Require(offset.valid && offset.du == 3 && offset.dv == 4 && offset.norm == 5);
    Require(offset.rightError == 2 && offset.chi2Mono == 6.25 && offset.chi2Full == 7.25);
    const auto mono = ComputeReprojectionError(camera, point, 213, 229, -1, 0.25);
    Require(mono.valid && !mono.usesDepth && mono.chi2Full == mono.chi2Mono);
    Require(!ComputeReprojectionError(camera, Eigen::Vector3d(1, 2, -1), 0, 0, -1, 1).valid);
    Require(!ComputeReprojectionError(camera, point, 0, 0, -1, 0).valid);
    std::cout << "Pinhole/RGB-D reprojection, sign, octave weighting and invalid-depth tests passed\n";
}
