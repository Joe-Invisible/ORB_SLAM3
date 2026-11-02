#include "IrtspImuAdapter.h"
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>

void require(bool condition) {
    if (!condition) throw std::runtime_error("Adapter test failed");
}
void fails(const std::function<void()>& f) {
    bool rejected = false;
    try { f(); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected);
}
int main() {
    // Independent staggered clocks, affine signals: interpolation must be exact.
    std::vector<RawImuSample> g, a;
    for (int i=0; i<11; ++i) {
        const double t = 1.0 + .01*i;
        g.push_back({1000000000LL+10000000LL*i, t, 2*t, -t, 3});
        const double ta = t+.0025;
        a.push_back({1002500000LL+10000000LL*i, ta, -ta, -2*ta, -9.81});
    }
    const std::vector<CameraSample> c{{1004000000, "a"}, {1037000000, "b"}, {1070000000, "c"}};
    const auto out = AdaptIrtspImu(g,a,c,15000000);
    require(out.front().timestamp_ns == c.front().timestamp_ns);
    require(out.back().timestamp_ns == c.back().timestamp_ns);
    for (const auto& m : out) {
        double t = m.timestamp_ns*1e-9;
        require(std::abs(m.gyro_x-2*t)<1e-12 && std::abs(m.gyro_y+t)<1e-12);
        require(std::abs(m.accel_x-t)<1e-12 && std::abs(m.accel_y-2*t)<1e-12);
        require(std::abs(m.accel_z-9.81)<1e-12);
    }
    // A camera timestamp coincides with a gyro timestamp; it must occur once.
    require(out.size()==9);
    // Integral of affine specific force must survive all inserted frame boundaries.
    double integral=0;
    for (std::size_t i=1; i<out.size(); ++i)
        integral += .5*(out[i-1].accel_x+out[i].accel_x)*(out[i].timestamp_ns-out[i-1].timestamp_ns)*1e-9;
    require(std::abs(integral - .5*(1.07*1.07-1.004*1.004))<1e-12);
    auto duplicate=g; duplicate[2].timestamp_ns=duplicate[1].timestamp_ns;
    fails([&]{AdaptIrtspImu(duplicate,a,c,15000000);});
    auto gap=a; gap.erase(gap.begin()+4);
    fails([&]{AdaptIrtspImu(g,gap,c,15000000);});
    auto nan=a; nan[3].x=std::numeric_limits<double>::quiet_NaN();
    fails([&]{AdaptIrtspImu(g,nan,c,15000000);});
    auto uncovered=c; uncovered[0].timestamp_ns=1000000000;
    fails([&]{AdaptIrtspImu(g,a,uncovered,15000000);});
    require(a[0].z == -9.81); // Raw storage remains unchanged.
    std::cout << "iRTSP adapter tests passed (independent clocks, boundaries, sign, integration, failures).\n";
}
