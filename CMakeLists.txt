cmake_minimum_required(VERSION 2.8)
project(ORB_SLAM3)

IF(NOT CMAKE_BUILD_TYPE)
  SET(CMAKE_BUILD_TYPE Release)
ENDIF()

MESSAGE("Build type: " ${CMAKE_BUILD_TYPE})

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}  -Wall   -O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall   -O3")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -march=native")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")

# Check C++14 support
include(CheckCXXCompilerFlag)
CHECK_CXX_COMPILER_FLAG("-std=c++14" COMPILER_SUPPORTS_CXX14)

if(COMPILER_SUPPORTS_CXX14)
   set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14")
   add_definitions(-DCOMPILEDWITHC11)
   message(STATUS "Using flag -std=c++14.")
else()
   message(FATAL_ERROR "The compiler ${CMAKE_CXX_COMPILER} has no C++14 support.")
endif()

LIST(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake_modules)

find_package(OpenCV 4.4)
   if(NOT OpenCV_FOUND)
      message(FATAL_ERROR "OpenCV > 4.4 not found.")
   endif()

MESSAGE("OPENCV VERSION:")
MESSAGE(${OpenCV_VERSION})

find_package(Eigen3 3.1.0 REQUIRED)
find_package(Pangolin REQUIRED)
find_package(realsense2)

include_directories(
${PROJECT_SOURCE_DIR}
${PROJECT_SOURCE_DIR}/include
${PROJECT_SOURCE_DIR}/include/CameraModels
${PROJECT_SOURCE_DIR}/Thirdparty/Sophus
${EIGEN3_INCLUDE_DIR}
${Pangolin_INCLUDE_DIRS}
)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)

add_library(${PROJECT_NAME} SHARED
src/System.cc
src/Tracking.cc
src/LocalMapping.cc
src/LoopClosing.cc
src/ORBextractor.cc
src/ORBmatcher.cc
src/FrameDrawer.cc
project/analysis/ReprojectionLogger.cc
project/filtering/AsyncSemantics.cc
project/filtering/DepthMotionCheck.cc
project/inertial/WindowedInertialBA.cc
project/inertial/WindowedBAFile.cc
project/inertial/WindowedInertialRefinement.cc
project/inertial/EarlyLossRecovery.cc
project/inertial/WindowedBAWindow.cc
project/inertial/ImuInitScaleGate.cc
project/inertial/InertialBA2Turning.cc
src/Converter.cc
src/MapPoint.cc
src/KeyFrame.cc
src/Atlas.cc
src/Map.cc
src/MapDrawer.cc
src/Optimizer.cc
src/Frame.cc
src/KeyFrameDatabase.cc
src/Sim3Solver.cc
src/Viewer.cc
src/ImuTypes.cc
src/G2oTypes.cc
src/CameraModels/Pinhole.cpp
src/CameraModels/KannalaBrandt8.cpp
src/OptimizableTypes.cpp
src/MLPnPsolver.cpp
src/GeometricTools.cc
src/TwoViewReconstruction.cc
src/Config.cc
src/Settings.cc
include/System.h
include/Tracking.h
include/LocalMapping.h
include/LoopClosing.h
include/ORBextractor.h
include/ORBmatcher.h
include/FrameDrawer.h
include/Converter.h
include/MapPoint.h
include/KeyFrame.h
include/Atlas.h
include/Map.h
include/MapDrawer.h
include/Optimizer.h
include/Frame.h
include/KeyFrameDatabase.h
include/Sim3Solver.h
include/Viewer.h
include/ImuTypes.h
include/G2oTypes.h
include/CameraModels/GeometricCamera.h
include/CameraModels/Pinhole.h
include/CameraModels/KannalaBrandt8.h
include/OptimizableTypes.h
include/MLPnPsolver.h
include/GeometricTools.h
include/TwoViewReconstruction.h
include/SerializationUtils.h
include/Config.h
include/Settings.h)

add_subdirectory(Thirdparty/g2o)

target_link_libraries(${PROJECT_NAME}
${OpenCV_LIBS}
${EIGEN3_LIBS}
${Pangolin_LIBRARIES}
${PROJECT_SOURCE_DIR}/Thirdparty/DBoW2/lib/libDBoW2.so
${PROJECT_SOURCE_DIR}/Thirdparty/g2o/lib/libg2o.so
-lboost_serialization
-lcrypto
)

# If RealSense SDK is found the library is added and its examples compiled
if(realsense2_FOUND)
    include_directories(${PROJECT_NAME}
    ${realsense_INCLUDE_DIR}
    )
    target_link_libraries(${PROJECT_NAME}
    ${realsense2_LIBRARY}
    )
endif()


# Build examples

# RGB-D examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/RGB-D)

add_executable(rgbd_tum
        Examples/RGB-D/rgbd_tum.cc)
target_link_libraries(rgbd_tum ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(rgbd_realsense_D435i
            Examples/RGB-D/rgbd_realsense_D435i.cc)
    target_link_libraries(rgbd_realsense_D435i ${PROJECT_NAME})
endif()


# RGB-D inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/RGB-D-Inertial)

if(realsense2_FOUND)
    add_executable(rgbd_inertial_realsense_D435i
            Examples/RGB-D-Inertial/rgbd_inertial_realsense_D435i.cc)
    target_link_libraries(rgbd_inertial_realsense_D435i ${PROJECT_NAME})
endif()

#Stereo examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Stereo)

add_executable(stereo_kitti
        Examples/Stereo/stereo_kitti.cc)
target_link_libraries(stereo_kitti ${PROJECT_NAME})

add_executable(stereo_euroc
        Examples/Stereo/stereo_euroc.cc)
target_link_libraries(stereo_euroc ${PROJECT_NAME})

add_executable(stereo_tum_vi
        Examples/Stereo/stereo_tum_vi.cc)
target_link_libraries(stereo_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_realsense_t265
            Examples/Stereo/stereo_realsense_t265.cc)
    target_link_libraries(stereo_realsense_t265 ${PROJECT_NAME})

    add_executable(stereo_realsense_D435i
            Examples/Stereo/stereo_realsense_D435i.cc)
    target_link_libraries(stereo_realsense_D435i ${PROJECT_NAME})
endif()

#Monocular examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Monocular)

add_executable(mono_tum
        Examples/Monocular/mono_tum.cc)
target_link_libraries(mono_tum ${PROJECT_NAME})

add_executable(mono_kitti
        Examples/Monocular/mono_kitti.cc)
target_link_libraries(mono_kitti ${PROJECT_NAME})

add_executable(mono_euroc
        Examples/Monocular/mono_euroc.cc)
target_link_libraries(mono_euroc ${PROJECT_NAME})

add_executable(mono_tum_vi
        Examples/Monocular/mono_tum_vi.cc)
target_link_libraries(mono_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_realsense_t265
            Examples/Monocular/mono_realsense_t265.cc)
    target_link_libraries(mono_realsense_t265 ${PROJECT_NAME})

    add_executable(mono_realsense_D435i
            Examples/Monocular/mono_realsense_D435i.cc)
    target_link_libraries(mono_realsense_D435i ${PROJECT_NAME})
endif()

# Live monocular example
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/project/legacy/monocular_live)

add_executable(mono_live
        project/legacy/monocular_live/mono_live.cc)

target_link_libraries(mono_live ${PROJECT_NAME})

#Monocular inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Monocular-Inertial)

add_executable(mono_inertial_euroc
        Examples/Monocular-Inertial/mono_inertial_euroc.cc)
target_link_libraries(mono_inertial_euroc ${PROJECT_NAME})

add_executable(mono_inertial_tum_vi
        Examples/Monocular-Inertial/mono_inertial_tum_vi.cc)
target_link_libraries(mono_inertial_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_inertial_realsense_t265
            Examples/Monocular-Inertial/mono_inertial_realsense_t265.cc)
    target_link_libraries(mono_inertial_realsense_t265 ${PROJECT_NAME})

    add_executable(mono_inertial_realsense_D435i
            Examples/Monocular-Inertial/mono_inertial_realsense_D435i.cc)
    target_link_libraries(mono_inertial_realsense_D435i ${PROJECT_NAME})
endif()

#Stereo Inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Stereo-Inertial)

add_executable(stereo_inertial_euroc
        Examples/Stereo-Inertial/stereo_inertial_euroc.cc)
target_link_libraries(stereo_inertial_euroc ${PROJECT_NAME})

add_executable(stereo_inertial_tum_vi
        Examples/Stereo-Inertial/stereo_inertial_tum_vi.cc)
target_link_libraries(stereo_inertial_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_inertial_realsense_t265
            Examples/Stereo-Inertial/stereo_inertial_realsense_t265.cc)
    target_link_libraries(stereo_inertial_realsense_t265 ${PROJECT_NAME})

    add_executable(stereo_inertial_realsense_D435i
            Examples/Stereo-Inertial/stereo_inertial_realsense_D435i.cc)
    target_link_libraries(stereo_inertial_realsense_D435i ${PROJECT_NAME})
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Calibration)
if(realsense2_FOUND)
    add_executable(recorder_realsense_D435i
            Examples/Calibration/recorder_realsense_D435i.cc)
    target_link_libraries(recorder_realsense_D435i ${PROJECT_NAME})

    add_executable(recorder_realsense_T265
            Examples/Calibration/recorder_realsense_T265.cc)
    target_link_libraries(recorder_realsense_T265 ${PROJECT_NAME})
endif()

#Old examples

# RGB-D examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/RGB-D)

add_executable(rgbd_tum_old
        Examples_old/RGB-D/rgbd_tum.cc)
target_link_libraries(rgbd_tum_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(rgbd_realsense_D435i_old
            Examples_old/RGB-D/rgbd_realsense_D435i.cc)
    target_link_libraries(rgbd_realsense_D435i_old ${PROJECT_NAME})
endif()


# RGB-D inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/RGB-D-Inertial)

if(realsense2_FOUND)
    add_executable(rgbd_inertial_realsense_D435i_old
            Examples_old/RGB-D-Inertial/rgbd_inertial_realsense_D435i.cc)
    target_link_libraries(rgbd_inertial_realsense_D435i_old ${PROJECT_NAME})
endif()

#Stereo examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Stereo)

add_executable(stereo_kitti_old
        Examples_old/Stereo/stereo_kitti.cc)
target_link_libraries(stereo_kitti_old ${PROJECT_NAME})

add_executable(stereo_euroc_old
        Examples_old/Stereo/stereo_euroc.cc)
target_link_libraries(stereo_euroc_old ${PROJECT_NAME})

add_executable(stereo_tum_vi_old
        Examples_old/Stereo/stereo_tum_vi.cc)
target_link_libraries(stereo_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_realsense_t265_old
            Examples_old/Stereo/stereo_realsense_t265.cc)
    target_link_libraries(stereo_realsense_t265_old ${PROJECT_NAME})

    add_executable(stereo_realsense_D435i_old
            Examples_old/Stereo/stereo_realsense_D435i.cc)
    target_link_libraries(stereo_realsense_D435i_old ${PROJECT_NAME})
endif()

#Monocular examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Monocular)

add_executable(mono_tum_old
        Examples_old/Monocular/mono_tum.cc)
target_link_libraries(mono_tum_old ${PROJECT_NAME})

add_executable(mono_kitti_old
        Examples_old/Monocular/mono_kitti.cc)
target_link_libraries(mono_kitti_old ${PROJECT_NAME})

add_executable(mono_euroc_old
        Examples_old/Monocular/mono_euroc.cc)
target_link_libraries(mono_euroc_old ${PROJECT_NAME})

add_executable(mono_tum_vi_old
        Examples_old/Monocular/mono_tum_vi.cc)
target_link_libraries(mono_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_realsense_t265_old
            Examples_old/Monocular/mono_realsense_t265.cc)
    target_link_libraries(mono_realsense_t265_old ${PROJECT_NAME})

    add_executable(mono_realsense_D435i_old
            Examples_old/Monocular/mono_realsense_D435i.cc)
    target_link_libraries(mono_realsense_D435i_old ${PROJECT_NAME})
endif()

#Monocular inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Monocular-Inertial)

add_executable(mono_inertial_euroc_old
        Examples_old/Monocular-Inertial/mono_inertial_euroc.cc)
target_link_libraries(mono_inertial_euroc_old ${PROJECT_NAME})

add_executable(mono_inertial_tum_vi_old
        Examples_old/Monocular-Inertial/mono_inertial_tum_vi.cc)
target_link_libraries(mono_inertial_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_inertial_realsense_t265_old
            Examples_old/Monocular-Inertial/mono_inertial_realsense_t265.cc)
    target_link_libraries(mono_inertial_realsense_t265_old ${PROJECT_NAME})

    add_executable(mono_inertial_realsense_D435i_old
            Examples_old/Monocular-Inertial/mono_inertial_realsense_D435i.cc)
    target_link_libraries(mono_inertial_realsense_D435i_old ${PROJECT_NAME})
endif()

#Stereo Inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Stereo-Inertial)

add_executable(stereo_inertial_euroc_old
        Examples_old/Stereo-Inertial/stereo_inertial_euroc.cc)
target_link_libraries(stereo_inertial_euroc_old ${PROJECT_NAME})

add_executable(stereo_inertial_tum_vi_old
        Examples_old/Stereo-Inertial/stereo_inertial_tum_vi.cc)
target_link_libraries(stereo_inertial_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_inertial_realsense_t265_old
            Examples_old/Stereo-Inertial/stereo_inertial_realsense_t265.cc)
    target_link_libraries(stereo_inertial_realsense_t265_old ${PROJECT_NAME})

    add_executable(stereo_inertial_realsense_D435i_old
            Examples_old/Stereo-Inertial/stereo_inertial_realsense_D435i.cc)
    target_link_libraries(stereo_inertial_realsense_D435i_old ${PROJECT_NAME})
endif()

include_directories(${PROJECT_SOURCE_DIR}/project/dataset)

add_executable(orbslam_dataset_player
    project/apps/orbslam_dataset_player.cc
    project/dataset/DatasetReader.cc
    project/dataset/IrtspImuAdapter.cc
)

target_link_libraries(orbslam_dataset_player
    ${PROJECT_NAME}
)

set_target_properties(orbslam_dataset_player PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/project/apps
)

add_executable(test_trajectory_reference EXCLUDE_FROM_ALL
    project/tests/test_trajectory_reference.cc
)
target_link_libraries(test_trajectory_reference ${PROJECT_NAME})
set_target_properties(test_trajectory_reference PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}
)

# Project live sources and generic dataset recording.

include_directories(
    ${PROJECT_SOURCE_DIR}/project/live
    ${PROJECT_SOURCE_DIR}/project/dataset
)

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GSTREAMER REQUIRED
    gstreamer-1.0
    gstreamer-app-1.0
    gstreamer-video-1.0
)

include_directories(${GSTREAMER_INCLUDE_DIRS})
link_directories(${GSTREAMER_LIBRARY_DIRS})
add_definitions(${GSTREAMER_CFLAGS_OTHER})

add_executable(live_runner
    project/apps/live_main.cc
    project/live/LiveConfig.cc
    project/live/RtspCameraSource.cc
    project/live/RtspMonoImuSource.cc
    project/live/SensorLogImuReceiver.cc
    project/live/OrbSlamRunner.cc
    project/dataset/DatasetRecorder.cc
)

target_link_libraries(live_runner
    ${PROJECT_NAME}
    ${CMAKE_THREAD_LIBS_INIT}
    ${GSTREAMER_LIBRARIES}
)

# Do not inherit whichever runtime output directory happened to be set by the
# previous ORB-SLAM3 example group.
set_target_properties(live_runner PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/project/apps
)


# Default run outputs live outside the source checkout.
get_filename_component(ORB_PROJECT_RESULTS_ROOT "${PROJECT_SOURCE_DIR}/../experiment_results" ABSOLUTE)
foreach(project_target orbslam_dataset_player live_runner)
    target_compile_definitions(${project_target} PRIVATE
        ORB_PROJECT_RESULTS_ROOT="${ORB_PROJECT_RESULTS_ROOT}")
endforeach()

add_executable(test_feature_mask EXCLUDE_FROM_ALL project/tests/test_feature_mask.cc)
target_link_libraries(test_feature_mask ${PROJECT_NAME})
set_target_properties(test_feature_mask PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

# Semantic filtering stays outside the SLAM library. Baseline/cached builds do
# not require an inference SDK; online inference is an explicit build option.
option(ORB_ENABLE_ONNX_FILTER "Build the native CPU YOLO segmentation provider" OFF)
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime C++ SDK directory")

add_library(project_frame_filtering STATIC
    project/filtering/FrameFilter.cc
    project/filtering/MaskCache.cc
    project/filtering/FilterConfig.cc
    project/filtering/YoloPostprocess.cc
)
target_link_libraries(project_frame_filtering ${OpenCV_LIBS} crypto)

if(ORB_ENABLE_ONNX_FILTER)
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS "${ONNXRUNTIME_ROOT}/include")
    find_library(ONNXRUNTIME_LIBRARY onnxruntime
        HINTS "${ONNXRUNTIME_ROOT}/lib")
    if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
        message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to an extracted ONNX Runtime C++ SDK")
    endif()
    target_sources(project_frame_filtering PRIVATE project/filtering/YoloSegmentationFilter.cc)
    target_include_directories(project_frame_filtering PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_compile_definitions(project_frame_filtering PRIVATE ORB_HAVE_ONNX_FILTER)
    target_link_libraries(project_frame_filtering ${ONNXRUNTIME_LIBRARY})

    add_executable(generate_semantic_masks project/apps/generate_semantic_masks.cc)
    target_link_libraries(generate_semantic_masks project_frame_filtering)
    set_target_properties(generate_semantic_masks PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/project/apps)
endif()

foreach(filter_consumer orbslam_dataset_player live_runner test_feature_mask)
    target_link_libraries(${filter_consumer} project_frame_filtering)
endforeach()

add_executable(test_yolo_postprocess EXCLUDE_FROM_ALL project/tests/test_yolo_postprocess.cc)
target_link_libraries(test_yolo_postprocess project_frame_filtering)
set_target_properties(test_yolo_postprocess PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

# Drawing of segmented instances for viewer previews. Used by the async
# semantics preview inside the shared SLAM library, hence position-independent.
add_library(project_visualisation STATIC
    project/visualisation/InstanceOverlay.cc
)
set_target_properties(project_visualisation PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(project_visualisation ${OpenCV_LIBS})
target_link_libraries(${PROJECT_NAME} project_visualisation)

add_executable(test_instance_overlay EXCLUDE_FROM_ALL project/tests/test_instance_overlay.cc)
target_link_libraries(test_instance_overlay project_visualisation)
set_target_properties(test_instance_overlay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

# Object tracking across segmented frames. Depends only on OpenCV and header-only
# Eigen/Sophus and project types, so it can be tested without the SLAM library.
add_library(project_object_tracking STATIC
    project/object/ObjectTrack.cc
    project/object/BoxIoUMatcher.cc
    project/object/ColourAppearance.cc
    project/object/DepthMeasurement.cc
    project/object/ObjectState.cc
    project/object/GaussianMatcher.cc
    project/object/ObjectTrackManager.cc
    project/object/ObjectTracking.cc
    project/object/ObjectTrackingConfig.cc
)
target_link_libraries(project_object_tracking ${OpenCV_LIBS} Threads::Threads project_visualisation)

foreach(object_consumer orbslam_dataset_player live_runner)
    target_link_libraries(${object_consumer} project_object_tracking)
endforeach()

add_executable(test_object_tracking_config EXCLUDE_FROM_ALL project/tests/test_object_tracking_config.cc)
target_link_libraries(test_object_tracking_config project_object_tracking)
set_target_properties(test_object_tracking_config PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_box_iou_matcher EXCLUDE_FROM_ALL project/tests/test_box_iou_matcher.cc)
target_link_libraries(test_box_iou_matcher project_object_tracking)
set_target_properties(test_box_iou_matcher PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_object_track_manager EXCLUDE_FROM_ALL project/tests/test_object_track_manager.cc)
target_link_libraries(test_object_track_manager project_object_tracking)
set_target_properties(test_object_track_manager PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_object_tracking EXCLUDE_FROM_ALL project/tests/test_object_tracking.cc)
target_link_libraries(test_object_tracking project_object_tracking)
set_target_properties(test_object_tracking PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_colour_appearance EXCLUDE_FROM_ALL project/tests/test_colour_appearance.cc)
target_link_libraries(test_colour_appearance project_object_tracking)
set_target_properties(test_colour_appearance PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_depth_measurement EXCLUDE_FROM_ALL project/tests/test_depth_measurement.cc)
target_link_libraries(test_depth_measurement project_object_tracking)
set_target_properties(test_depth_measurement PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_object_state EXCLUDE_FROM_ALL project/tests/test_object_state.cc)
target_link_libraries(test_object_state project_object_tracking)
set_target_properties(test_object_state PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_gaussian_tracking EXCLUDE_FROM_ALL project/tests/test_gaussian_tracking.cc)
target_link_libraries(test_gaussian_tracking project_object_tracking)
set_target_properties(test_gaussian_tracking PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

# Remote viewer: serves a web page that shows the running system on another
# device (tablet, phone) and streams frames and the map to it over WebSocket.
# The server and wire format do not depend on the SLAM library and are tested
# without it. Boost.Beast and Asio are header-only.
find_package(Boost 1.70 REQUIRED)
add_library(project_viewer_server STATIC
    project/remote_viewer/ViewerServer.cc
    project/remote_viewer/ViewerMessages.cc
)
target_include_directories(project_viewer_server SYSTEM PUBLIC ${Boost_INCLUDE_DIRS})
target_link_libraries(project_viewer_server ${OpenCV_LIBS} Threads::Threads)

add_library(project_remote_viewer STATIC
    project/remote_viewer/RemoteViewer.cc
    project/remote_viewer/RemoteViewerConfig.cc
)
target_compile_definitions(project_remote_viewer PRIVATE
    ORB_REMOTE_VIEWER_WEB_ROOT="${PROJECT_SOURCE_DIR}/project/remote_viewer/web")
target_link_libraries(project_remote_viewer ${PROJECT_NAME} project_viewer_server)

foreach(remote_viewer_consumer orbslam_dataset_player live_runner)
    target_link_libraries(${remote_viewer_consumer} project_remote_viewer)
endforeach()

add_executable(test_viewer_server EXCLUDE_FROM_ALL project/tests/test_viewer_server.cc)
target_link_libraries(test_viewer_server project_viewer_server)
target_compile_definitions(test_viewer_server PRIVATE
    ORB_REMOTE_VIEWER_WEB_ROOT="${PROJECT_SOURCE_DIR}/project/remote_viewer/web")
set_target_properties(test_viewer_server PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_rgbd_feature_mask EXCLUDE_FROM_ALL project/tests/test_rgbd_feature_mask.cc)
target_link_libraries(test_rgbd_feature_mask ${PROJECT_NAME})
set_target_properties(test_rgbd_feature_mask PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_reprojection_error EXCLUDE_FROM_ALL project/tests/test_reprojection_error.cc)
set_target_properties(test_reprojection_error PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_bias_prior_edges EXCLUDE_FROM_ALL project/tests/test_bias_prior_edges.cc)
target_link_libraries(test_bias_prior_edges ${PROJECT_NAME})
set_target_properties(test_bias_prior_edges PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_imu_gaps EXCLUDE_FROM_ALL project/tests/test_imu_gaps.cc)
target_link_libraries(test_imu_gaps ${PROJECT_NAME})
set_target_properties(test_imu_gaps PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_orb_pyramid_coordinates EXCLUDE_FROM_ALL project/tests/test_orb_pyramid_coordinates.cc)
target_link_libraries(test_orb_pyramid_coordinates ${PROJECT_NAME})
set_target_properties(test_orb_pyramid_coordinates PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_depth_motion_check EXCLUDE_FROM_ALL project/tests/test_depth_motion_check.cc)
target_link_libraries(test_depth_motion_check ${PROJECT_NAME})
set_target_properties(test_depth_motion_check PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_sim3_rotation EXCLUDE_FROM_ALL project/tests/test_sim3_rotation.cc)
target_link_libraries(test_sim3_rotation ${PROJECT_NAME})
set_target_properties(test_sim3_rotation PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

add_executable(test_windowed_inertial_ba EXCLUDE_FROM_ALL project/tests/test_windowed_inertial_ba.cc)
target_link_libraries(test_windowed_inertial_ba ${PROJECT_NAME})
set_target_properties(test_windowed_inertial_ba PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

# Solves windows exported with IMU.WindowedBAExportDirectory again, with other
# IMU noise values and solver options.
add_executable(windowed_ba_offline EXCLUDE_FROM_ALL project/apps/windowed_ba_offline.cc)
target_link_libraries(windowed_ba_offline ${PROJECT_NAME})
set_target_properties(windowed_ba_offline PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/project/apps)

add_executable(test_async_semantics EXCLUDE_FROM_ALL project/tests/test_async_semantics.cc)
target_link_libraries(test_async_semantics ${PROJECT_NAME})
set_target_properties(test_async_semantics PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
