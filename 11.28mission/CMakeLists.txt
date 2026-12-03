cmake_minimum_required(VERSION 3.10)
project(11.28work_demo CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(OpenCV_DIR "D:/opencv-ffmpeg/x64/mingw/lib")

find_package(OpenCV REQUIRED)

add_executable(11.28work_demo
    src/main.cpp
    src/armor.cpp
    src/detect.cpp
    src/pose.cpp
    src/writer.cpp
    src/estimator.cpp
    src/filter_test.cpp
    src/postproc.cpp
    src/report.cpp
    src/figure.cpp
)
target_include_directories(11.28work_demo PRIVATE ${OpenCV_INCLUDE_DIRS} src)
target_link_libraries(11.28work_demo PRIVATE ${OpenCV_LIBS})

# copy OpenCV runtime DLLs next to the exe
add_custom_command(TARGET 11.28work_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "D:/opencv-ffmpeg/x64/mingw/bin/libopencv_world4110.dll"
        "D:/opencv-ffmpeg/x64/mingw/bin/opencv_videoio_ffmpeg4110_64.dll"
        $<TARGET_FILE_DIR:11.28work_demo>
)
