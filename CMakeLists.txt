cmake_minimum_required(VERSION 3.10)
project(11.8work_demo CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(OpenCV_DIR "D:/opencv-mingw/x64/mingw/lib")

find_package(OpenCV REQUIRED)
add_executable(11.8work_demo main.cpp)
target_include_directories(11.8work_demo PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(11.8work_demo PRIVATE ${OpenCV_LIBS}) 
add_custom_command(TARGET 11.8work_demo POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "D:/opencv-mingw/x64/mingw/bin/libopencv_world4110.dll"
        $<TARGET_FILE_DIR:11.8work_demo>
    COMMENT "拷贝 OpenCV DLL 到输出目录"
)