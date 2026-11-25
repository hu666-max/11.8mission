#include <iostream>
#include <cstdlib>
#include <string>
#include "armor.h"
#include "pose.h"
#include <fstream>
#include <cmath>
#include <set>

using namespace std;
using namespace cv;

// 静态图片模式：跑一张图，画框，存 output/result.png
static int runImage(const string& path) {
    Mat image = imread(path);
    if (image.empty()) {
        cout << "未读出图片: " << path << endl;
        return -1;
    }
    cout << "图片 " << image.cols << "x" << image.rows << endl;

    DetectResult r = detectArmors(image);
    cout << "灯条候选 " << r.bars.size() << " 个，装甲板候选 " << r.armors.size() << " 个" << endl;

    Mat vis = drawArmors(image, r.bars, r.armors);
    imwrite("output/result2.png", vis);
    return 0;
}

// 视频模式：逐帧检测；maxFrames > 0 时只处理前 maxFrames 帧且不弹窗
static int runVideo(const string& path, int maxFrames) {
    VideoCapture cap(path);
    if (!cap.isOpened()) {
        cout << "未读取到视频: " << path << endl;
        return -1;
    }

    const int    w     = (int)cap.get(CAP_PROP_FRAME_WIDTH);
    const int    h     = (int)cap.get(CAP_PROP_FRAME_HEIGHT);
    const double fps   = cap.get(CAP_PROP_FPS);
    const int    total = (int)cap.get(CAP_PROP_FRAME_COUNT);
    cout << "分辨率 " << w << "x" << h << "  fps " << fps << "  总帧数 " << total << endl;
    VideoWriter writer("output/result.avi", VideoWriter::fourcc('M', 'J', 'P', 'G'), (fps > 1.0 ? fps : 25.0),Size(w, h));
    if (!writer.isOpened()) {
        cout << "结果视频无法创建（检查 output 目录是否存在）" << endl;
        return -1;
    }
    const bool show = (maxFrames <= 0);

        Mat frame;
    int frame_id = 0;   // 读入
    int written  = 0;   // 写出
    int hit_frames = 0;
    int hit_armors = 0;
    const std::set<int> dumpFrames = {0, 1, 616, 1817, 2816, 3891};
    
    
    //错误地方
    // DetectResult r = detectArmors(frame);
    // Mat vis = drawArmors(frame,r.bars,r.armors);

    // for(size_t i = 0 ; i<r.armors.size() ; i++){
    //     PoseResult p = solvePose(r.armors[i].corners);

    //     if(p.ok){
    //         for(int k = 0 ; k < 4 ; k++){
    //             circle(vis,p.reprojPoints[k],4,Scalar(255,0,0),2);
    //         }
    //         char buf[64];
    //         snprintf(buf, sizeof(buf), "#%zu d=%.2fm", i, p.distance);
    //         putText(vis,buf,r.armors[i].center,FONT_HERSHEY_SIMPLEX,0.5,Scalar(0,255,0),3);            
    //     }
    // }

    // ofstream csv("output/date.csv");
    // csv << "frame_id,time_s,candidate_id,detect_valid,pnp_valid,"
    //    "tx_m,ty_m,tz_m,distance_m,rx_rad,ry_rad,rz_rad,reprojection_error_px\n";

    // if(r.armors.empty()){
    //     csv << frame_id << "," << (frame_id/fps) << ",0,0,0,,,,,,,,\n";

    // }else{
    //     for(size_t i =0;i < r.armors.size();i++){
    //         PoseResult p =solvePose(r.armors[i].corners);
    //         csv << frame_id << "," << (frame_id/fps) << "," << i << ",1,";
    //         if(p.ok){
    //             csv << "1," << p.tvec[0] << "," << p.tvec[1] << "," << p.tvec[2] << ","
    //             << p.distance << "," << p.rvec[0] << "," << p.rvec[1] << "," << p.rvec[2]
    //             << "," << p.reprojErr << "\n";}
    //         else{
    //         csv << "0,,,,,,,,\n"; 
    //         }
    //         }
    //     }
    //     csv.close();
    // }
    ofstream csv("output/data.csv");
     csv << "frame_id,time_s,candidate_id,detect_valid,pnp_valid,"
       "tx_m,ty_m,tz_m,distance_m,rx_rad,ry_rad,rz_rad,reprojection_error_px\n";
    
       while (cap.read(frame)) {
        DetectResult r = detectArmors(frame);
        sort(r.armors.begin(), r.armors.end(), [](const ArmorPlate& a, const ArmorPlate& b) {
             if (fabs(a.center.x - b.center.x) > 0.5f) return a.center.x < b.center.x;
             return a.center.y < b.center.y; 
            });
    Mat vis = drawArmors(frame,r.bars,r.armors);

    // for(size_t i = 0 ; i<r.armors.size() ; i++){
    //     PoseResult p = solvePose(r.armors[i].corners);

    //     if(p.ok){
    //         for(int k = 0 ; k < 4 ; k++){
    //             circle(vis,p.reprojPoints[k],4,Scalar(0,255,255),2);
    //         }
    //         char buf[64];
    //         snprintf(buf, sizeof(buf), "#%zu d=%.2fm", i, p.distance);
    //         putText(vis,buf,r.armors[i].center,FONT_HERSHEY_SIMPLEX,0.5,Scalar(0,0,255),2);            
    //     }
    // }

    
   

    if(r.armors.empty()){
        csv << frame_id << "," << (frame_id/fps) << ",0,0,0,,,,,,,,\n";

    }else{
        for(size_t i =0;i < r.armors.size();i++){
            PoseResult p =solvePose(r.armors[i].corners);
            bool ok = p.ok
                  && std::isfinite(p.tvec[0])
                  && std::isfinite(p.tvec[1])
                  && std::isfinite(p.tvec[2])
                  && p.tvec[2] > 0;
            csv << frame_id << "," << (frame_id/fps) << "," << i << ",1,";
            if(ok){
                bool suspicious = (p.reprojErr > 3.0);

                 for(int k = 0 ; k < 4 ; k++){
                circle(vis,p.reprojPoints[k],4,suspicious?Scalar(0,0,255) :  Scalar(0, 255, 0),2);
            }
            char buf[64];
            snprintf(buf, sizeof(buf), "#%zu d=%.2fm%s", i, p.distance,suspicious ? "?" : "");
            putText(vis,buf,r.armors[i].center,FONT_HERSHEY_SIMPLEX,0.5,suspicious? Scalar(0,0,255):Scalar(0,255,0),2);
                csv << "1," << p.tvec[0] << "," << p.tvec[1] << "," << p.tvec[2] << ","
                << p.distance << "," << p.rvec[0] << "," << p.rvec[1] << "," << p.rvec[2]
                << "," << p.reprojErr << "\n";}
            else{
            csv << "0,,,,,,,,\n"; 
            }
            }
        }
        
     

        if (dumpFrames.count((int)frame_id)) {
        char name[128];
        snprintf(name, sizeof(name), "output/verify_%04d.png", (int)frame_id);
        imwrite(name, vis);
        printf("已保存验证图: %s\n", name);
}
        // 每帧都要画，不管显不显示，因为要写进视频
        writer.write(vis);
        ++written;

        if (!r.armors.empty()) {
            ++hit_frames;
            hit_armors += (int)r.armors.size();
        }

        if (show) {
            imshow("out", vis);
            if (waitKey(1) == 'q') break;
        }

        ++frame_id;
        if (frame_id % 100 == 0)
            cout << "已处理 " << frame_id << " 帧，命中 " << hit_frames << " 帧" << endl;

        if (maxFrames > 0 && frame_id >= maxFrames) break;
    }
    csv.close();
    writer.release();   // 必须，否则文件尾写不完整，播放器打不开

    cout << "读入 " << frame_id << " 帧，写出 " << written
         << " 帧，命中 " << hit_frames << " 帧" << endl;
    if (frame_id < total)
        cout << "注意：视频总帧数 " << total
             << "，实际只处理了 " << frame_id << " 帧" << endl;

    return 0;
}

static int runAnalysis() {
    const double fx = 1769.321404;
    const double W0 = 0.135;
    const int frames[] = {1, 1817, 4209};   

    VideoCapture cap("videos/outpost.avi");
    if (!cap.isOpened()) return -1;

    printf("%-6s %-4s %8s %9s %8s %9s %8s\n",
           "帧号", "候选", "p(px)", "Z_rough", "tz", "相对差异", "重投影");
    printf("----------------------------------------------------------\n");

    for (int f : frames) {
        cap.set(CAP_PROP_POS_FRAMES, f);
        Mat frame;
        if (!cap.read(frame)) { printf("%-6d 读帧失败\n", f); continue; }

        DetectResult r = detectArmors(frame);
        if (r.armors.empty()) { printf("%-6d 无候选\n", f); continue; }

        // 取面积最大的那个（最可能就是正对的主目标）
        int best = 0;
        for (size_t i = 1; i < r.armors.size(); ++i)
            if (contourArea(vector<Point2f>(r.armors[i].corners, r.armors[i].corners + 4)) >
                contourArea(vector<Point2f>(r.armors[best].corners, r.armors[best].corners + 4)))
                best = (int)i;

        const Point2f* c = r.armors[best].corners;
        double p = 0.5 * (norm(c[1] - c[0]) + norm(c[2] - c[3]));
        double Z_rough = fx * W0 / p;

        PoseResult base = solvePose(c);
        double rel = (base.tvec[2] - Z_rough) / Z_rough * 100.0;

        printf("%-6d %-4d %8.1f %9.3f %8.3f %8.1f%% %8.2f\n",
               f, best, p, Z_rough, base.tvec[2], rel, base.reprojErr);

        // ---- 敏感性：角点 +2 px ----
        Point2f c2[4] = {c[0], c[1], c[2], c[3]};
        c2[0].x += 2.0f;
        PoseResult pert = solvePose(c2);
        printf("       [角点+2px]   tz %8.3f -> %8.3f  (%+.2f%%)   重投影 %.2f\n",
               base.tvec[2], pert.tvec[2],
               (pert.tvec[2] - base.tvec[2]) / base.tvec[2] * 100.0, pert.reprojErr);

        // ---- 敏感性：模型宽 +5% ----
        PoseResult wide = solvePose(c, W0 * 1.05, 0.056);
        printf("       [宽度+5%%]    tz %8.3f -> %8.3f  (%+.2f%%)   重投影 %.2f\n",
               base.tvec[2], wide.tvec[2],
               (wide.tvec[2] - base.tvec[2]) / base.tvec[2] * 100.0, wide.reprojErr);
    }
    return 0;
}

int main(int argc, char** argv) {
    system("chcp 65001>nul");

    string mode = (argc > 1) ? argv[1] : "image";

    if (mode == "image")
        return runImage("image/outpost1_frame.png");

    if (mode == "video") {
        int maxFrames = (argc > 2) ? atoi(argv[2]) : 0;
        return runVideo("videos/outpost.avi", maxFrames);
    }
    if (mode == "pose") {
    Mat img = imread("image/outpost1_frame.png");
    DetectResult r = detectArmors(img);
    
    if (r.armors.empty()) { cout << "没检测到装甲板" << endl; return -1; }

    PoseResult p = solvePose(r.armors[0].corners);
     bool ok = p.ok
                  && std::isfinite(p.tvec[0])
                  && std::isfinite(p.tvec[1])
                  && std::isfinite(p.tvec[2])
                  && p.tvec[2] > 0;
    if (!ok) { cout << "solvePnP 失败" << endl; return -1; }

    cout << "tvec = (" << p.tvec[0] << ", " << p.tvec[1] << ", " << p.tvec[2] << ") m" << endl;
    cout << "rvec = (" << p.rvec[0] << ", " << p.rvec[1] << ", " << p.rvec[2] << ") rad" << endl;
    cout << "tz = " << p.tvec[2] << ", distance = " << p.distance << " m" << endl;
    cout << "重投影误差 = " << p.reprojErr << " px" << endl;
//     Mat dbg = img.clone();
//      for (int i = 0; i < 4; ++i) {
//     circle(dbg, r.armors[0].corners[i], 6, Scalar(0, 255, 255), -1);  // 黄：原始角点
//     circle(dbg, p.reprojPoints[i], 6, Scalar(0, 0, 255), 2);          // 红圈：重投影
//     putText(dbg, to_string(i), r.armors[0].corners[i] + Point2f(8, -8),
//             FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 255), 2);
// }
//     imwrite("output/pose_debug.png", dbg);
    return 0;
}

    if (mode == "analysis") return runAnalysis();
    cout << "用法：\n"
         << "  prog image            处理单张图片\n"
         << "  prog video            处理整段视频并弹出窗口（按 q 退出）\n"
         << "  prog video 200        只处理前 200 帧，不弹窗，用于自检\n";
    return 0;
}
