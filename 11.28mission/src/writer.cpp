#include "writer.h"
#include <iostream>
#include<iomanip>

using namespace std;

bool ObservationWriter::open(const string&path){
    ofs_.open(path,ios::out | ios::trunc);
    if(!ofs_.is_open()) return false;

    ofs_ << "frame_id,time_s,candidate_id,"
            "corner0_u_px,corner0_v_px,corner1_u_px,corner1_v_px,"
            "corner2_u_px,corner2_v_px,corner3_u_px,corner3_v_px,"
            "center_u_px,center_v_px,plate_id,pnp_valid,"
            "tvec_x_m,tvec_y_m,tvec_z_m,reprojection_error_px,"
            "used_for_state,used_for_distance_filter,"
            "distance_raw_m,distance_filtered_m,reason\n";
    
    return true;
}

void ObservationWriter::write(const ObservationRecord& r){
    ofs_ << r.frame_id << "," << fixed << setprecision(6) << r.time_s << "," << r.candidate_id << ",";

    ofs_ << setprecision(3);
    for(int k=0 ; k < 4 ; k++){
        ofs_ << r.corners[k].x << "," << r.corners[k].y << "," ;
    }
    ofs_ << r.center.x << "," << r.center.y << ",";
    ofs_ << r.plate_id << "," << (r.pnp_valid ? 1:0) << ",";
        if (r.pnp_valid) {
        ofs_ << setprecision(6)
             << r.tvec[0] << ',' << r.tvec[1] << ',' << r.tvec[2] << ','
             << r.reproj << ',';
    } else {
        ofs_ << ",,,,";
    }

    ofs_ << (r.used_for_state ? 1 : 0) << ','
         << (r.used_for_distance ? 1 : 0) << ',';

    if (r.pnp_valid) ofs_ << setprecision(6) << r.distance_raw;
    ofs_ << ",";

    if (r.has_filtered) ofs_ << setprecision(6) << r.distance_filtered;
    ofs_ << ",";

    ofs_ << r.reason << '\n';
}

void ObservationWriter::close(){
    if(ofs_.is_open()) ofs_.close();
}