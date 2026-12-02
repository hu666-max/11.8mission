#pragma once

// 后处理：给 observations.csv 补上 plate_id、used_for_state、
// used_for_distance_filter、distance_filtered_m 四列
int postProcessObservations(const char* inPath, const char* outPath);
