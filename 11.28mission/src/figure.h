#pragma once

// 生成任务书“四、验证”要求的三张曲线图和一张投影示例图
//   output/fig_radial.png      各板径向角，按板号分色（L81）
//   output/fig_theta_omega.png 整体旋转角与角速度（L81）
//   output/fig_distance.png    至少一块板的原始/滤波距离（L89）
//   output/fig_projection.png  换板帧的角点与模型中心投影（L85）
int writeFigures();
