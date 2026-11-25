#include "armor.h"
using namespace std;
using namespace cv;
vector<ArmorPlate>pairArmors(const vector<LightBar>&bars){
    vector<ArmorPlate> armors;
    if(bars.size() < 2)return armors;
    vector<int>order(bars.size());
    for(size_t i=0;i<bars.size();i++) order[i]=(int)i;
    sort(order.begin(),order.end(),[&](int x,int y){
        return bars[x].center().x < bars[y].center().x;
    });
    vector<bool> used(bars.size(),false);
    for(size_t a=0 ; a < bars.size() ; a++){
        int leftBarIdx=order[a];
        if(used[leftBarIdx])continue;
        for(size_t b=a+1 ; b<bars.size() ; b++){
            int rightBarIdx=order[b];
            if(used[rightBarIdx]) continue;

            const LightBar& leftBar=bars[leftBarIdx];
            const LightBar& rightBar=bars[rightBarIdx];

            if(leftBar.color != rightBar.color)continue;

            float lenL = leftBar.length(), lenR = rightBar.length();
            if (max(lenL, lenR) / min(lenL, lenR) > PairParam::MAX_LEN_RATIO) continue;  // ②
            float avgLen = (lenL + lenR) * 0.5f;
            if (avgLen < 1e-3f) continue;

            Point2f dirL = leftBar.direction(), dirR = rightBar.direction();
            if (std::fabs(dirL.x * dirR.x + dirL.y * dirR.y) < PairParam::MIN_DIR_DOT)
                continue;                                                // ③ 方向协调
            if (std::fabs(leftBar.center().y - rightBar.center().y)
                > avgLen * PairParam::MAX_DY_RATIO) continue;            // ④ 上下偏差
            float span = rightBar.center().x - leftBar.center().x;
            if (span <= 0) continue;
            if (span > avgLen * PairParam::MAX_SPAN_RATIO) continue;     // ⑤ 间距上限
            if (span < avgLen * PairParam::MIN_SPAN_RATIO) continue;     // ⑤ 间距下限
            
            ArmorPlate armor;
            armor.color = leftBar.color;
            armor.leftIdx = leftBarIdx;
            armor.rightIdx = rightBarIdx;
            armor.span = span;

            vector<Point2f>allcorner;
            Point2f pts[4];
            leftBar.rect.points(pts);for(int k=0;k < 4;k++) allcorner.push_back(pts[k]);
            rightBar.rect.points(pts);for(int k=0;k < 4;k++) allcorner.push_back(pts[k]);

            RotatedRect armoRect=minAreaRect(allcorner);
            Point2f quad[4];
            armoRect.points(quad);

            Point2f topLeft,topRight,bottomLeft,bottomRight;
            float minSum = 1e9f , maxSum = -1e9f , maxDiff = -1e9f , minDiff = 1e9f;
            for(int k=0 ; k<4 ; k++){
                float sum=quad[k].x+quad[k].y;
                float diff=quad[k].x-quad[k].y;

                if(sum > maxSum){maxSum=sum;bottomRight=quad[k];}
                if(sum < minSum){minSum=sum;topLeft=quad[k];}
                if(diff > maxDiff){maxDiff=diff;topRight=quad[k];}
                if(diff < minDiff){minDiff=diff;bottomLeft=quad[k];}

            }
            armor.corners[0]=topLeft;
            armor.corners[1]=topRight;
            armor.corners[2]=bottomRight;
            armor.corners[3]=bottomLeft;

            armor.center=armoRect.center;
            armor.bbox=boundingRect(allcorner);

            vector<Point2f> quadVec = {topLeft, topRight, bottomRight, bottomLeft};
            armor.valid = (std::fabs(contourArea(quadVec)) > 50.0f);

            armors.push_back(armor);
            used[leftBarIdx] = used[rightBarIdx] = true;
            break;
        }
    }
    return armors;
}

Mat drawArmors(const Mat& image,const vector<LightBar>& bars,const vector<ArmorPlate>& armors){
    Mat out = image.clone();

    // for(size_t i=0 ; i < bars.size() ; i++ ){
    //     Point2f p[4];
    //     bars[i].rect.points(p);
    //     for(int j=0 ; j < 4 ; j++){
    //         line(out,p[j],p[(j+1)%4],Scalar(0,255,0),2);
    //     }
    //     putText(out , to_string(i+1) , bars[i].center() , FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);
    // }
    for(size_t i = 0 ; i < armors.size() ; i++){
        const ArmorPlate& armor = armors[i];

        for(int j = 0 ; j < 4 ; j++ ){
            line(out , armor.corners[j] , armor.corners[(j+1)%4] , Scalar(255,0,255) , 2);
            circle(out , armor.corners[j], 5 , Scalar(0,0,255),-1);
            putText(out , to_string(j) , armor.corners[j] , FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
        }
        circle(out , armor.center , 4 ,Scalar(0,0,255),-1);
        
    }
    return out;
}
