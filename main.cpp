#include<iostream>
#include<string>
#include<vector>
#include<opencv2/opencv.hpp>
#include<algorithm>
#include<cmath>
using namespace std;
using namespace cv;
enum class LightColor {UNKNOWN,RED,BLUE};
struct LightBar {
    LightColor  color = LightColor::UNKNOWN;
    RotatedRect rect;

    Point2f center() const { return rect.center; }

    float length() const { return std::max(rect.size.width, rect.size.height); }
    float width()  const { return std::min(rect.size.width, rect.size.height); }

    float aspect() const {
        float w = width();
        return (w > 1e-6f) ? (length() / w) : 0.0f;
    }
    float area() const { return length() * width(); }

   
    Point2f direction() const {
    Point2f pts[4];
    rect.points(pts);                      // 取旋转矩形的 4 个角点
    float   bestL = -1.0f;
    Point2f bestV(0.0f, 1.0f);
    for (int i = 0; i < 4; i++) {
        Point2f v = pts[(i + 1) % 4] - pts[i];
        float   d = (float)norm(v);
        if (d > bestL) { bestL = d; bestV = v; }
    }
    return (bestL > 1e-6f) ? (bestV / bestL) : Point2f(0.0f, 1.0f);
};
};
struct ArmorPlate {
    LightColor color = LightColor::UNKNOWN;  
    Rect       bbox;                          
    Point2f    center;                        
    Point2f    corners[4];                    
    bool       valid = false;                 
    int        leftIdx  = -1;                 
    int        rightIdx = -1;                 
    float      span = 0;                      
};
namespace PairParam {
    const float MAX_LEN_RATIO  = 1.6f;   // 长度比上限
    const float MIN_DIR_DOT    = 0.85f;  // 方向点积下限
    const float MAX_DY_RATIO   = 0.6f;   // 上下偏差 / 平均长度
    const float MIN_SPAN_RATIO = 0.3f;   // 间距 / 平均长度 下限
    const float MAX_SPAN_RATIO = 4.0f;   // 间距 / 平均长度 上限
}

inline const char* toStr(LightColor c){
    switch(c){
        case LightColor::RED: return "RED";
        case LightColor::BLUE: return "BLUE";
        default: return "UNKNOWN";
    }
}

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
            putText(out , to_string(j+1) , armor.corners[j] , FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 255), 2);
        }
        circle(out , armor.center , 4 ,Scalar(0,0,255),-1);
        
    }
    return out;
}

void printArmors(const vector<ArmorPlate>& armors) {
    if (armors.empty()) {
        cout << "\n未检测到装甲板候选" << endl;
        return;
    }

    cout << "\n===== 装甲板候选（共 " << armors.size() << " 个）=====" << endl;

    for (size_t i = 0; i < armors.size(); i++) {
        const ArmorPlate& armor = armors[i];

        cout << "--- 装甲板 " << i << " ---" << endl;
        cout << "  颜色      : " << toStr(armor.color) << endl;
        cout << "  外接框    : x=" << armor.bbox.x
             << " y=" << armor.bbox.y
             << " w=" << armor.bbox.width
             << " h=" << armor.bbox.height << endl;
        cout << "  中心点    : (" << armor.center.x << ", " << armor.center.y << ")" << endl;

        cout << "  四角点    : ";
        for (int k = 0; k < 4; k++)
            cout << "[" << k << "](" << armor.corners[k].x
                 << "," << armor.corners[k].y << ") ";
        cout << endl;

        cout << "  是否有效  : " << (armor.valid ? "是" : "否") << endl;
        cout << "  配对灯条  : #" << armor.leftIdx << " + #" << armor.rightIdx
             << "  间距=" << armor.span << endl;
    }
}


int main(){
    system("chcp 65001>nul");
    Mat image=imread("images/outpost1_frame.png");
    if(image.empty()){
        cout << "未读出图片" << endl;
        return -1;
    }
    cout << "高度rows:" << image.rows << endl;
    cout << "宽度cols:" << image.cols << endl;
    cout << "通道channels:" << image.channels() << endl;
    Mat blur;
    medianBlur(image,blur,5);
    Mat image_hsv;
    cvtColor(blur,image_hsv,COLOR_BGR2HSV);
    const Scalar upperBlue1(40,255,255);
    const Scalar upperBlue2(180,255,255);
    const Scalar lowerBlue1(0,90,120);
    const Scalar lowerBlue2(170,90,120);
    Mat maskRed,red1,red2;
    inRange(image_hsv,lowerBlue1,upperBlue1,red1);
    inRange(image_hsv,lowerBlue2,upperBlue2,red2);
    bitwise_or(red1,red2,maskRed);
    Mat opened;
    Mat kernel=getStructuringElement(MORPH_RECT,Size(3,3));
    morphologyEx(maskRed,opened,MORPH_OPEN,kernel);
    imwrite("output/mask.png",maskRed);
    imwrite("output/hsv.png",image_hsv);
    imwrite("output/opened.png",opened);
    vector<vector<Point>>Contours;
    Mat ContourInput=opened.clone();
    findContours(ContourInput,Contours,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
    
    vector<LightBar> bars;
    for(auto &c:Contours){
        double area=contourArea(c);
        if(area<30) continue;

        LightBar bar;
        bar.color=LightColor::RED;
        bar.rect=minAreaRect(c);

        if(bar.aspect() < 1.8f) continue;
        if(bar.length() < 8.0f) continue;
        if(abs(bar.direction().y) < 0.5f) continue;

        bars.push_back(bar);

    }
    cout << "灯带候选有" << bars.size() << "个" << endl;
    
    vector<ArmorPlate> armors = pairArmors(bars);
    printArmors(armors);

    Mat candImage=image.clone();
    for(int i = 0 ; i<bars.size(); i++){
        Point2f corner[4];
        bars[i].rect.points(corner);
        for(int j = 0; j<4 ;j++ ){
            line(candImage,corner[j],corner[(j+1)%4],Scalar(255,0,0),2);

        }
        circle(candImage,bars[i].center(),3,Scalar(0,0,255),-1);
        putText(candImage,to_string(i+1),bars[i].center(),FONT_HERSHEY_SIMPLEX,0.7,Scalar(255,255,0),2);

    }
    imwrite("output/candImage1.png",candImage);

    Mat result = drawArmors(image,bars,armors);
    imwrite("output/result.png",result);



    return 0;
}