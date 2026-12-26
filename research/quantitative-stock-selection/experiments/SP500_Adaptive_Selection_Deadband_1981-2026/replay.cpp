#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
extern "C" void replay(int D,int N,const double*F,const unsigned char*G,const unsigned char*A,const int*support,double*out){
 vector<int>S,H;vector<double>W(N);double cash=1;
 for(int d=0;d<D;d++){
  const auto*g=G+(size_t)d*N,*m=A+(size_t)d*N;const auto*f=F+(size_t)d*N;
  vector<int>newS;for(int j=0;j<50;j++){int k=support[d*50+j];if(k>=0)newS.push_back(k);}
  bool change=newS!=S,usable=d>0,reset=false;double drift=cash;
  if(S.empty())reset=true;else{double t=1./S.size();for(int k:S){drift+=abs(W[k]-t);if(d>0&&!G[(size_t)(d-1)*N+k])usable=false;}for(int k:H)if(!binary_search(S.begin(),S.end(),k))drift+=W[k];drift*=.5;if(usable&&drift>=.025)reset=true;}
  double ex=0,nav=cash;for(int k:H){if(!m[k]){ex+=W[k];W[k]=0;}else{W[k]*=f[k];nav+=W[k];}}
  cash+=ex;nav+=ex;for(int k:H)W[k]/=nav;cash/=nav;H.erase(remove_if(H.begin(),H.end(),[&](int k){return W[k]<=0;}),H.end());
  double trade=0;int buy=0;
  if(reset){
   double liquid=1;for(int k:H)if(!g[k])liquid-=W[k];vector<char>selected(N,0);int nd=0;for(int k:newS){selected[k]=1;if(!(W[k]>0&&!g[k]))nd++;}
   double t=nd?liquid/nd:0,total=0;H.clear();for(int k=0;k<N;k++){double w=W[k],a=(w>0&&!g[k])?w:(selected[k]&&g[k]?t:0);trade+=abs(a-w);W[k]=a;total+=a;if(a>0)H.push_back(k);}cash=max(0.,1-total);
  }else if(change){
   // Only sell removed tradeable stocks; buy new targets with available cash, capped at equal target.
   for(int k:H)if(!binary_search(newS.begin(),newS.end(),k)&&g[k]){cash+=W[k];trade+=W[k];W[k]=0;}
   vector<int>added;for(int k:newS)if(!binary_search(S.begin(),S.end(),k)&&g[k])added.push_back(k);
   double t=added.empty()?0:min(1./newS.size(),cash/added.size());for(int k:added){W[k]+=t;cash-=t;trade+=t;buy++;}
   cash=max(0.,cash);H.clear();for(int k=0;k<N;k++)if(W[k]>0)H.push_back(k);
  }
  S=newS;double stale=0;for(int k:H)if(!g[k])stale+=W[k];double*o=out+d*8;o[0]=nav;o[1]=ex;o[2]=trade;o[3]=H.size();o[4]=cash;o[5]=stale;o[6]=reset;o[7]=change;
 }
}
