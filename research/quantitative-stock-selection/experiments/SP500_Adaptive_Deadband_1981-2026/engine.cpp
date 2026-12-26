#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
// Risk estimation and trigger use weights and data at preceding close. Mandatory reset at selection.
extern "C" void run(int D,int N,const double*F,const unsigned char*G,const unsigned char*A,const int*mid,const int*months,const int*si,const double*sw,int sf,int mode,int bf,double threshold,int partial,double horizon,const float*R,double*out){
vector<int> selected,held;vector<double> W(N),T(N),old(N),target(N);vector<char>S(N);double cash=1.;int current=-1;
for(int d=0;d<D;d++){
 const auto*g=G+d*N,*m=A+d*N;const auto*f=F+d*N;
 int mi=mid[d],sel=mi>=0&&(months[mi]-1)%sf==0,calendar=mode==0 && mi>=0&&(months[mi]-1)%bf==0;
 int trigger=0,reject=0,invalid=0,optional=0;double drift=0,gain=0,alpha=0;
 if(!sel&&!calendar&&mode>0&&d>0&&!selected.empty()){
  double denom=0,turn=0;bool usable=true,outside=false;
  for(int k:selected)denom+=T[k];
  if(denom>0){
   for(int k:selected){double t=T[k]/denom,delta=abs(W[k]-t);turn+=delta;if(mode==1)drift=max(drift,delta/t);if(!G[(d-1)*N+k])usable=false;}
   for(int k:held)if(!S[k]){turn+=W[k];outside=true;if(mode==1)drift=max(drift,W[k]*50);}
   if(mode==2)drift=(turn+cash)*.5;
   if(drift>=threshold){trigger=1;
    if(!usable){invalid=1;}
    else if(horizon>0){
     const float*r=R+(size_t)d*2500;
     if(outside||!isfinite(r[0]))invalid=1;
     else{
      double cw[50],tw[50];for(int j=0;j<50;j++){int k=si[current*50+j];cw[j]=W[k];tw[j]=S[k]?T[k]/denom:0;}
      for(int j=0;j<50;j++)for(int l=0;l<50;l++)gain+=(cw[j]*cw[l]-tw[j]*tw[l])*r[j*50+l];
      if(0.5*gain*horizon<=0.001*turn)reject=1;else optional=1;
     }
    }else optional=1;
    if(optional&&partial)alpha=min(1.,.5*threshold/drift);
   }
  }
 }
 double ex=0,nav=cash;int exits=0,staleexit=0;
 for(int k:held){if(!m[k]){ex+=W[k];W[k]=0;exits++;if(!g[k])staleexit++;}else{W[k]*=f[k];nav+=W[k];}}
 cash+=ex;nav+=ex;for(int k:held)W[k]/=nav;cash/=nav;
 held.erase(remove_if(held.begin(),held.end(),[&](int k){return W[k]<=0;}),held.end());
 for(int k:selected)if(!m[k]){S[k]=0;T[k]=0;}
 selected.erase(remove_if(selected.begin(),selected.end(),[&](int k){return !m[k];}),selected.end());
 double trade=0;int missing=0,frozen=0;
 if(sel||calendar||optional){
  old=W;if(sel){current=mi;fill(S.begin(),S.end(),0);fill(T.begin(),T.end(),0);selected.clear();for(int j=0;j<50;j++){int k=si[mi*50+j];S[k]=1;T[k]=sw[mi*50+j];selected.push_back(k);}}
  target=old;double liquid=1,denom=0;for(int k:held)if(!g[k]){liquid-=old[k];frozen++;}
  for(int k:selected)if(!g[k])missing++;
  for(int k=0;k<N;k++){if(!(old[k]>0&&!g[k]))target[k]=0;if(S[k]&&!(old[k]>0&&!g[k]))denom+=T[k];}
  if(denom>0)for(int k:selected)if(g[k])target[k]=liquid*T[k]/denom;
  held.clear();double total=0;
  for(int k=0;k<N;k++){W[k]=alpha*old[k]+(1-alpha)*target[k];total+=W[k];trade+=abs(W[k]-old[k]);if(W[k]>0)held.push_back(k);}
  cash=max(0.,1-total);
 }
 double stale=0;for(int k:held)if(!g[k])stale+=W[k];
 double*o=out+d*18;o[0]=nav;o[1]=ex;o[2]=trade;o[3]=held.size();o[4]=cash;o[5]=stale;o[6]=sel;o[7]=calendar||optional||sel;o[8]=missing;o[9]=frozen;o[10]=exits;o[11]=staleexit;o[12]=trigger;o[13]=reject;o[14]=invalid;o[15]=optional;o[16]=drift;o[17]=gain;
}
}
