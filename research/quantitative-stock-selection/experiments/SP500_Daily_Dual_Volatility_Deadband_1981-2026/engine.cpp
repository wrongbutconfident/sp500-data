#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
using namespace std;
struct State {vector<int>s, held; vector<double>w; double cash=1;int lastin=-1,lastout=-1,streak=0; State(int N):w(N,0){}};
struct Context{int N,K;vector<State> st; Context(int n,int k):N(n),K(k){for(int j=0;j<k;j++)st.emplace_back(n);}};
extern "C" void*create(int n,int k){return new Context(n,k);}
extern "C" void destroy(void*p){delete (Context*)p;}
struct Risk{int n;const double*q;vector<int>eligible;vector<int>loc;const int*ids;
 Risk(int n_,int N,const double*q_,const int*ids_,const unsigned char*ok):n(n_),q(q_),loc(N,-1),ids(ids_){for(int j=0;j<n;j++)if(ok[j]){eligible.push_back(j);loc[ids[j]]=j;}}
 double at(int a,int b)const{return q[(size_t)a*n+b];}
 vector<double> grad(const vector<int>&s)const{vector<double>g(n,0);for(int i:s){const double*row=q+(size_t)i*n;for(int k=0;k<n;k++)g[k]+=row[k];}return g;}
 double obj(const vector<int>&s,const vector<double>&g)const{double v=0;for(int i:s)v+=g[i];return v;}
 int add(vector<int>&s,vector<double>&g,vector<char>&in)const{int k=-1;double bv=1e99;for(int j:eligible)if(!in[j]){double z=at(j,j)+2*g[j];if(z<bv){bv=z;k=j;}}if(k<0)return -1;s.push_back(k);in[k]=1;const double*row=q+(size_t)k*n;for(int j=0;j<n;j++)g[j]+=row[j];return k;}
 double best(const vector<int>&s,const vector<double>&g,const vector<char>&in,int&pos,int&k)const{double bd=0;pos=k=-1;for(int j:eligible)if(!in[j]){double a=2*g[j]+at(j,j);const double*row=q+(size_t)j*n;for(int p=0;p<(int)s.size();p++){int i=s[p];double d=a-2*g[i]+at(i,i)-2*row[i];if(d<bd){bd=d;pos=p;k=j;}}}return bd;}
 void swapin(vector<int>&s,vector<double>&g,vector<char>&in,int p,int k)const{int i=s[p];in[i]=0;in[k]=1;s[p]=k;const double*a=q+(size_t)i*n,*b=q+(size_t)k*n;for(int j=0;j<n;j++)g[j]+=b[j]-a[j];}
 struct Move{int p=-1,k=-1;double v=0;};
 double variance(const vector<int>&s,const vector<double>&g)const{return obj(s,g)/(double(s.size())*s.size());}
 Move bestmove(const vector<int>&s,const vector<double>&g,const vector<char>&in)const{
  int m=s.size();double total=obj(s,g),v=total/(double(m)*m);Move b{-1,-1,v};
  for(int j:eligible)if(!in[j]){
   double a=(total+2*g[j]+at(j,j))/((m+1.)*(m+1.));if(a<b.v)b={-1,j,a};
   for(int p=0;p<m;p++){int i=s[p];double z=(total+2*(g[j]-g[i])+at(j,j)+at(i,i)-2*at(i,j))/(double(m)*m);if(z<b.v)b={p,j,z};}
  }
  if(m>1)for(int p=0;p<m;p++){int i=s[p];double z=(total-2*g[i]+at(i,i))/((m-1.)*(m-1.));if(z<b.v)b={p,-1,z};}
  return b;
 }
 void apply(vector<int>&s,vector<double>&g,vector<char>&in,Move b)const{
  if(b.p<0){s.push_back(b.k);in[b.k]=1;for(int j=0;j<n;j++)g[j]+=at(b.k,j);}
  else if(b.k<0){int i=s[b.p];s.erase(s.begin()+b.p);in[i]=0;for(int j=0;j<n;j++)g[j]-=at(i,j);}
  else swapin(s,g,in,b.p,b.k);
 }
 vector<int> fresh(int)const{
  if(eligible.empty())return {};
  vector<int>bestS;double bv=1e99;
  // Multi-start search: full eligible roster and greedy supports at several sizes.
  int seed=eligible[0];for(int i:eligible)if(at(i,i)<at(seed,seed))seed=i;
  vector<int>greedy{seed};vector<char>in(n,0);in[seed]=1;auto g=grad(greedy);vector<vector<int>>starts{eligible,greedy};
  while(greedy.size()<eligible.size()){add(greedy,g,in);int k=greedy.size();if(k==5||k==10||k==15||k==25||k==40||k==50)starts.push_back(greedy);}
  for(auto s:starts){vector<char>inc(n,0);for(int i:s)inc[i]=1;auto gg=grad(s);
   for(int t=0;t<200;t++){double v=variance(s,gg);auto b=bestmove(s,gg,inc);if(v-b.v<=1e-11)break;apply(s,gg,inc,b);}
   double v=variance(s,gg);if(v<bv){bv=v;bestS=s;}
  }
  return bestS;
 }
};
#include <map>
static double variance(const double*Q,int N,const vector<double>&w,const vector<int>&s){
 double v=0;for(int i:s)for(int j:s)v+=w[i]*Q[i*N+j]*w[j];return max(0.,v);
}
static vector<double> equalw(int N,const vector<int>&s){vector<double>w(N,0);if(!s.empty())for(int i:s)w[i]=1./s.size();return w;}
// Convex long-only minimum variance on fixed support, positive floor for support-restricted problem.
static vector<double> optimize(const double*Q,int N,const vector<int>&s,double floor,const vector<double>&seed,int &failed){
 vector<double>w(N,0),g(N,0);if(s.empty())return w;
 double mass=0;for(int k:s)mass+=max(0.,seed[k]-floor);
 double left=1-floor*s.size();for(int k:s)w[k]=floor+left*(mass>1e-15?max(0.,seed[k]-floor)/mass:1./s.size());
 for(int i:s)for(int j:s)g[i]+=Q[i*N+j]*w[j];
 int it=0;for(;it<2500;it++){
  int a=-1,b=-1;double lo=1e99,hi=-1e99;
  for(int j:s){if(g[j]<lo){lo=g[j];a=j;}if(w[j]>floor+1e-13&&g[j]>hi){hi=g[j];b=j;}}
  if(a<0||b<0||a==b||hi-lo<1e-8)break;
  double curvature=Q[a*N+a]+Q[b*N+b]-2*Q[a*N+b],d=w[b]-floor;
  if(curvature>1e-15)d=min(d,(hi-lo)/curvature);
  if(d<1e-14)break;w[a]+=d;w[b]-=d;
  for(int j:s)g[j]+=d*(Q[j*N+a]-Q[j*N+b]);
 }
 if(it==2500)failed++;
 return w;
}
static double improvement(double oldv,double newv){return oldv>1e-18?1-sqrt(max(0.,newv)/oldv):0.;}
extern "C" void dual_step(void*ptr,int N,const double*Q,const unsigned char*ok,const double*F,const unsigned char*G,const unsigned char*prevG,const unsigned char*A,const double*sthr,const double*wthr,const int*weighted,double*out,int*supports,double*actual){
 auto&ctx=*(Context*)ptr;vector<int>ids(N);iota(ids.begin(),ids.end(),0);Risk risk(N,N,Q,ids.data(),ok);vector<int>globalS;vector<double>globalW;bool globaldone=false;int globalfail=0;
 map<vector<int>,pair<vector<double>,int>>cache;
 for(int z=0;z<ctx.K;z++){State&st=ctx.st[z];auto&S=st.s;auto&W=st.w;auto&H=st.held;double&cash=st.cash;bool weightedmode=weighted[z],init=S.empty();
  int kicks=0,selection=0,weightreset=0,mandatory=0,adds=0,drops=0,swaps=0,frozen=0,miss=0,exit=0,staleexit=0,fail=0;double sg=0,wg=0,trade=0,ex=0,nav=cash;
  vector<int>oldS=S;
  S.erase(remove_if(S.begin(),S.end(),[&](int k){if(!ok[k]){kicks++;return true;}return false;}),S.end());sort(S.begin(),S.end());
  auto restricted=[&](const vector<int>&s){if(!weightedmode)return equalw(N,s);auto it=cache.find(s);if(it!=cache.end()){fail+=it->second.second;return it->second.first;}int f=0;auto w=optimize(Q,N,s,.001,equalw(N,s),f);cache[s]={w,f};fail+=f;return w;};
  if(weightedmode&&!globaldone){globaldone=true;auto w=optimize(Q,N,risk.eligible,0.,equalw(N,risk.eligible),globalfail);
   for(int k:risk.eligible)if(w[k]>=.001)globalS.push_back(k);
   if(globalS.empty()&&!risk.eligible.empty())globalS.push_back(*max_element(risk.eligible.begin(),risk.eligible.end(),[&](int i,int j){return w[i]<w[j];}));
   globalW=optimize(Q,N,globalS,.001,w,globalfail);
  }
  vector<double>T(N,0);bool changed=false;
  if(S.empty()&&!risk.eligible.empty()){
   S=weightedmode?globalS:risk.fresh(0);sort(S.begin(),S.end());T=weightedmode?globalW:equalw(N,S);mandatory=1;changed=true;
  }else if(!S.empty()){
   auto current=restricted(S);double base=variance(Q,N,current,S);vector<int>candidate=S;vector<double>candW;
   if(weightedmode){candidate=globalS;candW=globalW;sg=improvement(base,variance(Q,N,candW,candidate));}
   else{
    auto g=risk.grad(candidate);vector<char>in(N,0);for(int k:candidate)in[k]=1;
    for(int it=0;it<200;it++){
     double v=risk.variance(candidate,g);auto b=risk.bestmove(candidate,g,in);
     if(v-b.v<=1e-11||improvement(v,b.v)<sthr[z])break;
     risk.apply(candidate,g,in,b);
    }
    sort(candidate.begin(),candidate.end());candW=equalw(N,candidate);sg=improvement(base,variance(Q,N,candW,candidate));
   }
   if(candidate!=S&&sg>=sthr[z]&&sg>1e-10){S=candidate;T=candW;selection=1;changed=true;}
   else T=current;
   if(kicks){mandatory=1;changed=true;}
   // Risk trigger uses prior close normalized risky weights, not current-day prices.
   bool usable=true,outside=false;double total=0;for(int k:S){total+=W[k];if(!prevG[k])usable=false;}
   for(int k:H)if(!binary_search(S.begin(),S.end(),k)&&W[k]>1e-12){outside=true;if(!prevG[k])usable=false;}
   if(!changed&&usable){
    if(outside||cash>1e-7||total<1-1e-7){mandatory=1;changed=true;}
    else if(total>0){
     vector<double>cw=W;for(int k:S)cw[k]/=total;wg=improvement(variance(Q,N,cw,S),variance(Q,N,T,S));
     if(wg>=wthr[z]&&wg>1e-10){weightreset=1;changed=true;}
    }
   }
  }
  if(weightedmode)fail+=globalfail;
  for(int k:S)if(find(oldS.begin(),oldS.end(),k)==oldS.end())adds++;
  for(int k:oldS)if(!binary_search(S.begin(),S.end(),k))drops++;
  if(selection)swaps=min(adds,drops);
  for(int k:H){if(!A[k]){ex+=W[k];W[k]=0;exit++;if(!G[k])staleexit++;}else{W[k]*=F[k];nav+=W[k];}}
  cash+=ex;nav+=ex;for(int k:H)W[k]/=nav;cash/=nav;
  H.erase(remove_if(H.begin(),H.end(),[&](int k){return W[k]<=0;}),H.end());
  if(changed){double liquid=1,denom=0;for(int k:H)if(!G[k]){liquid-=W[k];frozen++;}
   for(int k:S){if(!(W[k]>0&&!G[k]))denom+=T[k];if(!G[k])miss++;}
   H.clear();double total=0;for(int k=0;k<N;k++){double w=W[k],t=(w>0&&!G[k])?w:(G[k]&&denom>0?liquid*T[k]/denom:0);W[k]=t;trade+=abs(t-w);total+=t;if(t>0)H.push_back(k);}cash=max(0.,1-total);
  }
  double stale=0,hhi=0,mx=0;for(int k:H){if(!G[k])stale+=W[k];hhi+=W[k]*W[k];mx=max(mx,W[k]);}
  double*o=out+z*22;o[0]=nav;o[1]=ex;o[2]=trade;o[3]=H.size();o[4]=cash;o[5]=stale;o[6]=selection;o[7]=changed;o[8]=miss;o[9]=frozen;o[10]=exit;o[11]=staleexit;o[12]=swaps;o[13]=mandatory;o[14]=kicks;o[15]=weightreset;o[16]=sg;o[17]=wg;o[18]=fail;o[19]=S.size();o[20]=hhi>0?1/hhi:0;o[21]=mx;
  int*su=supports+z*58;fill_n(su,58,-1);for(int j=0;j<(int)S.size();j++)su[j]=S[j];for(int k=0;k<N;k++)actual[z*N+k]=W[k];
 }
}
