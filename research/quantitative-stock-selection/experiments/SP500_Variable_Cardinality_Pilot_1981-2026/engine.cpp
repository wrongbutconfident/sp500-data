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
extern "C" void step(void* ptr,int n,const double*q,const int*ids,const unsigned char*ok,const double*F,const unsigned char*G,const unsigned char*prevG,const unsigned char*A,int flags,const int*freq,const double*th,const int*persist,const int*ctl,const int*targetN,double*out,int*supports){
 auto &ctx=*(Context*)ptr;int N=ctx.N;Risk risk(n,N,q,ids,ok);vector<vector<int>>fresh(59);vector<char>freshdone(59,0);
 for(int z=0;z<ctx.K;z++){State &st=ctx.st[z];auto &S=st.s;auto &W=st.w;auto &H=st.held;double &cash=st.cash;
  int KSEL=targetN[z];int eval=(flags&freq[z])!=0||S.empty(),ctlmode=ctl[z],init=S.empty(),before=S.size(),swaps=0,adds=0,drops=0,fill=0,kick=0,cap=0,rejected=0,pending=0,miss=0,freeze=0,forced=0,staleexit=0;double gain=0,drift=0,ex=0,nav=cash,trade=0,actualvar=0;
  // Observe previous close weights, before any current close price movements.
  bool usable=true;double denom=S.size();if(denom>0){double t=1./denom;drift=cash;for(int k:S){drift+=abs(W[k]-t);if(!prevG[k])usable=false;}for(int k:H)if(find(S.begin(),S.end(),k)==S.end())drift+=W[k];drift*=.5;}
  bool weightreset=usable&&drift>=.025;
  // Known execution-day membership; no execution-day prices used for selection.
  S.erase(remove_if(S.begin(),S.end(),[&](int k){return !A[k];}),S.end());
  bool changed=false;int newcount=0;
  if(eval){
   if(ctlmode||init){vector<int>newS;if(ctlmode==2){for(int i:risk.eligible)newS.push_back(ids[i]);}else{if(!freshdone[KSEL]){fresh[KSEL]=risk.fresh(KSEL);freshdone[KSEL]=1;}for(int i:fresh[KSEL])newS.push_back(ids[i]);}for(int k:newS)if(find(S.begin(),S.end(),k)==S.end())newcount++;
    fill=max(0,(int)newS.size()-(int)S.size());swaps=init?0:max(0,newcount-fill);S=newS;changed=true;st.streak=0;
   }else{
    vector<int>s;vector<char>in(n,0);for(int k:S){int j=risk.loc[k];if(j>=0){s.push_back(j);in[j]=1;}else kick++;}
    // No cardinality target and no minimum beyond one holding. Ineligible names
    // are removed; if no valid incumbent remains, initialize from fresh optimization.
    if(s.empty()&&!risk.eligible.empty()){s=risk.fresh(0);fill=s.size();for(int j:s)in[j]=1;}
    auto g=risk.grad(s);
    if(fill||kick){changed=true;st.streak=0;}
    if(!s.empty()){
     double v=risk.variance(s,g);actualvar=v;auto b=risk.bestmove(s,g,in);
     if(v-b.v>max(1e-11,th[z]*v)){
      int a=b.p<0?-1:ids[s[b.p]],k=b.k<0?-1:ids[b.k];if(st.lastout==a&&st.lastin==k)st.streak++;else{st.streak=1;st.lastout=a;st.lastin=k;}
      if(st.streak>=persist[z]){
       double start=v;int moves=0;
       for(;moves<200;moves++){if(v-b.v<=max(1e-11,th[z]*v))break;
        if(b.p<0)adds++;else if(b.k<0)drops++;else swaps++;
        risk.apply(s,g,in,b);v=risk.variance(s,g);b=risk.bestmove(s,g,in);
       }
       gain=(start-v)/start;cap=moves==200;changed=true;st.streak=0;st.lastin=st.lastout=-1;
      }else pending=1;
     }else{rejected=1;st.streak=0;st.lastin=st.lastout=-1;}
    }
    S.clear();for(int j:s)S.push_back(ids[j]);newcount=fill+swaps+adds;
   }
  }
  // Existing forced-exit mark convention from preceding experiments.
  for(int k:H){if(!A[k]){ex+=W[k];W[k]=0;forced++;if(!G[k])staleexit++;}else{W[k]*=F[k];nav+=W[k];}}
  cash+=ex;nav+=ex;for(int k:H)W[k]/=nav;cash/=nav;
  H.erase(remove_if(H.begin(),H.end(),[&](int k){return W[k]<=0;}),H.end());
  bool reset=changed||weightreset;
  if(reset){
   double liquid=1;for(int k:H)if(!G[k]){liquid-=W[k];freeze++;}
   vector<char> selected(N,0);int nd=0;for(int k:S){selected[k]=1;if(!(W[k]>0&&!G[k]))nd++;if(!G[k])miss++;}
   double target=nd>0?liquid/nd:0,total=0;H.clear();
   for(int k=0;k<N;k++){double w=W[k],t=(w>0&&!G[k])?w:(selected[k]&&G[k]?target:0);trade+=abs(t-w);W[k]=t;total+=t;if(t>0)H.push_back(k);}cash=max(0.,1-total);
  }
  double stale=0;for(int k:H)if(!G[k])stale+=W[k];
  double*o=out+z*22;o[0]=nav;o[1]=ex;o[2]=trade;o[3]=H.size();o[4]=cash;o[5]=stale;o[6]=eval;o[7]=reset;o[8]=miss;o[9]=freeze;o[10]=forced;o[11]=staleexit;o[12]=swaps;o[13]=fill;o[14]=kick;o[15]=pending;o[16]=rejected;o[17]=gain;o[18]=cap;o[19]=S.size();o[20]=adds;o[21]=drops;
  int*su=supports+z*58;fill_n(su,58,-1);for(int j=0;j<(int)S.size();j++)su[j]=S[j];
 }
}
