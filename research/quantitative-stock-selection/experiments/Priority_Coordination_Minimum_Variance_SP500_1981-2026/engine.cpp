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
 vector<int> fresh()const{vector<int>bestS;double bv=1e99;if(eligible.empty())return bestS;
 vector<double>row(n,0);for(int i:eligible)for(int j:eligible)row[i]+=at(i,j)/eligible.size();
 int seeds[3]={eligible[0],eligible[0],eligible[0]};for(int i:eligible){if(at(i,i)<at(seeds[0],seeds[0]))seeds[0]=i;if(row[i]<row[seeds[1]])seeds[1]=i;if(at(i,i)+2*row[i]<at(seeds[2],seeds[2])+2*row[seeds[2]])seeds[2]=i;}
 for(int seed:seeds){vector<int>s{seed};vector<char>in(n,0);in[seed]=1;auto g=grad(s);while(s.size()<50&&add(s,g,in)>=0){}for(int z=0;z<40;z++){int p,k;double d=best(s,g,in,p,k);if(d>=-2.5e-8)break;swapin(s,g,in,p,k);}double v=obj(s,g);if(v<bv){bv=v;bestS=s;}}
 return bestS;}
};

extern "C" void select_priority(int n,const double*q,const unsigned char*p,int*out){
 vector<int> ids(n);iota(ids.begin(),ids.end(),0);vector<unsigned char> all(n,1);
 Risk risk(n,n,q,ids.data(),all.data());Risk primary(n,n,q,ids.data(),p);
 vector<int>s=primary.fresh();
 if(s.empty())s=risk.fresh();
 else if(s.size()<50){
  int locked=s.size();vector<char>in(n,0);for(int i:s)in[i]=1;auto g=risk.grad(s);
  while(s.size()<50&&risk.add(s,g,in)>=0){}
  for(int z=0;z<40;z++){
   int pos=-1,k=-1;double bd=0;
   for(int j:risk.eligible)if(!in[j]){double a=2*g[j]+risk.at(j,j);for(int i=locked;i<(int)s.size();i++){int v=s[i];double delta=a-2*g[v]+risk.at(v,v)-2*risk.at(j,v);if(delta<bd){bd=delta;pos=i;k=j;}}}
   if(bd>=-2.5e-8)break;risk.swapin(s,g,in,pos,k);
  }
 }
 fill_n(out,50,-1);for(int i=0;i<(int)s.size();i++)out[i]=s[i];
}
extern "C" void execute(void*ptr,const double*F,const unsigned char*G,const unsigned char*prevG,const unsigned char*A,int annual,const int*targets,double*out,int*supports){
 auto &ctx=*(Context*)ptr;int N=ctx.N;
 for(int z=0;z<ctx.K;z++){State &st=ctx.st[z];auto &S=st.s;auto &W=st.w;auto &H=st.held;double &cash=st.cash;
 int eval=annual,init=S.empty(),before=S.size(),swaps=0,fill=0,kick=0,cap=0,rejected=0,pending=0,miss=0,freeze=0,forced=0,staleexit=0;double gain=0,drift=0,ex=0,nav=cash,trade=0,actualvar=0;
  // Observe previous close weights, before any current close price movements.
  bool usable=true;double denom=S.size();if(denom>0){double t=1./denom;drift=cash;for(int k:S){drift+=abs(W[k]-t);if(!prevG[k])usable=false;}for(int k:H)if(find(S.begin(),S.end(),k)==S.end())drift+=W[k];drift*=.5;}
  bool weightreset=usable&&drift>=.025;
  // Known execution-day membership; no execution-day prices used for selection.
  S.erase(remove_if(S.begin(),S.end(),[&](int k){return !A[k];}),S.end());
  bool changed=annual;
  if(annual){vector<int>newS;for(int j=0;j<50;j++)if(targets[z*50+j]>=0)newS.push_back(targets[z*50+j]);S=newS;}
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
  double*o=out+z*20;o[0]=nav;o[1]=ex;o[2]=trade;o[3]=H.size();o[4]=cash;o[5]=stale;o[6]=eval;o[7]=reset;o[8]=miss;o[9]=freeze;o[10]=forced;o[11]=staleexit;o[12]=swaps;o[13]=fill;o[14]=kick;o[15]=pending;o[16]=rejected;o[17]=gain;o[18]=cap;o[19]=S.size();
  int*su=supports+z*50;fill_n(su,50,-1);for(int j=0;j<(int)S.size();j++)su[j]=S[j];
 }
}
