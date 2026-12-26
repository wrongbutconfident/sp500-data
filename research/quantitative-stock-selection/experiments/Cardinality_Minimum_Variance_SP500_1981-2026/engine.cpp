#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
using namespace std;
struct Risk{int n;const double*q;vector<int>eligible;vector<int>loc;const int*ids;
 Risk(int n_,int N,const double*q_,const int*ids_,const unsigned char*ok):n(n_),q(q_),loc(N,-1),ids(ids_){for(int j=0;j<n;j++)if(ok[j]){eligible.push_back(j);loc[ids[j]]=j;}}
 double at(int a,int b)const{return q[(size_t)a*n+b];}
 vector<double> grad(const vector<int>&s)const{vector<double>g(n,0);for(int i:s){const double*row=q+(size_t)i*n;for(int k=0;k<n;k++)g[k]+=row[k];}return g;}
 double obj(const vector<int>&s,const vector<double>&g)const{double v=0;for(int i:s)v+=g[i];return v;}
 int add(vector<int>&s,vector<double>&g,vector<char>&in)const{int k=-1;double bv=1e99;for(int j:eligible)if(!in[j]){double z=at(j,j)+2*g[j];if(z<bv){bv=z;k=j;}}if(k<0)return -1;s.push_back(k);in[k]=1;const double*row=q+(size_t)k*n;for(int j=0;j<n;j++)g[j]+=row[j];return k;}
 double best(const vector<int>&s,const vector<double>&g,const vector<char>&in,int&pos,int&k)const{double bd=0;pos=k=-1;for(int j:eligible)if(!in[j]){double a=2*g[j]+at(j,j);const double*row=q+(size_t)j*n;for(int p=0;p<(int)s.size();p++){int i=s[p];double d=a-2*g[i]+at(i,i)-2*row[i];if(d<bd){bd=d;pos=p;k=j;}}}return bd;}
 void swapin(vector<int>&s,vector<double>&g,vector<char>&in,int p,int k)const{int i=s[p];in[i]=0;in[k]=1;s[p]=k;const double*a=q+(size_t)i*n,*b=q+(size_t)k*n;for(int j=0;j<n;j++)g[j]+=b[j]-a[j];}
 vector<int> fresh(int count)const{vector<int>bestS;double bv=1e99;if(eligible.empty())return bestS;
 vector<double>row(n,0);for(int i:eligible)for(int j:eligible)row[i]+=at(i,j)/eligible.size();
 int seeds[3]={eligible[0],eligible[0],eligible[0]};for(int i:eligible){if(at(i,i)<at(seeds[0],seeds[0]))seeds[0]=i;if(row[i]<row[seeds[1]])seeds[1]=i;if(at(i,i)+2*row[i]<at(seeds[2],seeds[2])+2*row[seeds[2]])seeds[2]=i;}
 for(int seed:seeds){vector<int>s{seed};vector<char>in(n,0);in[seed]=1;auto g=grad(s);while(s.size()<count&&add(s,g,in)>=0){}for(int z=0;z<40;z++){int p,k;double d=best(s,g,in,p,k);if(d>=-2.5e-8)break;swapin(s,g,in,p,k);}double v=obj(s,g);if(v<bv){bv=v;bestS=s;}}
 return bestS;}
};

// Fixed cardinality: exact same greedy+swap heuristic, parametrized.
// Variable cardinality: scan all three nested greedy paths, locally refine winner, compare grid.
extern "C" void select_sizes(int n,const double*q,int nc,const int*counts,int*out,int*variable,double*curve){
 vector<int>ids(n);iota(ids.begin(),ids.end(),0);vector<unsigned char>all(n,1);Risk r(n,n,q,ids.data(),all.data());
 vector<double>row(n,0);for(int i:ids)for(int j:ids)row[i]+=r.at(i,j)/n;
 int seeds[3]={0,0,0};for(int i:ids){if(r.at(i,i)<r.at(seeds[0],seeds[0]))seeds[0]=i;if(row[i]<row[seeds[1]])seeds[1]=i;if(r.at(i,i)+2*row[i]<r.at(seeds[2],seeds[2])+2*row[seeds[2]])seeds[2]=i;}
 fill_n(curve,n,1e99);vector<int>bestS;double bv=1e99;
 for(int seed:seeds){vector<int>s{seed};vector<char>in(n,0);in[seed]=1;auto g=r.grad(s);
  while(true){int k=s.size();double v=r.obj(s,g)/(double(k)*k);curve[k-1]=min(curve[k-1],v);if(v<bv){bv=v;bestS=s;}if(k==n)break;r.add(s,g,in);}
 }
 auto g=r.grad(bestS);vector<char>in(n,0);for(int i:bestS)in[i]=1;
 for(int z=0;z<40;z++){int p,k;double d=r.best(bestS,g,in,p,k);if(d>=-2.5e-8)break;r.swapin(bestS,g,in,p,k);}
 bv=r.obj(bestS,g)/(double(bestS.size())*bestS.size());
 for(int j=0;j<nc;j++){int k=min(counts[j],n);auto s=r.fresh(k);fill_n(out+j*n,n,-1);copy(s.begin(),s.end(),out+j*n);double v=r.obj(s,r.grad(s))/(double(k)*k);if(v<bv){bv=v;bestS=s;}}
 fill_n(variable,n,-1);copy(bestS.begin(),bestS.end(),variable);
}
// Global convex long-only minimum variance: feasible coordinate transfers and tangent gap.
extern "C" int solve_weighted(int n,const double*q,double cap,double*w,double*cert){
 vector<double>g(n,0.);for(int i=0;i<n;i++)for(int j=0;j<n;j++)g[i]+=q[(size_t)i*n+j]*w[j];
 int iter=0;double lower=0,upper=0;
 for(;iter<30000;iter++){
  int from=-1,to=-1;for(int i=0;i<n;i++){if(w[i]>1e-14&&(from<0||g[i]>g[from]))from=i;if(w[i]<cap-1e-14&&(to<0||g[i]<g[to]))to=i;}
  if(from<0||to<0||from==to||g[from]-g[to]<1e-11)break;
  double den=q[(size_t)from*n+from]+q[(size_t)to*n+to]-2*q[(size_t)from*n+to];
  double step=min(w[from],cap-w[to]);if(den>1e-16)step=min(step,(g[from]-g[to])/den);
  if(step<=1e-15)break;w[from]-=step;w[to]+=step;
  for(int i=0;i<n;i++)g[i]+=step*(q[(size_t)i*n+to]-q[(size_t)i*n+from]);
 }
 // Recompute gradient and certificate to avoid accrued floating point drift.
 fill(g.begin(),g.end(),0.);for(int i=0;i<n;i++)for(int j=0;j<n;j++)g[i]+=q[(size_t)i*n+j]*w[j];
 for(int i=0;i<n;i++)upper+=w[i]*g[i];
 vector<int>order(n);iota(order.begin(),order.end(),0);sort(order.begin(),order.end(),[&](int i,int j){return g[i]<g[j];});
 double left=1,t=0;for(int i:order){double a=min(left,cap);t+=a*g[i];left-=a;if(left<1e-14)break;}
 lower=max(0.,2*t-upper);cert[0]=lower;cert[1]=upper;return iter;
}
struct State{vector<int>s,held;vector<double>w,t;vector<char>sel;double cash=1;bool equal=true;State(int n):w(n,0),t(n,0),sel(n,0){}};
struct Context{int N,K;vector<State>st;Context(int n,int k):N(n),K(k){for(int j=0;j<k;j++)st.emplace_back(n);}};
extern "C" void*create_size(int n,int k){return new Context(n,k);}
extern "C" void destroy_size(void*p){delete (Context*)p;}
extern "C" void execute_size(void*ptr,const double*F,const unsigned char*G,const unsigned char*prevG,const unsigned char*A,int annual,const int*targets,const double*weights,const unsigned char*equal,double*out){
 auto&ctx=*(Context*)ptr;int N=ctx.N;
 for(int z=0;z<ctx.K;z++){State&st=ctx.st[z];auto&S=st.s;auto&W=st.w;auto&H=st.held;auto&T=st.t;auto&sel=st.sel;double&cash=st.cash;
 int miss=0,freeze=0,forced=0,staleexit=0;double drift=0,ex=0,nav=cash,trade=0;
 bool usable=true;double denom=S.size();if(denom>0){double t=1./denom;drift=cash;for(int k:S){drift+=abs(W[k]-(st.equal?t:T[k]));if(!prevG[k])usable=false;}for(int k:H)if(!sel[k])drift+=W[k];drift*=.5;}
 bool weightreset=usable&&drift>=.025;
 // remove departed target names, renormalize remaining target proportions
 S.erase(remove_if(S.begin(),S.end(),[&](int k){if(!A[k]){T[k]=0;sel[k]=0;return true;}return false;}),S.end());
 if(!st.equal&&!S.empty()){double sum=0;for(int k:S)sum+=T[k];for(int k:S)T[k]/=sum;}
 if(annual){S.clear();fill(sel.begin(),sel.end(),0);fill(T.begin(),T.end(),0);st.equal=equal[z];for(int j=0;j<N&&targets[z*N+j]>=0;j++){int k=targets[z*N+j];S.push_back(k);sel[k]=1;T[k]=weights[z*N+j];}}
 for(int k:H){if(!A[k]){ex+=W[k];W[k]=0;forced++;if(!G[k])staleexit++;}else{W[k]*=F[k];nav+=W[k];}}
 cash+=ex;nav+=ex;for(int k:H)W[k]/=nav;cash/=nav;
 H.erase(remove_if(H.begin(),H.end(),[&](int k){return W[k]<=0;}),H.end());
 bool reset=annual||weightreset;
 if(reset){double liquid=1;for(int k:H)if(!G[k]){liquid-=W[k];freeze++;}
  int nd=0;double td=0;for(int k:S){if(!(W[k]>0&&!G[k])){nd++;td+=T[k];}if(!G[k])miss++;}
  double target=nd>0?liquid/nd:0,total=0;H.clear();
  for(int k=0;k<N;k++){double w=W[k],t=(w>0&&!G[k])?w:(sel[k]&&G[k]?(st.equal?target:(td>0?liquid*T[k]/td:0)):0);trade+=abs(t-w);W[k]=t;total+=t;if(t>0)H.push_back(k);}cash=max(0.,1-total);
 }
 double stale=0;for(int k:H)if(!G[k])stale+=W[k];
 double*o=out+z*20;fill_n(o,20,0.);o[0]=nav;o[1]=ex;o[2]=trade;o[3]=H.size();o[4]=cash;o[5]=stale;o[6]=annual;o[7]=reset;o[8]=miss;o[9]=freeze;o[10]=forced;o[11]=staleexit;o[19]=S.size();
 }
}
