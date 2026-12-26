#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdio>
#include <limits>
using namespace std;
constexpr int NSEL=50;
double objective(const double *Q,int n,const vector<int>&s,const vector<double>&w){
 double z=0;for(int i=0;i<NSEL;i++)for(int j=0;j<NSEL;j++)z+=w[i]*w[j]*Q[s[i]*n+s[j]];return z;
}
int swapbest(const double *Q,int n,vector<int>&s,const vector<double>&w,double tol){
 vector<double> g(n,0);vector<char> in(n,0);
 for(int j=0;j<NSEL;j++)in[s[j]]=1;
 for(int k=0;k<n;k++)for(int j=0;j<NSEL;j++)g[k]+=Q[k*n+s[j]]*w[j];
 double best=-tol;int bi=-1,bk=-1;
 for(int k=0;k<n;k++)if(!in[k])for(int j=0;j<NSEL;j++){
  int i=s[j];double t=w[j],delta=2*t*(g[k]-g[i])+t*t*(Q[k*n+k]+Q[i*n+i]-2*Q[k*n+i]);
  if(delta<best){best=delta;bi=j;bk=k;}
 }
 if(bi<0)return 0;s[bi]=bk;return 1;
}
int weights(const double *Q,int n,const vector<int>&s,vector<double>&w,double cap,double floor){
 double q[50][50],g[50];for(int i=0;i<50;i++){g[i]=0;for(int j=0;j<50;j++){q[i][j]=Q[s[i]*n+s[j]];g[i]+=q[i][j]*w[j];}}
 int it=0;for(;it<1500;it++){
  int a=-1,b=-1;double lo=1e99,hi=-1e99;
  for(int j=0;j<50;j++){if(w[j]<cap-1e-12&&g[j]<lo){lo=g[j];a=j;}if(w[j]>floor+1e-12&&g[j]>hi){hi=g[j];b=j;}}
  if(a<0||b<0||hi-lo<1e-7)break;
  double curvature=q[a][a]+q[b][b]-2*q[a][b];double d=min(cap-w[a],w[b]-floor);
  if(curvature>1e-15)d=min(d,(hi-lo)/curvature);
  if(d<1e-14)break;w[a]+=d;w[b]-=d;
  for(int j=0;j<50;j++)g[j]+=d*(q[j][a]-q[j][b]);
 }
 return it;
}
extern "C" void optimize(const double*Q,int n,int*oi,double*ow,double*diag){
 vector<int> bests; vector<double> eq(50,0.02);double best=1e99;int beststeps=0;
 vector<double> row(n,0);for(int i=0;i<n;i++)for(int j=0;j<n;j++)row[i]+=Q[i*n+j]/n;
 int seeds[3]={0,0,0};for(int i=1;i<n;i++){if(Q[i*n+i]<Q[seeds[0]*n+seeds[0]])seeds[0]=i;if(row[i]<row[seeds[1]])seeds[1]=i;if(Q[i*n+i]+2*row[i]<Q[seeds[2]*n+seeds[2]]+2*row[seeds[2]])seeds[2]=i;}
 for(int st=0;st<3;st++){
  vector<int>s{seeds[st]};vector<double>g(n);vector<char>in(n,0);in[s[0]]=1;for(int k=0;k<n;k++)g[k]=Q[k*n+s[0]];
  for(int j=1;j<50;j++){int b=-1;double bv=1e99;for(int k=0;k<n;k++)if(!in[k]){double z=Q[k*n+k]+2*g[k];if(z<bv){bv=z;b=k;}}s.push_back(b);in[b]=1;for(int k=0;k<n;k++)g[k]+=Q[k*n+b];}
  int steps=0;while(steps<40&&swapbest(Q,n,s,eq,1e-11))steps++;
  double z=objective(Q,n,s,eq);if(z<best){best=z;bests=s;beststeps=steps;}
 }
 vector<int>s=bests;vector<double>w=eq;
 for(int j=0;j<50;j++){oi[j]=s[j];ow[j]=w[j];}diag[0]=best;diag[1]=beststeps;diag[2]=0;
 double caps[3]={.03,.05,.10};
 for(int c=0;c<3;c++){
  // warm-start from preceding cap's solution; feasible for expanded cap.
  int maxit=weights(Q,n,s,w,caps[c],.001);int swaps=0;
  while(swaps<15&&swapbest(Q,n,s,w,1e-10)){swaps++;maxit=max(maxit,weights(Q,n,s,w,caps[c],.001));}
  int k=c+1;for(int j=0;j<50;j++){oi[k*50+j]=s[j];ow[k*50+j]=w[j];}
  diag[k*3]=objective(Q,n,s,w);diag[k*3+1]=swaps;diag[k*3+2]=maxit;
 }
}
extern "C" void simulate(int D,int N,const double*factor,const unsigned char*good,const unsigned char*member,const int*monthidx,const int*months,const int*si,const double*sw,int sel_freq,int reb_freq,double*out){
 vector<int> selected,held;vector<double> W(N,0),T(N,0),old(N,0),target(N,0);vector<char> S(N,0),oldS(N,0);
 double cash=1.;
 for(int d=0;d<D;d++){
  const unsigned char *g=good+d*N,*m=member+d*N;const double*f=factor+d*N;
  double ex=0,nav=cash;int exits=0,staleexit=0;
  for(int k:held){
   if(!m[k]){ex+=W[k];W[k]=0;exits++;if(!g[k])staleexit++;}
   else{W[k]*=f[k];nav+=W[k];}
  }
  cash+=ex;nav+=ex;for(int k:held)W[k]/=nav;cash/=nav;
  held.erase(remove_if(held.begin(),held.end(),[&](int k){return W[k]<=0;}),held.end());
  for(int k:selected)if(!m[k]){S[k]=0;T[k]=0;}
  selected.erase(remove_if(selected.begin(),selected.end(),[&](int k){return !m[k];}),selected.end());
  double trade=0;int select=0,reb=0,missing=0,frozen=0;
  int mi=monthidx[d];if(mi>=0){
   int month=months[mi];select=(month-1)%sel_freq==0;reb=(month-1)%reb_freq==0;
   if(select||reb){
    old=W;oldS=S;int oldcount=selected.size();
    if(select){fill(S.begin(),S.end(),0);fill(T.begin(),T.end(),0);selected.clear();
     for(int j=0;j<50;j++){int k=si[mi*50+j];S[k]=1;T[k]=sw[mi*50+j];selected.push_back(k);}
    }
    target=old;double liquid=1,denom=0;for(int k:held)if(!g[k]){liquid-=old[k];frozen++;}
    for(int k:selected)if(!g[k])missing++;
    if(reb||oldcount==0){
     for(int k=0;k<N;k++){if(!(old[k]>0&&!g[k]))target[k]=0;if(S[k]&&!(old[k]>0&&!g[k]))denom+=T[k];}
     if(denom>0)for(int k:selected)if(g[k])target[k]=liquid*T[k]/denom;
    }else{
     double newweight=0,retained=0;int nr=0;
     for(int k=0;k<N;k++){if(!S[k]&&!(old[k]>0&&!g[k]))target[k]=0;if(S[k]&&!oldS[k])newweight+=T[k];if(S[k]&&oldS[k]&&g[k]){retained+=target[k];nr++;}}
     if(newweight>0){
      double scale=min(1.,liquid/newweight);
      for(int k:selected)if(!oldS[k]&&g[k])target[k]=T[k]*scale;
      double residual=max(0.,liquid-newweight*scale);
      if(nr)for(int k:selected)if(oldS[k]&&g[k])target[k]=retained>0?target[k]*residual/retained:residual/nr;
     }
    }
    held.clear();double total=0;
    for(int k=0;k<N;k++){W[k]=target[k];total+=W[k];trade+=abs(W[k]-old[k]);if(W[k]>0)held.push_back(k);}
    cash=max(0.,1-total);
   }
  }
  double stale=0;for(int k:held)if(!g[k])stale+=W[k];
  double*o=out+d*12;o[0]=nav;o[1]=ex;o[2]=trade;o[3]=held.size();o[4]=cash;o[5]=stale;o[6]=select;o[7]=reb;o[8]=missing;o[9]=frozen;o[10]=exits;o[11]=staleexit;
 }
}
