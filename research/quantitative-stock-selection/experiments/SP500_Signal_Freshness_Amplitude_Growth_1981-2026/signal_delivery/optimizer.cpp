#include "prior_optimizer.cpp"
extern "C" void equal_support(const double*Q,int n,int *oi,int*stepsout){
 vector<int>bests;vector<double>eq(50,.02),row(n,0);double best=1e99;int beststeps=0;
 for(int i=0;i<n;i++)for(int j=0;j<n;j++)row[i]+=Q[i*n+j]/n;
 int seeds[2]={0,0};for(int i=1;i<n;i++){if(row[i]<row[seeds[1]])seeds[1]=i;}
 for(int st=0;st<2;st++){
  vector<int>s{seeds[st]};vector<double>g(n);vector<char>in(n,0);in[s[0]]=1;for(int k=0;k<n;k++)g[k]=Q[k*n+s[0]];
  for(int j=1;j<50;j++){int b=-1;double bv=1e99;for(int k=0;k<n;k++)if(!in[k]){double z=Q[k*n+k]+2*g[k];if(z<bv){bv=z;b=k;}}if(b<0)return;s.push_back(b);in[b]=1;for(int k=0;k<n;k++)g[k]+=Q[k*n+b];}
  int steps=0;while(steps<20&&swapbest(Q,n,s,eq,1e-11))steps++;
  double z=objective(Q,n,s,eq);if(z<best){best=z;bests=s;beststeps=steps;}
 }
 for(int j=0;j<50;j++)oi[j]=bests[j];*stepsout=beststeps;
}
double drobj(const double*Q,const double*vol,int n,const vector<int>&s,const vector<double>&w){
 double a=0.;for(int i=0;i<50;i++)a+=w[i]*vol[s[i]];return objective(Q,n,s,w)/(a*a);
}
int drweights(const double*Q,const double*vol,int n,const vector<int>&s,vector<double>&w){
 double q[50][50],g[50],vv[50],a=0,v=0;for(int i=0;i<50;i++){a+=w[i]*(vv[i]=vol[s[i]]);g[i]=0;for(int j=0;j<50;j++){q[i][j]=Q[s[i]*n+s[j]];g[i]+=q[i][j]*w[j];}v+=w[i]*g[i];}
 int it=0;for(;it<400;it++){
  int i=-1,j=-1;double lo=1e99,hi=-1e99;for(int k=0;k<50;k++){double z=(g[k]-v/a*vv[k])/(a*a);if(w[k]<.05-1e-12&&z<lo){lo=z;i=k;}if(w[k]>.001+1e-12&&z>hi){hi=z;j=k;}}
  if(i<0||j<0||hi-lo<1e-7)break;
  double ds=vv[i]-vv[j],dg=g[i]-g[j],b=q[i][i]+q[j][j]-2*q[i][j],tmax=min(.05-w[i],w[j]-.001);
  double best=v/(a*a),t=0;
  auto test=[&](double x){if(x>0&&x<=tmax){double z=(v+2*dg*x+b*x*x)/pow(a+ds*x,2);if(z<best-1e-15){best=z;t=x;}}};
  test(tmax);double denom=b*a-dg*ds;if(abs(denom)>1e-16)test((v*ds-dg*a)/denom);
  if(t<1e-13)break;w[i]+=t;w[j]-=t;v+=2*dg*t+b*t*t;a+=ds*t;for(int k=0;k<50;k++)g[k]+=t*(q[k][i]-q[k][j]);
 }
 return it;
}
int drswap(const double*Q,const double*vol,int n,vector<int>&s,const vector<double>&w){
 vector<double>g(n,0);vector<char>in(n,0);double a=0,v=0;for(int j=0;j<50;j++){in[s[j]]=1;a+=w[j]*vol[s[j]];}
 for(int k=0;k<n;k++)for(int j=0;j<50;j++)g[k]+=Q[k*n+s[j]]*w[j];for(int j=0;j<50;j++)v+=w[j]*g[s[j]];
 double best=v/(a*a)-1e-11;int bi=-1,bk=-1;
 for(int k=0;k<n;k++)if(!in[k])for(int j=0;j<50;j++){
  int i=s[j];double t=w[j],newa=a+t*(vol[k]-vol[i]),newv=v+2*t*(g[k]-g[i])+t*t*(Q[k*n+k]+Q[i*n+i]-2*Q[k*n+i]);
  double z=newv/(newa*newa);if(z<best){best=z;bi=j;bk=k;}
 }
 if(bi<0)return 0;s[bi]=bk;return 1;
}
extern "C" void maxdiv(const double*Q,const double*vol,int n,int*oi,double*ow,int*diag){
 vector<int>s(oi,oi+50);vector<double>w(ow,ow+50);int it=drweights(Q,vol,n,s,w),swaps=0;
 while(swaps<8&&drswap(Q,vol,n,s,w)){swaps++;it=max(it,drweights(Q,vol,n,s,w));}
 for(int j=0;j<50;j++){oi[j]=s[j];ow[j]=w[j];}diag[0]=swaps;diag[1]=it;
}
