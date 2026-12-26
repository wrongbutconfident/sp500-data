#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
double score(const vector<double>&v,double lambda){
 double m=0,s=0;for(double x:v)m+=x;m/=v.size();for(double x:v)s+=(x-m)*(x-m);
 return m+lambda*sqrt(s/v.size());
}
extern "C" double uncertainty_select(int n,int m,int k,const double*q,const int*seeds,int ns,double lambda,int*out){
 k=min(k,n);vector<int>winner;double best=1e100;
 auto at=[&](int a,int i,int j){return q[((size_t)a*n+i)*n+j];};
 for(int seed=0;seed<ns;seed++){
  vector<int>s;vector<char>in(n,0);vector<double>g((size_t)m*n,0),v(m,0),z(m,0);
  auto add=[&](int i){for(int a=0;a<m;a++){v[a]+=at(a,i,i)+2*g[a*n+i];for(int j=0;j<n;j++)g[a*n+j]+=at(a,i,j);}in[i]=1;s.push_back(i);};
  for(int i=0;i<k;i++){int j=seeds[seed*k+i];if(j>=0&&!in[j])add(j);}
  while((int)s.size()<k){
   double bv=1e100;int bj=-1;for(int j=0;j<n;j++)if(!in[j]){for(int a=0;a<m;a++)z[a]=v[a]+at(a,j,j)+2*g[a*n+j];double x=score(z,lambda);if(x<bv){bv=x;bj=j;}}add(bj);
  }
  for(int iter=0;iter<40;iter++){
   double bv=score(v,lambda);int bp=-1,bj=-1;
   for(int j=0;j<n;j++)if(!in[j])for(int p=0;p<k;p++){
    int i=s[p];for(int a=0;a<m;a++)z[a]=v[a]+2*(g[a*n+j]-g[a*n+i])+at(a,j,j)+at(a,i,i)-2*at(a,j,i);
    double x=score(z,lambda);if(x<bv-2.5e-8){bv=x;bp=p;bj=j;}
   }
   if(bp<0)break;int i=s[bp];
   for(int a=0;a<m;a++){v[a]+=2*(g[a*n+bj]-g[a*n+i])+at(a,bj,bj)+at(a,i,i)-2*at(a,bj,i);for(int j=0;j<n;j++)g[a*n+j]+=at(a,bj,j)-at(a,i,j);}
   in[i]=0;in[bj]=1;s[bp]=bj;
  }
  double val=score(v,lambda);if(val<best){best=val;winner=s;}
 }
 fill_n(out,k,-1);copy(winner.begin(),winner.end(),out);return best/(k*k);
}
