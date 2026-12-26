#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
using namespace std;
// Matrices stacked [scenario][n][n]. Constant cardinality, equal weights. Objective max raw subset variance sum.
extern "C" double robust_select(int n,int m,int k,const double* q,const int* seeds,int ns,int*out){
 k=min(k,n); vector<int> winner;double best=1e100;
 auto at=[&](int a,int i,int j){return q[((size_t)a*n+i)*n+j];};
 auto objective=[&](const vector<double>&v){return *max_element(v.begin(),v.end());};
 for(int seed=0;seed<ns;seed++){
  vector<int>s;vector<char>in(n,0);vector<double>g((size_t)m*n,0),v(m,0);
  auto add=[&](int i){for(int a=0;a<m;a++){v[a]+=at(a,i,i)+2*g[a*n+i];for(int j=0;j<n;j++)g[a*n+j]+=at(a,i,j);}in[i]=1;s.push_back(i);};
  // Complete seed support from existing scenario optima; optional single seed if -1 padded.
  for(int i=0;i<k;i++){int j=seeds[seed*k+i];if(j>=0&&!in[j])add(j);}
  while((int)s.size()<k){
   double bv=1e100;int bj=-1;
   for(int j=0;j<n;j++)if(!in[j]){double z=-1e100;for(int a=0;a<m;a++)z=max(z,v[a]+at(a,j,j)+2*g[a*n+j]);if(z<bv){bv=z;bj=j;}}
   add(bj);
  }
  for(int iter=0;iter<40;iter++){
   double bv=objective(v);int bp=-1,bj=-1;
   for(int j=0;j<n;j++)if(!in[j])for(int p=0;p<k;p++){
    int i=s[p];double z=-1e100;
    for(int a=0;a<m;a++)z=max(z,v[a]+2*(g[a*n+j]-g[a*n+i])+at(a,j,j)+at(a,i,i)-2*at(a,j,i));
    if(z<bv-2.5e-8){bv=z;bp=p;bj=j;}
   }
   if(bp<0)break;
   int i=s[bp];for(int a=0;a<m;a++){v[a]+=2*(g[a*n+bj]-g[a*n+i])+at(a,bj,bj)+at(a,i,i)-2*at(a,bj,i);for(int j=0;j<n;j++)g[a*n+j]+=at(a,bj,j)-at(a,i,j);}
   in[i]=0;in[bj]=1;s[bp]=bj;
  }
  double val=objective(v);if(val<best){best=val;winner=s;}
 }
 fill_n(out,k,-1);copy(winner.begin(),winner.end(),out);return best/(k*k);
}
