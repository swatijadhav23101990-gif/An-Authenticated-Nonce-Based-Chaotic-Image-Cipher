#include <math.h>
#include <stdint.h>
#include <stdlib.h>
/* Chen system: dx=a(y-x), dy=(c-a)x-xz+cy, dz=xy-bz, a=35,b=3,c=28. RK4. */
static void f(const double*s,double*d){
  const double a=35.0,b=3.0,c=28.0;
  d[0]=a*(s[1]-s[0]); d[1]=(c-a)*s[0]-s[0]*s[2]+c*s[1]; d[2]=s[0]*s[1]-b*s[2];
}
static void rk4(double*s,double h){
  double k1[3],k2[3],k3[3],k4[3],t[3];int i;
  f(s,k1); for(i=0;i<3;i++)t[i]=s[i]+0.5*h*k1[i];
  f(t,k2); for(i=0;i<3;i++)t[i]=s[i]+0.5*h*k2[i];
  f(t,k3); for(i=0;i<3;i++)t[i]=s[i]+h*k3[i];
  f(t,k4); for(i=0;i<3;i++)s[i]+=h*(k1[i]+2*k2[i]+2*k3[i]+k4[i])/6.0;
}
static uint8_t q(double v){ return (uint8_t)(((long long)floor(fabs(v)*1e8))&255); }
void chen_stream(double x0,double y0,double z0,double h,int skip,int stride,int n,uint8_t*out){
  double s[3]={x0,y0,z0}; int i,j;
  for(i=0;i<skip;i++)rk4(s,h);
  for(i=0;i<n;i++){ for(j=0;j<stride;j++)rk4(s,h);
    out[i]=(uint8_t)(q(s[0])+q(s[1])+q(s[2])); }
}
void logistic_stream(double x0,double r,int skip,int n,uint8_t*out){
  double x=x0;int i; for(i=0;i<skip;i++)x=r*x*(1-x);
  for(i=0;i<n;i++){x=r*x*(1-x); out[i]=q(x);}
}
void henon_stream(double x0,double y0,int skip,int n,uint8_t*out){
  double x=x0,y=y0,t;int i; for(i=0;i<skip;i++){t=1-1.4*x*x+y;y=0.3*x;x=t;}
  for(i=0;i<n;i++){t=1-1.4*x*x+y;y=0.3*x;x=t; out[i]=q(x)^q(y);}
}
/* two-pass chained diffusion: forward then backward */
void diffuse(const uint8_t*p,const uint8_t*k1,const uint8_t*k2,uint8_t iv1,uint8_t iv2,int n,uint8_t*out){
  uint8_t prev=iv1; int i;
  for(i=0;i<n;i++){ out[i]=(uint8_t)(((p[i]+prev)&255)^k1[i]); prev=out[i]; }
  prev=iv2;
  for(i=n-1;i>=0;i--){ out[i]=(uint8_t)(((out[i]+prev)&255)^k2[i]); prev=out[i]; }
}

/* forward-only chained pass (ablation) */
void diffuse_fwd(const uint8_t*p,const uint8_t*k1,uint8_t iv1,int n,uint8_t*out){
  uint8_t prev=iv1; int i;
  for(i=0;i<n;i++){ out[i]=(uint8_t)(((p[i]+prev)&255)^k1[i]); prev=out[i]; }
}
/* Tinkerbell map x'=x^2-y^2+a x+b y, y'=2xy+c x+d y ; writes x,y doubles; returns number of valid steps (stops if |.|>1e6) */
int tinkerbell(double x,double y,double a,double b,double c,double d,int skip,int n,double*ox,double*oy){
  int i; double t;
  for(i=0;i<skip+n;i++){
    t=x*x-y*y+a*x+b*y; y=2*x*y+c*x+d*y; x=t;
    if(!(fabs(x)<1e6&&fabs(y)<1e6)) return i;
    if(i>=skip){ ox[i-skip]=x; oy[i-skip]=y; }
  }
  return skip+n;
}

/* keyed S-box variant: c_i = S1[((p_i + c_{i-1}) & 255) ^ k1_i] (forward), then S2 in backward pass */
void diffuse_s(const uint8_t*p,const uint8_t*k1,const uint8_t*k2,const uint8_t*S1,const uint8_t*S2,uint8_t iv1,uint8_t iv2,int n,uint8_t*out){
  uint8_t prev=iv1; int i;
  for(i=0;i<n;i++){ out[i]=S1[(uint8_t)(((p[i]+prev)&255)^k1[i])]; prev=out[i]; }
  prev=iv2;
  for(i=n-1;i>=0;i--){ out[i]=S2[(uint8_t)(((out[i]+prev)&255)^k2[i])]; prev=out[i]; }
}
