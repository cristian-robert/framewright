// Decoded planes -> gamma-encoded Rec.709 working space, premultiplied.
uniform sampler2D P0,P1,P2,P3;
uniform int kind;      // 0 planar yuv, 1 nv12/p010, 2 rgb(a)
uniform float depthMul; // brings n-bit samples stored in 16 bits to 0..1
uniform int full; uniform int matrix_; uniform int hasA; uniform int premul; uniform int rotation;
uniform int space;     // input colour space, see SPACES in compositor.py
uniform int hdrOut;
vec3 pq2lin(vec3 e){e=pow(max(e,0.),vec3(1./78.84375));return pow(max(e-.8359375,0.)/(18.8515625-18.6875*e),vec3(1./.1593017578))*10000.;}
vec3 hlg2lin(vec3 e){vec3 s=mix(e*e/3.,(exp((e-.55991073)/.17883277)+.28466892)/12.,step(.5,e));float y=dot(s,vec3(.2627,.678,.0593));return s*pow(max(y,1e-6),.2)*1000.;}
const mat3 M2020_709=mat3(1.6605,-.1246,-.0182,-.5876,1.1329,-.1006,-.0728,-.0083,1.1187);
const mat3 SG3C_709=mat3(1.6269,-.1786,-.0444,-.5401,1.4179,-.1960,-.0868,-.2394,1.2404);
const mat3 VG_709=mat3(1.8064,-.1701,-.0252,-.6957,1.3059,-.1545,-.1108,-.1358,1.1797);
const mat3 AWG3_709=mat3(1.6175,-.0706,-.0211,-.5373,1.3346,-.2270,-.0802,-.2640,1.2481);
const mat3 AWG4_709=mat3(1.8931,-.2057,-.0127,-.7809,1.3403,-.1522,-.1122,-.1346,1.1649);
const mat3 CG_709=mat3(1.9239,-.2043,-.0237,-.7988,1.4959,-.4201,-.1251,-.2916,1.4438);
const mat3 DG_709=mat3(1.6747,-.0981,-.0410,-.5798,1.3340,-.2430,-.0949,-.2359,1.2840);
const mat3 P3_709=mat3(1.2249,-.0420,-.0196,-.2249,1.0420,-.0786,0.,0.,1.0982);
vec3 shoulder(vec3 c,float peak){ // linear below the knee, smooth roll-off to 1 above it
  float m=max(c.r,max(c.g,c.b));float k=.62;if(m<=k)return c;
  float x=(m-k)/(peak-k),s=(1.-k)/(peak-k);float y=x/(x+(1.-x)*s+1e-6);y=min(y,1.);
  float o=k+(1.-k)*(1.-exp(-(m-k)/(1.-k)))/(1.-exp(-(peak-k)/(1.-k)));
  vec3 r=c*(o/m);float d=sat((m-1.)/(peak));return mix(r,vec3(max(r.r,max(r.g,r.b))),d*.35);}
vec3 toWorking(vec3 c){
  if(space==0||space==1)return c;                     // rec709 / srgb
  vec3 l;float peak=4.;
  if(space==2){l=M2020_709*(pq2lin(c)/203.);peak=4.9;}
  else if(space==3){l=M2020_709*(hlg2lin(c)/203.);peak=4.9;}
  else if(space==4){l=mix((c*1023.-95.)*.01125/(171.2102946929-95.),pow(vec3(10),(c*1023.-420.)/261.5)*(.18+.01)-.01,step(171.2102946929/1023.,c));l=SG3C_709*l;peak=6.;} // S-Log3
  else if(space==5){l=mix((c-.125)/5.6,pow(vec3(10),(c-.598206)/.241514)-.00873,step(.181,c));l=VG_709*l;peak=6.;}     // V-Log
  else if(space==6){l=mix((c-.092809)/5.367655,(pow(vec3(10),(c-.385537)/.247190)-.052272)/5.555556,step(.1496582,c));l=AWG3_709*l;peak=6.;} // LogC3
  else if(space==7){float a=(pow(2.,18.)-16.)/117.45,b=(1023.-95.)/1023.,cc=95./1023.;float s=(7.*log(2.)*pow(2.,7.-14.*cc/b))/(a*b),t=(pow(2.,14.*(-cc/b)+6.)-64.)/a;l=mix(c*s+t,(pow(vec3(2),14.*(c-cc)/b+6.)-64.)/a,step(0.,c));l=AWG4_709*l;peak=6.;} // LogC4
  else if(space==8){vec3 lo=-(pow(vec3(10),(.12783901-c)/.36726845)-1.)/14.98325,mi=(c-.12512219)/1.9754798,hi=(pow(vec3(10),(c-.12240537)/.36726845)-1.)/14.98325;l=c.r<0.?lo:mi;l=mix(mix(mi,hi,step(.15277891,c)),lo,step(c,vec3(.097465473)));l=CG_709*l*.9;peak=6.;} // C-Log3
  else if(space==9){const float R0=-.05641088,Rt=.01,cc=47.28711236,b=.00964052,g=.08550479,d=.69336945;float Pt=cc*(Rt-R0)*(Rt-R0);l=mix(sqrt(max(c,0.)/cc)+R0,pow(vec3(2),(c-d)/g)-b,step(Pt,c));l=M2020_709*l;peak=6.;} // Apple Log
  else if(space==10){l=mix((c-.092864)/8.799461,(pow(vec3(10),(c-.384316)/.245281)-.064829)/5.555556,step(.100686685370811,c));l=M2020_709*l;peak=6.;} // F-Log2
  else if(space==11){l=mix((c-.0929)/6.025,(pow(vec3(10),3.89616*c-2.27752)-.0108)/.9892,step(.14,c));l=DG_709*l;peak=6.;} // D-Log
  else if(space==12){return toSrgb(P3_709*toLin(c));}   // Display P3
  else if(space==13){return toSrgb(c);}                // linear
  else if(space==14){return toSrgb(M2020_709*toLin(c));} // Rec.2020 SDR
  if(hdrOut==0)l=shoulder(max(l,0.),peak);
  return toSrgb(l);
}
void main(){
  vec2 p=uv;
  if(rotation==90)p=vec2(1.-uv.y,uv.x); else if(rotation==180)p=1.-uv; else if(rotation==270)p=vec2(uv.y,1.-uv.x);
  vec3 c;float a=1.;
  if(kind==2){vec4 q=texture(P0,p);c=q.rgb;a=hasA==1?q.a:1.;}
  else{
    vec3 y;
    if(kind==1){y=vec3(texture(P0,p).r,texture(P1,p).rg);}else{y=vec3(texture(P0,p).r,texture(P1,p).r,texture(P2,p).r);if(hasA==1)a=texture(P3,p).r*depthMul;}
    y*=depthMul;
    if(full==1)y.yz-=.5;else{y.x=(y.x-16./255.)*(255./219.);y.yz=(y.yz-128./255.)*(255./224.);}
    vec2 k=matrix_==0?vec2(.299,.114):matrix_==1?vec2(.2126,.0722):vec2(.2627,.0593);
    float r=y.x+2.*(1.-k.x)*y.z,b=y.x+2.*(1.-k.y)*y.y;c=vec3(r,(y.x-k.x*r-k.y*b)/(1.-k.x-k.y),b);
  }
  if(premul==1&&a>0.)c=min(c/a,vec3(1.));
  c=toWorking(c);
  fragColor=vec4(c*a,a);
}
