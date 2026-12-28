// tex = layer (premultiplied), dst = canvas so far (premultiplied)
uniform sampler2D dst;
uniform sampler2D matte; uniform int hasMatte; uniform int matteLuma; uniform int matteInv;
uniform int mode; uniform float opacity;
float bl(int m,float b,float s){
  if(m==2)return b*s; if(m==3)return b+s-b*s; if(m==4)return b<.5?2.*b*s:1.-2.*(1.-b)*(1.-s);
  if(m==5)return min(b,s); if(m==6)return max(b,s);
  if(m==7)return b<=0.?0.:s>=1.?1.:min(1.,b/(1.-s)); if(m==8)return b>=1.?1.:s<=0.?0.:1.-min(1.,(1.-b)/s);
  if(m==9)return s<.5?2.*b*s:1.-2.*(1.-b)*(1.-s);
  if(m==10){float d=b<=.25?((16.*b-12.)*b+4.)*b:sqrt(max(b,0.));return s<=.5?b-(1.-2.*s)*b*(1.-b):b+(2.*s-1.)*(d-b);}
  if(m==11)return abs(b-s); if(m==12)return b+s-2.*b*s; if(m==13)return b+s; if(m==14)return max(0.,b-s);
  if(m==15)return s<=0.?1.:min(1.,b/s); if(m==16)return max(0.,b+s-1.); if(m==17)return b+2.*s-1.;
  if(m==18)return s<.5?(s<=0.?0.:1.-min(1.,(1.-b)/(2.*s))):(s>=1.?1.:min(1.,b/(2.*(1.-s))));
  if(m==19)return s<.5?min(b,2.*s):max(b,2.*s-1.);
  if(m==20){float v=s<.5?(s<=0.?0.:1.-min(1.,(1.-b)/(2.*s))):(s>=1.?1.:min(1.,b/(2.*(1.-s))));return v<.5?0.:1.;}
  return s;
}
float lum(vec3 c){return dot(c,vec3(.3,.59,.11));}
vec3 clipc(vec3 c){float l=lum(c),n=min(c.r,min(c.g,c.b)),x=max(c.r,max(c.g,c.b));if(n<0.)c=l+(c-l)*l/(l-n+1e-6);if(x>1.)c=l+(c-l)*(1.-l)/(x-l+1e-6);return c;}
vec3 setl(vec3 c,float l){return clipc(c+l-lum(c));}
float satu(vec3 c){return max(c.r,max(c.g,c.b))-min(c.r,min(c.g,c.b));}
vec3 sets(vec3 c,float s){float n=min(c.r,min(c.g,c.b)),x=max(c.r,max(c.g,c.b));return x>n?(c-n)*s/(x-n):vec3(0);}
void main(){
  vec4 s=texture(tex,uv)*opacity,b=texture(dst,uv);
  if(hasMatte==1){vec4 m=texture(matte,uv);float k=matteLuma==1?luma(m.rgb):m.a;if(matteInv==1)k=1.-k;s*=sat(k);}
  if(mode==27){fragColor=b*(1.-s.a);return;}            // stencil out: layer punches a hole
  if(mode==28){fragColor=b*s.a;return;}                 // stencil in: keep only what is under the layer
  if(mode==29){fragColor=vec4(s.rgb*b.a+b.rgb*(1.-s.a),b.a);return;} // clip to below (atop)
  if(mode==30){fragColor=b+s*(1.-b.a);return;}          // behind
  if(mode==1){float h=hash21(uv*res+seed);s=s.a>h?vec4(s.rgb/max(s.a,1e-5),1.):vec4(0);fragColor=s+b*(1.-s.a);return;} // dissolve
  if(mode==0){fragColor=s+b*(1.-s.a);return;}
  vec3 cs=unpre(s).rgb,cb=unpre(b).rgb,r;
  if(mode==13){r=cb+cs;}
  else if(mode==21){r=setl(sets(cs,satu(cb)),lum(cb));} else if(mode==22){r=setl(sets(cb,satu(cs)),lum(cb));}
  else if(mode==23){r=setl(cs,lum(cb));} else if(mode==24){r=setl(cb,lum(cs));}
  else if(mode==25){r=lum(cs)<lum(cb)?cs:cb;} else if(mode==26){r=lum(cs)>lum(cb)?cs:cb;}
  else{vec3 a=sat(cs),d=sat(cb);r=vec3(bl(mode,d.r,a.r),bl(mode,d.g,a.g),bl(mode,d.b,a.b));}
  vec3 o=(1.-b.a)*s.rgb+(1.-s.a)*b.rgb+s.a*b.a*r;
  fragColor=vec4(o,s.a+b.a*(1.-s.a));
}
