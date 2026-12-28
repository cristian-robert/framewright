#version 410
in vec2 uv;
out vec4 fragColor;
uniform sampler2D tex;       // input, premultiplied RGBA, row 0 = top
uniform sampler2D tex0;      // the effect's untouched input
uniform vec2 res;            // buffer size in px
uniform float uscale;        // buffer px per canvas px
uniform float time;          // seconds since clip start
uniform float dur;           // clip length
uniform float progress;      // 0..1 through the clip (or the transition)
uniform float T;             // seconds since sequence start
uniform float seed;
uniform int frame;
uniform int pass_;
uniform int passes;
uniform vec4 content;        // the layer without its padding, in uv: x0 y0 x1 y1
#define PI 3.14159265359
#define TAU 6.28318530718
float sat(float x){return clamp(x,0.,1.);} vec2 sat(vec2 x){return clamp(x,0.,1.);} vec3 sat(vec3 x){return clamp(x,0.,1.);} vec4 sat(vec4 x){return clamp(x,0.,1.);}
vec4 S(vec2 p){return texture(tex,p);}                              // premultiplied sample, edges repeat
vec4 Sz(vec2 p){vec2 i=step(vec2(0),p)*step(p,vec2(1));return texture(tex,p)*i.x*i.y;} // transparent outside
vec4 Sm(vec2 p){vec2 m=abs(mod(p+1.,2.)-1.);return texture(tex,m);}   // mirrored outside
vec4 unpre(vec4 c){return c.a>1e-5?vec4(c.rgb/c.a,c.a):vec4(0);}
vec4 pre(vec4 c){return vec4(c.rgb*c.a,c.a);}
float luma(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
vec3 toLin(vec3 c){vec3 s=sign(c);c=abs(c);return s*mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(.04045,c));}
vec3 toSrgb(vec3 c){vec3 s=sign(c);c=abs(c);return s*mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(.0031308,c));}
float hash11(float p){p=fract(p*.1031);p*=p+33.33;p*=p+p;return fract(p);}
float hash21(vec2 p){vec3 q=fract(vec3(p.xyx)*.1031);q+=dot(q,q.yzx+33.33);return fract((q.x+q.y)*q.z);}
vec2 hash22(vec2 p){vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));q+=dot(q,q.yzx+33.33);return fract((q.xx+q.yz)*q.zy);}
vec3 hash33(vec3 p){p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);return fract((p.xxy+p.yxx)*p.zyx);}
float vnoise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*f*(f*(f*6.-15.)+10.);return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+1.),f.x),f.y);}
float vnoise3(vec3 p){float z=floor(p.z),f=fract(p.z);f=f*f*(3.-2.*f);return mix(vnoise(p.xy+z*37.17),vnoise(p.xy+(z+1.)*37.17),f);}
float fbm(vec2 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*vnoise(p);p=mat2(1.6,1.2,-1.2,1.6)*p;a*=.5;}return s;}
float fbm3(vec3 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*vnoise3(p);p.xy=mat2(1.6,1.2,-1.2,1.6)*p.xy;p.z*=1.7;a*=.5;}return s;}
vec3 rgb2hsv(vec3 c){vec4 K=vec4(0.,-1./3.,2./3.,-1.);vec4 p=mix(vec4(c.bg,K.wz),vec4(c.gb,K.xy),step(c.b,c.g));vec4 q=mix(vec4(p.xyw,c.r),vec4(c.r,p.yzx),step(p.x,c.r));float d=q.x-min(q.w,q.y);return vec3(abs(q.z+(q.w-q.y)/(6.*d+1e-10)),d/(q.x+1e-10),q.x);}
vec3 hsv2rgb(vec3 c){vec3 p=abs(fract(c.xxx+vec3(1.,2./3.,1./3.))*6.-3.);return c.z*mix(vec3(1),sat(p-1.),c.y);}
vec3 rgb2hsl(vec3 c){float a=max(c.r,max(c.g,c.b)),i=min(c.r,min(c.g,c.b)),l=(a+i)*.5,d=a-i;if(d<1e-6)return vec3(0,0,l);float s=l>.5?d/(2.-a-i):d/(a+i);float h=a==c.r?(c.g-c.b)/d+(c.g<c.b?6.:0.):a==c.g?(c.b-c.r)/d+2.:(c.r-c.g)/d+4.;return vec3(h/6.,s,l);}
vec3 hsl2rgb(vec3 c){vec3 p=sat(abs(mod(c.x*6.+vec3(0,4,2),6.)-3.)-1.);return c.z+c.y*(p-.5)*(1.-abs(2.*c.z-1.));}
vec3 lin2oklab(vec3 c){float l=.4122214708*c.r+.5363325363*c.g+.0514459929*c.b,m=.2119034982*c.r+.6806995451*c.g+.1073969566*c.b,s=.0883024619*c.r+.2817188376*c.g+.6299787005*c.b;vec3 k=sign(vec3(l,m,s))*pow(abs(vec3(l,m,s)),vec3(1./3.));return vec3(.2104542553*k.x+.7936177850*k.y-.0040720468*k.z,1.9779984951*k.x-2.4285922050*k.y+.4505937099*k.z,.0259040371*k.x+.7827717662*k.y-.8086757660*k.z);}
vec3 oklab2lin(vec3 c){vec3 k=vec3(c.x+.3963377774*c.y+.2158037573*c.z,c.x-.1055613458*c.y-.0638541728*c.z,c.x-.0894841775*c.y-1.2914855480*c.z);k=k*k*k;return vec3(4.0767416621*k.x-3.3077115913*k.y+.2309699292*k.z,-1.2684380046*k.x+2.6097574011*k.y-.3413193965*k.z,-.0041960863*k.x-.7034186147*k.y+1.7076147010*k.z);}
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
float sdBox(vec2 p,vec2 b,float r){vec2 q=abs(p)-b+r;return min(max(q.x,q.y),0.)+length(max(q,0.))-r;}
float aastep(float e,float x){float w=fwidth(x)*.7;return smoothstep(e-w,e+w,x);}
vec3 screen_(vec3 a,vec3 b){return 1.-(1.-sat(a))*(1.-sat(b));}
