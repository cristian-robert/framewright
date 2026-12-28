/*! {"id":"whip_pan","name":"Whip Pan","category":"slide","desc":"The camera whips away and lands on the new shot, with real directional motion blur","tags":"swish swipe fast seamless whip woosh pan handheld","params":{"angle":{"type":"angle","default":180,"desc":"Direction the picture travels: 180 left, 0 right, 270 up, 90 down"},"distance":{"type":"float","default":1.4,"min":0.3,"max":4,"desc":"Travel in screens"},"blur":{"type":"float","default":1,"min":0,"max":2},"overshoot":{"type":"float","default":0.6,"min":0,"max":2,"desc":"How far it swings past before settling"}},"dur":0.5,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90},"diagonal":{"angle":215},"violent":{"distance":2.6,"blur":1.4,"overshoot":1.2}}} */
#define N 56
#define SH .085
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
vec4 at(vec2 uv,float t){vec2 d=dirv(p_angle)*p_distance;float e=whip(t,p_overshoot);return mix(getFromM(uv-d*e),getToM(uv+d*(1.-e)),smoothstep(.47,.53,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"smooth_slide","name":"Smooth Slide","category":"slide","desc":"Seamless slide: both shots move as one strip, softly eased, with natural motion blur","tags":"push seamless move pan slide left right up down","params":{"angle":{"type":"angle","default":180,"desc":"Direction the picture travels"},"blur":{"type":"float","default":1,"min":0,"max":2},"gap":{"type":"float","default":0,"min":0,"max":400,"unit":"px","desc":"Space between the two shots"},"gap_color":{"type":"color","default":"#000000"}},"dur":0.6,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90},"framed":{"gap":60,"gap_color":"#FFFFFF"}}} */
#define N 40
#define SH .09
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eiox(float x){x=sat(x);return x<.5?8.*x*x*x*x:1.-8.*pow(1.-x,4.);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle)),g=d*(1.+p_gap/dot(abs(d),res)),w=1./res;float e=eiox(t);vec2 a=uv-g*e,b=uv+g*(1.-e);
  float ia=inbox(a,w),ib=inbox(b,w);return getFrom(a)*ia+getTo(b)*ib+(p_gap>0.?pre(p_gap_color)*(1.-sat(ia+ib)):vec4(0));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"elastic_push","name":"Elastic Push","category":"slide","desc":"The new shot shoves the old one out and wobbles like a spring before it rests","tags":"spring bounce push rubber spring motion","params":{"angle":{"type":"angle","default":180},"wobble":{"type":"float","default":0.5,"min":0,"max":1,"desc":"How loose the spring is"},"blur":{"type":"float","default":0.8,"min":0,"max":2}},"dur":0.9,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90},"jelly":{"wobble":1}}} */
#define N 28
#define SH .045
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float spring(float t,float d,float f){float w=TAU*f;return 1.-exp(-d*t)*(cos(w*t)+d/w*sin(w*t))*(1.-pow(t,6.));}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle));float e=spring(t,mix(9.,4.6,p_wobble),mix(.8,1.6,p_wobble));vec2 a=uv-d*e,b=a+d;float ia=inbox(a,1./res);return getFrom(a)*ia+getToM(b)*(1.-ia);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"bounce","name":"Drop and Bounce","category":"slide","desc":"The new shot drops in, hits the edge and bounces to rest over the darkening old shot","tags":"fall drop bounce gravity slide drop","params":{"angle":{"type":"angle","default":90,"desc":"Direction of the fall"},"shadow":{"type":"float","default":0.5,"min":0,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.9,"presets":{"from_top":{"angle":90},"from_bottom":{"angle":270},"from_left":{"angle":0},"from_right":{"angle":180}}} */
#define N 20
#define SH .03
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
float bo(float x){float n=7.5625,d=2.75;if(x<1./d)return n*x*x;if(x<2./d){x-=1.5/d;return n*x*x+.75;}if(x<2.5/d){x-=2.25/d;return n*x*x+.9375;}x-=2.625/d;return n*x*x+.984375;}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle)),b=uv+d*(1.-bo(t));float ib=inbox(b,1./res),e=bo(t);
  float edge=dot(uv-.5,d)+.5-e;vec4 A=seen(getFrom(uv),1.-t,getTo(uv).a);A.rgb*=1.-p_shadow*(.55*smoothstep(0.,.6,t)+.6*exp(-max(edge,0.)*9.)*smoothstep(0.,.12,t));return over(getTo(b)*ib,A);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"split_push","name":"Split Push","category":"slide","desc":"The frame splits in two halves that push the new shot in from opposite sides","tags":"split halves opposite push screen split","params":{"direction":{"type":"enum","options":["horizontal","vertical"],"default":"horizontal","desc":"Which way the halves travel"},"stagger":{"type":"float","default":0.12,"min":0,"max":0.6},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.7,"presets":{"horizontal":{"direction":"horizontal"},"vertical":{"direction":"vertical"},"staggered":{"stagger":0.4}}} */
#define N 32
#define SH .08
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eiox(float x){x=sat(x);return x<.5?8.*x*x*x*x:1.-8.*pow(1.-x,4.);}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 at(vec2 uv,float t){bool v=p_direction==1;float side=step(.5,v?uv.x:uv.y),e=eiox(sat(t*(1.+p_stagger)-p_stagger*side));vec2 d=(v?vec2(0,1):vec2(1,0))*(side*2.-1.);
  vec2 a=uv-d*e,b=a+d;return getFrom(a)*inbox(a,1./res)+getTo(b)*inbox(b,1./res);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"slide_strips","name":"Slide Strips","category":"slide","desc":"The picture is cut into strips that slide in one after another","tags":"strips bands comb band slide slices stagger triptych","params":{"strips":{"type":"int","default":7,"min":2,"max":40},"angle":{"type":"angle","default":180},"stagger":{"type":"float","default":0.45,"min":0,"max":0.9},"alternate":{"type":"bool","default":false,"desc":"Every other strip travels the other way"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"left":{"angle":180},"up":{"angle":270},"zipper":{"alternate":true,"stagger":0.5,"strips":10},"triptych":{"strips":3,"angle":270,"alternate":true,"stagger":0.2},"many":{"strips":24,"stagger":0.6}}} */
#define N 28
#define SH .07
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eiox(float x){x=sat(x);return x<.5?8.*x*x*x*x:1.-8.*pow(1.-x,4.);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle));float n=float(p_strips),k=min(floor((abs(d.x)>.5?uv.y:uv.x)*n),n-1.);float e=eiox(t*(1.+p_stagger)-p_stagger*k/max(n-1.,1.));
  if(p_alternate==1&&mod(k,2.)>.5)d=-d;vec2 a=uv-d*e,b=a+d;return getFrom(a)*inbox(a,1./res)+getTo(b)*inbox(b,1./res);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"slice","name":"Slice","category":"slide","desc":"One clean diagonal cut: the two halves of the old shot slip apart along the blade and open on the new one","tags":"cut diagonal slash blade split diagonal slices","params":{"angle":{"type":"angle","default":-62,"desc":"Angle of the cut"},"flash":{"type":"float","default":0.8,"min":0,"max":2,"desc":"Glint that runs along the blade"},"flash_color":{"type":"color","default":"#FFFFFF"},"shadow":{"type":"float","default":0.6,"min":0,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"steep":{"angle":-62},"flat":{"angle":-18},"vertical":{"angle":90},"horizontal":{"angle":0},"hot":{"flash":2,"flash_color":"#FFB26B"}}} */
#define N 28
#define SH .06
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eiox(float x){x=sat(x);return x<.5?8.*x*x*x*x:1.-8.*pow(1.-x,4.);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),d=dirv(p_angle),n=vec2(-d.y,d.x),p=(uv-.5)*as;float e=pow(sat((t-.18)/.82),2.6),g=e*(abs(n.x)*as.x+abs(n.y))*1.02,s=dot(p,n)>0.?1.:-1.;
  vec2 q=p-s*(n*g*.5+d*g*.35);float m=sat((s*dot(q,n))*res.y+.5);vec2 u=q/as+.5;vec4 A=getFrom(u)*inbox(u,1./res)*m;
  vec4 B=seen(getTo((uv-.5)*mix(.88,1.,1.-pow(1.-t,3.))+.5),t,getFrom(uv).a);float open=max(g*.5-abs(dot(p,n)),0.);B.rgb*=1.-p_shadow*(1.-e)*exp(-open*14.);
  float cut=smoothstep(0.,.2,t),along=dot(p,d)/(length(as)*.5);float gl=exp(-abs(dot(p,n))*res.y/(3.*max(uscale,.2)+res.y*.004))*smoothstep(.55,0.,abs(along-mix(-1.4,1.4,cut)))*step(t,.3)*p_flash;
  return over(A,B)+vec4(p_flash_color.rgb*gl,0);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"cover","name":"Slide Over","category":"slide","desc":"The new shot slides over the old one, which drags behind and dims","tags":"slide in cover overlay stack move in","params":{"angle":{"type":"angle","default":180,"desc":"Direction the new shot travels"},"shadow":{"type":"float","default":0.6,"min":0,"max":1},"depth":{"type":"float","default":0.3,"min":0,"max":1,"desc":"How far the old shot is dragged along"},"blur":{"type":"float","default":0.8,"min":0,"max":2}},"dur":0.6,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90},"corner":{"angle":225}}} */
#define N 24
#define SH .06
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=1.-pow(1.-t,4.);e=mix(e,smoothstep(0.,1.,t),.35);vec2 d=dirv(p_angle);d/=max(abs(d.x),abs(d.y));vec2 b=uv+d*(1.-e)*step(.01,abs(d));vec2 a=uv-d*p_depth*e;
  vec2 o=max(max(-b,b-1.),0.)*res/res.y;float sh=p_shadow*exp(-length(o)*9.)*smoothstep(0.,.1,t);vec4 A=seen(min(abs(d.x),abs(d.y))>.01?getFromM(a):getFrom(a)*inbox(a,1./res),1.-t,getTo(uv).a);A.rgb*=(1.-.6*e*p_shadow)*(1.-.7*sh);return over(getTo(b)*inbox(b,1./res),A);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"uncover","name":"Slide Away","category":"slide","desc":"The old shot slides off while the new one drifts into place behind it","tags":"reveal slide out move out uncover pass through","params":{"angle":{"type":"angle","default":180},"shadow":{"type":"float","default":0.7,"min":0,"max":1},"depth":{"type":"float","default":0.3,"min":0,"max":1,"desc":"How far the new shot travels along behind it"},"blur":{"type":"float","default":0.8,"min":0,"max":2}},"dur":0.6,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90},"corner":{"angle":315}}} */
#define N 24
#define SH .06
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=mix(t*t*t,smoothstep(0.,1.,t),.5);vec2 d=dirv(p_angle);d/=max(abs(d.x),abs(d.y));vec2 a=uv-d*e*1.02*step(.01,abs(d)),b=uv+d*p_depth*(1.-e);
  vec2 o=max(max(-a,a-1.),0.)*res/res.y;float sh=p_shadow*exp(-length(o)*8.)*smoothstep(1.,.8,t);vec4 B=seen(min(abs(d.x),abs(d.y))>.01?getToM(b):getTo(b)*inbox(b,1./res),t,getFrom(uv).a);B.rgb*=(1.-.65*(1.-e)*p_shadow)*(1.-.7*sh);return over(getFrom(a)*inbox(a,1./res),B);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"parallax_push","name":"Parallax Push","category":"slide","desc":"The edge travels fast while both pictures drift slower behind it, like windows with depth","tags":"depth layers push premium parallax","params":{"angle":{"type":"angle","default":180},"parallax":{"type":"float","default":0.6,"min":0,"max":1},"shadow":{"type":"float","default":0.5,"min":0,"max":1},"blur":{"type":"float","default":0.8,"min":0,"max":2}},"dur":0.8,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90},"deep":{"parallax":0.9,"shadow":0.8}}} */
#define N 28
#define SH .07
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eiox(float x){x=sat(x);return x<.5?8.*x*x*x*x:1.-8.*pow(1.-x,4.);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle));float e=eiox(t),x=dot(uv-.5,-d)+.5,k=1.-p_parallax,px=1./dot(abs(d),res);float m=sat((x-(1.-e))/px+.5);
  vec4 A=getFrom(uv-d*e*k),B=getToM(uv+d*(1.-e)*k);A.rgb*=1.-p_shadow*(.35*e+.7*exp(-max(1.-e-x,0.)*11.)*smoothstep(0.,.15,t));return mix(A,B,m);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"stretch","name":"Stretch","category":"slide","desc":"The old shot is pulled like rubber until it smears, and the new one snaps back from the smear","tags":"rubber smear elastic stretch left right pull distort","params":{"angle":{"type":"angle","default":180},"amount":{"type":"float","default":8,"min":2,"max":30,"desc":"How far it is stretched"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.6,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90},"extreme":{"amount":22}}} */
#define N 40
#define SH .09
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle));float x=dot(uv-.5,d)+.5,k=log(p_amount),q=2.*t,ua=x*exp(-k*q*q*q);q=2.-2.*t;float ub=1.-(1.-x)*exp(-k*(1.7*q*q*q*q-.7*q*q*q));
  return mix(getFrom(uv+d*(ua-x)),getToM(uv+d*(ub-x)),smoothstep(.46,.54,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"squeeze_push","name":"Squeeze","category":"slide","desc":"The new shot unfolds from one edge and squashes the old one flat against the other","tags":"compress squash squeeze shrink stretch wipe","params":{"angle":{"type":"angle","default":180},"smooth_edge":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Pictures bend as they squash instead of scaling evenly"},"blur":{"type":"float","default":0.8,"min":0,"max":2}},"dur":0.7,"presets":{"left":{"angle":180},"right":{"angle":0},"up":{"angle":270},"down":{"angle":90}}} */
#define N 20
#define SH .06
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle));float e=eio(t),x=dot(uv-.5,-d)+.5,b=1.-e,px=1./dot(abs(d),res),m=sat((x-b)/px+.5);float ua=sat(x/max(b,1e-3)),ub=sat((x-b)/max(e,1e-3)),k=p_smooth_edge;
  ua=mix(ua,pow(ua,1.+2.5*e),k);ub=mix(ub,1.-pow(1.-ub,1.+2.5*b),k);vec4 A=getFrom(uv-d*(ua-x)),B=getTo(uv-d*(ub-x));A.rgb*=1.-.45*e*pow(ua,4.);B.rgb*=1.-.45*b*pow(1.-ub,4.);return mix(A,B,m);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"film_roll","name":"Film Roll","category":"slide","desc":"The strip of film races through the gate, frame after frame, and stops on the new shot","tags":"roll reel frames gate vertical scroll projector","params":{"frames":{"type":"int","default":4,"min":1,"max":12,"desc":"Frames that fly past"},"angle":{"type":"angle","default":270},"gap":{"type":"float","default":36,"min":0,"max":300,"unit":"px","desc":"Dark bar between frames"},"bar_color":{"type":"color","default":"#0A0808"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"up":{"angle":270},"down":{"angle":90},"sideways":{"angle":180},"long":{"frames":9},"single":{"frames":1}}} */
#define N 48
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
vec4 at(vec2 uv,float t){vec2 d=round(dirv(p_angle)),ax=abs(d);float len=dot(ax,res),g=p_gap/len,n=float(p_frames),e=whip(t,.35)*n*(1.+g);float x=dot(uv-.5,-d)+.5+e,k=floor((x+g*.5)/(1.+g)),u=x-k*(1.+g);
  float in_=sat(min(u,1.-u)*len+.5);vec2 q=uv-d*(u-dot(uv-.5,-d)-.5);vec4 c=(k<=0.||(k<n&&mod(k,2.)<.5))?getFrom(q):getTo(q);return mix(pre(p_bar_color),c,in_);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"slot_machine","name":"Slot Machine","category":"slide","desc":"Reels spin at different speeds and click into place one by one","tags":"reels casino columns spin jackpot slots","params":{"reels":{"type":"int","default":5,"min":2,"max":16},"turns":{"type":"float","default":3,"min":1,"max":8},"stagger":{"type":"float","default":0.45,"min":0,"max":0.8},"shade":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Round shading of the reels while they spin"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.3,"presets":{"three":{"reels":3},"many":{"reels":12,"turns":4},"calm":{"turns":1,"stagger":0.3}}} */
#define N 36
#define SH .035
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 at(vec2 uv,float t){float n=float(p_reels),k=min(floor(uv.x*n),n-1.),T0=sat(t/(1.-p_stagger*(1.-k/max(n-1.,1.))+1e-4)),q=1.-T0,turns=ceil(p_turns)*2.-1.;
  float e=turns*(1.-q*q*q-.02*sin(T0*PI*4.)*T0*q)*smoothstep(0.,.25,T0);
  float y=uv.y-e,c=floor(y),u=y-c;bool B=c<=-turns||mod(-c,2.)>.5;vec4 o=B?getTo(vec2(uv.x,u)):getFrom(vec2(uv.x,u));
  float spin=smoothstep(0.,.12,T0)*smoothstep(1.,.86,T0),rx=fract(uv.x*n);o.rgb*=1.-p_shade*spin*(.75*pow(abs(uv.y*2.-1.),3.)+.5*pow(abs(rx*2.-1.),10.));return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"tile_pan","name":"Tile Pan","category":"slide","desc":"The camera pulls back to a wall of both shots, glides across it and pushes into the new one","tags":"grid wall mosaic pan zoom out multi screen","params":{"zoom":{"type":"float","default":2.4,"min":1.2,"max":6,"desc":"How far the camera pulls back"},"steps_x":{"type":"int","default":1,"min":-5,"max":5},"steps_y":{"type":"int","default":1,"min":-5,"max":5},"gap":{"type":"float","default":24,"min":0,"max":200,"unit":"px"},"gap_color":{"type":"color","default":"#0B0B0D"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.0,"presets":{"diagonal":{"steps_x":1,"steps_y":1},"sideways":{"steps_x":3,"steps_y":0},"tower":{"steps_x":0,"steps_y":3},"far":{"zoom":4.5,"steps_x":3,"steps_y":2}}} */
#define N 24
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 at(vec2 uv,float t){float z=mix(1.,p_zoom,smoothstep(0.,.42,t)*smoothstep(1.,.58,t)),e=eio(sat((t-.14)/.72));vec2 g=1.+p_gap/res*vec2(1),st=vec2(p_steps_x,p_steps_y);
  vec2 p=(uv-.5)*z+.5+st*g*e,c=floor((p+(g-1.)*.5)/g),u=p-c*g;vec2 m=sat(min(u,1.-u)*res/z+.5);bool B=c==st||(c!=vec2(0)&&mod(c.x+c.y,2.)>.5);
  return mix(pre(p_gap_color),B?getTo(u):getFrom(u),m.x*m.y);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"whip_tear","name":"Whip Tear","category":"slide","desc":"The old shot rips along a ragged line and the pieces are whipped off in opposite directions","tags":"rip tear torn jagged paper split whip","params":{"angle":{"type":"angle","default":0,"desc":"Direction of the rip"},"pieces":{"type":"int","default":3,"min":2,"max":8},"edge":{"type":"float","default":26,"min":0,"max":80,"unit":"px","desc":"White paper edge"},"roughness":{"type":"float","default":1,"min":0,"max":3},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.7,"presets":{"two_halves":{"pieces":2},"vertical":{"angle":90},"shreds":{"pieces":7},"diagonal":{"angle":-25}}} */
#define N 18
#define SH .05
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
float n2(vec2 p){return vnoise(p)*.66+vnoise(p*2.9+5.)*.34;}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),d=dirv(p_angle),n=vec2(-d.y,d.x);float ext=abs(n.x)*as.x+abs(n.y),np=float(p_pieces);vec4 o=getTo((uv-.5)*mix(.9,1.,1.-pow(1.-t,3.))+.5);o=seen(o,t,getFrom(uv).a);o.rgb*=mix(.55,1.,smoothstep(.1,.7,t));
  for(int i=0;i<p_pieces;i++){float s=mod(float(i),2.)<.5?1.:-1.,e=pow(sat(t*(1.15)-.15*hash21(vec2(i,seed))),2.4)*1.5;vec2 p=(uv-.5)*as-s*d*e*(abs(d.x)*as.x+abs(d.y));p=rot(s*e*.12)*p;
    float x=dot(p,n)/ext+.5,y=dot(p,d)*5.,rg=.05*p_roughness+.004;if((i>0&&x<float(i)/np-rg)||(i<p_pieces-1&&x>float(i+1)/np+rg))continue;float w0=(n2(vec2(y,float(i)*7.+seed))-.5)*.09*p_roughness,w1=(n2(vec2(y,float(i+1)*7.+seed))-.5)*.09*p_roughness;
    float lo=i==0?1.:(x-float(i)/np-w0)*ext*res.y,hi=i==p_pieces-1?1.:(float(i+1)/np+w1-x)*ext*res.y;vec2 u=p/as+.5;float m=sat(lo+.5)*sat(hi+.5)*inbox(u,1./res);
    float L=dot(p,d)/(abs(d.x)*as.x+abs(d.y))+.5,open=smoothstep(0.,.15,t*5.5-L),pe=p_edge*open*(.35+1.3*n2(vec2(y*2.1,float(i)*3.+.5)));float paper=1.-sat((i==p_pieces-1?1e3:hi)-pe+.5);if(pe<=0.)paper=0.;vec4 A=getFrom(u);A=mix(A,vec4(vec3(.95,.94,.91)*(.9+.1*vnoise(p*60.)),1)*A.a,paper*open);o=over(A*m,o);}
  return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"corner_slide","name":"Corner Slide","category":"slide","desc":"Quarters of the old shot fly out to the four corners","tags":"quarters four corners split open quad","params":{"stagger":{"type":"float","default":0.25,"min":0,"max":0.8},"spin":{"type":"float","default":0.15,"min":-1,"max":1,"desc":"Turn of the pieces as they leave"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"together":{"stagger":0,"spin":0},"spinning":{"spin":0.7},"one_by_one":{"stagger":0.7}}} */
#define N 24
#define SH .06
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1);vec4 o=getTo((uv-.5)*mix(.86,1.,1.-pow(1.-t,3.))+.5);o=seen(o,t,getFrom(uv).a);o.rgb*=mix(.5,1.,smoothstep(0.,.7,t));
  for(int i=0;i<4;i++){vec2 c=vec2(i%2,i/2)*2.-1.;float e=sat(t*(1.+p_stagger)-p_stagger*float(i==0?0:i==1?1:i==3?2:3)/3.);e=e*e*e;vec2 p=(uv-.5)*as-c*as*.25;p-=c*as*e*.85;p=rot(-c.x*c.y*p_spin*e*1.5)*p;p+=c*as*.25;vec2 u=p/as+.5,h=u*2.-step(0.,c);o=over(getFrom(u)*inbox(h,2./res),o);}
  return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
