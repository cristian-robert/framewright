/*! {"id":"smooth_zoom_in","name":"Smooth Zoom In","category":"zoom","desc":"The seamless zoom: both shots share one accelerating push-in with radial motion blur and mirrored edges","tags":"seamless zoom punch in cross zoom premium smooth","params":{"zoom":{"type":"float","default":4,"min":1.3,"max":12},"center":{"type":"vec2","default":[0.5,0.5]},"blur":{"type":"float","default":1,"min":0,"max":2},"overshoot":{"type":"float","default":0.4,"min":0,"max":2},"fringe":{"type":"float","default":0.3,"min":0,"max":1,"desc":"Colour fringing at the edges while it moves"}},"dur":0.5,"presets":{"soft":{"zoom":2.2,"overshoot":0},"standard":{"zoom":4},"hard":{"zoom":8,"blur":1.4,"overshoot":1,"fringe":0.6}}} */
#define N 40
#define SH .1
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 cam(vec2 uv,float t,float c){vec2 v=uv-p_center;float e=whip(t,p_overshoot),k=log(p_zoom);v*=1.+c*p_fringe*.05*sin(PI*t)*sin(PI*t);return mix(getFromM(p_center+v*exp(-e*k)),getToM(p_center+v*exp((1.-e)*k)),smoothstep(.47,.53,t));}
vec4 at(vec2 uv,float t){vec4 g=cam(uv,t,0.);if(p_fringe>0.){g.r=cam(uv,t,1.).r;g.b=cam(uv,t,-1.).b;}return g;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"smooth_zoom_out","name":"Smooth Zoom Out","category":"zoom","desc":"The seamless zoom in reverse: one fast pull-back carries both shots, with radial motion blur and mirrored edges","tags":"seamless zoom pull back cross zoom premium smooth","params":{"zoom":{"type":"float","default":4,"min":1.3,"max":12},"center":{"type":"vec2","default":[0.5,0.5]},"blur":{"type":"float","default":1,"min":0,"max":2},"overshoot":{"type":"float","default":0.4,"min":0,"max":2},"fringe":{"type":"float","default":0.3,"min":0,"max":1,"desc":"Colour fringing at the edges while it moves"}},"dur":0.5,"presets":{"soft":{"zoom":2.2,"overshoot":0},"standard":{"zoom":4},"hard":{"zoom":8,"blur":1.4,"overshoot":1,"fringe":0.6}}} */
#define N 40
#define SH .1
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 cam(vec2 uv,float t,float c){vec2 v=uv-p_center;float e=whip(t,p_overshoot),k=log(p_zoom);v*=1.+c*p_fringe*.05*sin(PI*t)*sin(PI*t);return mix(getFromM(p_center+v*exp(e*k)),getToM(p_center+v*exp((e-1.)*k)),smoothstep(.47,.53,t));}
vec4 at(vec2 uv,float t){vec4 g=cam(uv,t,0.);if(p_fringe>0.){g.r=cam(uv,t,1.).r;g.b=cam(uv,t,-1.).b;}return g;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"crash_zoom","name":"Crash Zoom","category":"zoom","desc":"A 70s snap zoom slams into the old shot and the new one hits with a shudder","tags":"snap zoom kung fu impact slam fast tarantino","params":{"zoom":{"type":"float","default":7,"min":2,"max":20},"center":{"type":"vec2","default":[0.5,0.5]},"impact":{"type":"float","default":1,"min":0,"max":3,"desc":"Shudder after the hit"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.6,"presets":{"soft":{"zoom":3.5,"impact":0.3},"slam":{"zoom":12,"impact":2}}} */
#define N 40
#define SH .07
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 at(vec2 uv,float t){float c=.45;vec2 v=uv-p_center;if(t<c){float q=t/c;return getFromM(p_center+v*exp(-log(p_zoom)*q*q*q*q));}
  float q=(t-c)/(1.-c),d=exp(-5.5*q)*(1.-q*q*q);float z=1.+.45*d*cos(q*22.)*sat(q*30.)*p_impact*.5+.9*exp(-16.*q)*(1.-q);vec2 sh=vec2(sin(q*61.),cos(q*47.))*d*.022*p_impact;return getToM(.5+rot(sin(q*39.)*d*.03*p_impact)*((uv-.5)*vec2(ratio,1))/vec2(ratio,1)/z+sh);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"zoom_through","name":"Zoom Through","category":"zoom","desc":"The camera flies through the old shot, which melts open from the middle, into the new one behind it","tags":"fly through dive pass through depth portal","params":{"zoom":{"type":"float","default":5,"min":1.5,"max":14},"center":{"type":"vec2","default":[0.5,0.5]},"feather":{"type":"float","default":0.5,"min":0.02,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"soft":{"feather":0.9,"zoom":3},"fast":{"zoom":10},"portal":{"feather":0.06}}} */
#define N 36
#define SH .07
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=pow(t,2.2);vec2 v=uv-p_center;float za=exp(log(p_zoom)*e),b=1.-pow(1.-t,3.),zb=mix(.45,1.,b);vec4 B=seen(getToM(p_center+v/zb),t,getFrom(uv).a);B.rgb*=mix(.35,1.,smoothstep(.1,.8,t));
  vec2 q=v/za*vec2(ratio,1);float r=length(q)*2.,R=mix(-p_feather,1.3,smoothstep(.08,.95,t));float m=smoothstep(R-.002,R+p_feather+.002,r);m*=1.-smoothstep(.8,.98,t);return over(getFrom(p_center+v/za)*m,B);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"pull_in","name":"Pull In","category":"zoom","desc":"Quick suck-in: the old shot rushes at you, the new one eases back from close up","tags":"punch in zoom blur capcut pull in","params":{"zoom":{"type":"float","default":2.4,"min":1.1,"max":8},"center":{"type":"vec2","default":[0.5,0.5]},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.47,"presets":{"gentle":{"zoom":1.5},"strong":{"zoom":5}}} */
#define N 40
#define SH .13
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 at(vec2 uv,float t){vec2 v=uv-p_center;float k=log(p_zoom),a=min(t*2.,1.),b=max(2.-2.*t,0.);return mix(getFromM(p_center+v*exp(-k*a*a*a)),getToM(p_center+v*exp(-k*(1.6*b*b*b*b-.6*b*b*b))),smoothstep(.44,.56,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"pull_out","name":"Pull Out","category":"zoom","desc":"Quick pull-back: the old shot falls away into a mirrored field and the new one grows out of it","tags":"zoom out blur capcut pull out","params":{"zoom":{"type":"float","default":2.4,"min":1.1,"max":8},"center":{"type":"vec2","default":[0.5,0.5]},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.47,"presets":{"gentle":{"zoom":1.5},"strong":{"zoom":5}}} */
#define N 40
#define SH .13
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 at(vec2 uv,float t){vec2 v=uv-p_center;float k=log(p_zoom),a=min(t*2.,1.),b=max(2.-2.*t,0.);return mix(getFromM(p_center+v*exp(k*a*a*a)),getToM(p_center+v*exp(k*(1.6*b*b*b*b-.6*b*b*b))),smoothstep(.44,.56,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"warp_zoom","name":"Warp Zoom","category":"zoom","desc":"Zoom through a bulging fisheye lens with colour split at the edges","tags":"fisheye lens bulge distortion lens zoom warp speed","params":{"zoom":{"type":"float","default":3,"min":1.2,"max":10},"bulge":{"type":"float","default":1,"min":-1.5,"max":2.5,"desc":"Positive = fisheye, negative = pinch"},"fringe":{"type":"float","default":0.6,"min":0,"max":2},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.6,"presets":{"fisheye":{"bulge":1.6},"pinch":{"bulge":-1},"trippy":{"bulge":2.4,"fringe":1.8,"zoom":5}}} */
#define N 32
#define SH .09
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 cam(vec2 uv,float t,float c){vec2 as=vec2(ratio,1),v=(uv-.5)*as;float b=sin(PI*t);b*=b;float r=dot(v,v)/(.25+.25*ratio*ratio),k=p_bulge*b*(1.+c*.05*p_fringe);v*=k>=0.?(1.+1.5*k*r)/(1.+.7*k):1./(1.-1.6*k*r);v*=1.+c*.03*p_fringe*b;v/=as;
  float e=whip(t,.3),z=log(p_zoom);return mix(getFromM(.5+v*exp(-e*z)),getToM(.5+v*exp((1.-e)*z)),smoothstep(.46,.54,t));}
vec4 at(vec2 uv,float t){vec4 g=cam(uv,t,0.);if(p_fringe>0.){g.r=cam(uv,t,1.).r;g.b=cam(uv,t,-1.).b;}return g;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"vertigo","name":"Vertigo","category":"zoom","desc":"Dolly zoom: the subject holds its size while the world behind it stretches away, then settles as the new shot","tags":"dolly zoom hitchcock zolly trombone jaws","params":{"strength":{"type":"float","default":1,"min":0.2,"max":2.5},"center":{"type":"vec2","default":[0.5,0.5]},"hold":{"type":"float","default":0.3,"min":0.05,"max":0.8,"desc":"Size of the area that stays put"},"blur":{"type":"float","default":0.8,"min":0,"max":2}},"dur":1.2,"presets":{"subtle":{"strength":0.5},"dizzy":{"strength":2,"hold":0.18}}} */
#define N 20
#define SH .06
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-p_center)*as;float r=length(v),w=smoothstep(p_hold*.4,p_hold*.4+.75,r),b=eio(t);float ka=exp(-1.5*p_strength*b*w),kb=exp(1.5*p_strength*(1.-b)*w*.8);
  return mix(getFromM(p_center+v*ka/as),getToM(p_center+v*kb/as),smoothstep(.38,.62,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"snap_zoom","name":"Snap Zoom","category":"zoom","desc":"Hard punch-ins on the beat, a cut at the tightest point, then the new shot steps back out","tags":"beat step zoom punch in jump cut music rhythm","params":{"zoom":{"type":"float","default":1.5,"min":1.1,"max":3,"desc":"Zoom of each step"},"steps":{"type":"int","default":2,"min":1,"max":5,"desc":"Steps on each side of the cut"},"center":{"type":"vec2","default":[0.5,0.5]},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"double":{"steps":2},"single":{"steps":1,"zoom":2},"stutter":{"steps":4,"zoom":1.25}}} */
#define N 28
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float st(float x,float n){x*=n;float i=floor(x),f=x-i;f=1.-pow(1.-sat(f/.55),4.);return i+f;}
vec4 at(vec2 uv,float t){vec2 v=uv-p_center;float n=float(p_steps),k=log(p_zoom);if(t<.5){float s=st(t*2.*.999,n);return getFromM(p_center+v*exp(-k*s*step(1e-6,t)));}float s=st(t*2.-1.,n);return getToM(p_center+v*exp(-k*(n-s)*(1.-step(1.,t))));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"inhale","name":"Inhale","category":"zoom","desc":"The old shot is sucked into a point with a twist, then the new one is blown back out","tags":"suck vacuum shrink breath swirl genie inhale","params":{"center":{"type":"vec2","default":[0.5,0.5]},"twist":{"type":"float","default":0.6,"min":-3,"max":3},"background":{"type":"color","default":"#00000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"straight":{"twist":0},"whirl":{"twist":2},"corner":{"center":[0.92,0.9]}}} */
#define N 28
#define SH .07
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-p_center)*as;bool A=t<.5;float q=A?2.*t:2.-2.*t;float e=A?q*q*q:q*q*(2.2*q-1.2),r=length(v)+1e-5,R=length(max(p_center,1.-p_center)*as);
  float s=1./max(1.-e,.012),g=max(pow(r/R,-.75*max(e,0.)),.02);vec2 p=rot(p_twist*e*2.5*(1.-sat(r/R)*.6))*v*s*g;vec2 u=p/as+p_center,w=vec2(s*g*1.5)/res;float m=e<=0.?1.:inbox(u,w);vec4 c=A?getFrom(u):getToM(u);if(!A&&e<0.)m=1.;c.rgb*=1.-.35*sat(e);return over(c*m,pre(p_background));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"bump","name":"Beat Bump","category":"zoom","desc":"A quick swell and a cut that rebounds, made to sit on a drum hit","tags":"beat pulse kick bass thump music pop bump","params":{"amount":{"type":"float","default":0.3,"min":0.05,"max":1},"flash":{"type":"float","default":0.25,"min":0,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.45,"presets":{"soft":{"amount":0.15,"flash":0},"hard":{"amount":0.6,"flash":0.5}}} */
#define N 24
#define SH .09
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 at(vec2 uv,float t){float c=.4;vec2 v=uv-.5;vec4 o;float f;if(t<c){float q=t/c;o=getFromM(.5+v/(1.+p_amount*q*q*q));f=pow(q,6.);}else{float q=(t-c)/(1.-c),d=exp(-5.*q)*(1.-q*q*q*q);o=getToM(.5+v/(1.+p_amount*1.2*d*cos(q*13.)));f=exp(-9.*q)*(1.-q);}o.rgb+=o.rgb*f*p_flash*1.6+f*p_flash*.25*o.a;return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"zoom_shake","name":"Zoom Shake","category":"zoom","desc":"Zoom that rattles on the way in and out","tags":"shaky zoom rattle vibration energetic","params":{"zoom":{"type":"float","default":2.6,"min":1.1,"max":8},"shake":{"type":"float","default":1,"min":0,"max":3},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.9,"presets":{"light":{"zoom":1.7,"shake":0.5},"wild":{"zoom":4,"shake":2.2}}} */
#define N 28
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1);float b=sin(PI*t),k=log(p_zoom),e=whip(t,.5),n=t*11.;b*=b;vec2 o=(vec2(vnoise(vec2(n,seed)),vnoise(vec2(n,seed+9.)))-.5)*.16*b*p_shake;vec2 v=rot((vnoise(vec2(n*1.2,seed+4.))-.5)*.35*b*p_shake)*((uv-.5)*as)/as+o;
  return mix(getFromM(.5+v*exp(-e*k)),getToM(.5+v*exp((1.-e)*k)),smoothstep(.46,.54,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
