/*! {"id":"camera_shake","name":"Camera Shake","category":"camera","desc":"The camera is knocked: the picture jolts, smears and settles on the new shot","tags":"impact hit rumble bump handheld shake shaky","params":{"strength":{"type":"float","default":1,"min":0.1,"max":4},"speed":{"type":"float","default":14,"min":3,"max":40,"desc":"Jolts over the whole transition"},"roll":{"type":"float","default":1,"min":0,"max":4,"desc":"Twist of the camera"},"fringe":{"type":"float","default":0.6,"min":0,"max":3},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.7,"presets":{"light":{"strength":0.5,"fringe":0.2},"impact":{"strength":1.6,"speed":18},"violent":{"strength":3,"roll":2,"fringe":1.5}}} */
#define N 24
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 cam(vec2 uv,float t,float c){vec2 as=vec2(ratio,1);float b=t<.45?pow(t/.45,3.):exp(-4.5*(t-.45)/.55)*(1.-pow((t-.45)/.55,4.)),n=t*p_speed;vec2 o=vec2(vnoise(vec2(n,seed+1.)),vnoise(vec2(n+3.,seed+5.)))-.5;float a=(vnoise(vec2(n*.8,seed+8.))-.5)*.32*p_roll*b*p_strength;
  vec2 v=rot(a)*((uv-.5)*as)/as/(1.+.16*b*p_strength)+o*.24*b*p_strength;v+=o*c*.02*p_fringe*b;return t<.45?getFromM(.5+v):getToM(.5+v);}
vec4 at(vec2 uv,float t){vec4 g=cam(uv,t,0.);if(p_fringe>0.){g.r=cam(uv,t,1.).r;g.b=cam(uv,t,-1.).b;}return g;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"jerky_camera","name":"Jerky Camera","category":"camera","desc":"Nervous reframing: the camera jumps between crops and lands in the new shot","tags":"handheld reframe documentary snap jumpy crop jerky","params":{"jumps":{"type":"int","default":3,"min":1,"max":8},"amount":{"type":"float","default":0.5,"min":0.1,"max":1.5},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.9,"presets":{"nervous":{"jumps":5},"calm":{"jumps":2,"amount":0.3}}} */
#define N 28
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec3 pose(float i,float n){if(i<=0.||i>=n)return vec3(0,0,1);vec2 h=hash22(vec2(i*7.3,seed))-.5;float z=1.+p_amount*(.35+.6*hash21(vec2(i,seed+3.)));return vec3(sign(h)*(.25+abs(h))*(1.-1./z),z);}
vec4 at(vec2 uv,float t){float n=float(p_jumps)*2.+1.,x=t*n,i=floor(x),f=pow(smoothstep(0.,1.,sat((x-i)/.5)),.7);if(t>=1.)return getTo(uv);vec3 a=pose(i,n),b=pose(i+1.,n),c=vec3(mix(a.xy,b.xy,f),exp(mix(log(a.z),log(b.z),f)));vec2 u=.5+c.xy+(uv-.5)/c.z;return mix(getFromM(u),getToM(u),smoothstep(.0,.35,x-floor(n*.5)));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"earthquake","name":"Earthquake","category":"camera","desc":"The ground heaves: rolling vertical shocks, doubled edges and falling light until the new shot stands still","tags":"quake rumble tremor vibration vertical shock","params":{"strength":{"type":"float","default":1,"min":0.1,"max":3},"darken":{"type":"float","default":0.35,"min":0,"max":1},"blur":{"type":"float","default":1.2,"min":0,"max":2}},"dur":1.2,"presets":{"tremor":{"strength":0.45,"darken":0.1},"big_one":{"strength":2.2,"darken":0.6}}} */
#define N 24
#define SH .035
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1);float b=pow(max(sin(PI*pow(t,.8)),0.),1.5)*p_strength,n=t*30.;vec2 v=(uv-.5)*as;v.y+=(vnoise(vec2(n,seed))-.5)*.26*b+sin(v.x*7.+t*40.)*.012*b;v.x+=(vnoise(vec2(n*.7,seed+4.))-.5)*.09*b;v=rot((vnoise(vec2(n*.35,seed+7.))-.5)*.22*b)*v/(1.+.18*b);
  vec4 c=mix(getFromM(.5+v/as),getToM(.5+v/as),smoothstep(.42,.58,t));c.rgb*=1.-p_darken*sat(b)*(.55+.45*vnoise(vec2(n*.9,2.)));return c;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"handheld_cut","name":"Handheld Swing","category":"camera","desc":"The operator lowers the camera and swings it up on the next scene","tags":"documentary drop down tilt operator vlog natural","params":{"amount":{"type":"float","default":1,"min":0.3,"max":2.5},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"vlog":{"amount":0.7},"drop":{"amount":1.8}}} */
#define N 48
#define SH .06
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-.5)*as;float e=whip(t,.8),b=sin(PI*t),A=e*p_amount*1.15,B=(1.-e)*p_amount*1.15;vec2 w=(vec2(vnoise(vec2(t*7.,seed)),vnoise(vec2(t*7.,seed+5.)))-.5)*.1*b*p_amount;
  vec2 a=rot(.35*A)*v+vec2(-.18*A,A)+w,c=rot(-.3*B)*v+vec2(.14*B,-B)+w;return mix(getFromM(.5+a/as),getToM(.5+c/as),smoothstep(.46,.54,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
