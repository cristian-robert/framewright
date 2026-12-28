/*! {"id":"smooth_spin","name":"Smooth Spin","category":"spin","desc":"One continuous camera spin carries both shots, with rotational motion blur and mirrored edges","tags":"seamless rotate spin roll camera cw ccw turn","params":{"turn":{"type":"float","default":90,"min":-720,"max":720,"unit":"deg","desc":"Total turn in degrees; negative = anticlockwise"},"zoom":{"type":"float","default":1.35,"min":1,"max":4,"desc":"Push-in while it spins, hides the corners"},"center":{"type":"vec2","default":[0.5,0.5]},"blur":{"type":"float","default":1,"min":0,"max":2},"overshoot":{"type":"float","default":0.5,"min":0,"max":2}},"dur":0.55,"presets":{"clockwise":{"turn":90},"anticlockwise":{"turn":-90},"half":{"turn":180},"full":{"turn":360,"blur":1.3},"tilt":{"turn":35,"zoom":1.2}}} */
float sq(float x){return x*x;}
#define N 48
#define SH .085
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-p_center)*as;float e=whip(t,p_overshoot),a=-radians(p_turn),z=exp(-log(p_zoom)*sq(max(sin(PI*t),0.)));return mix(getFromM(p_center+rot(a*e)*v*z/as),getToM(p_center+rot(a*(e-1.))*v*z/as),smoothstep(.47,.53,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"smooth_roll","name":"Smooth Roll","category":"spin","desc":"Barrel roll: the frame rolls over while it pulls back and pushes in again","tags":"barrel roll rotate zoom out seamless roll motion","params":{"turn":{"type":"float","default":180,"min":-720,"max":720,"unit":"deg"},"pull_back":{"type":"float","default":2,"min":1,"max":6},"bend":{"type":"float","default":0.5,"min":0,"max":2,"desc":"Lens bend at full speed"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.75,"presets":{"clockwise":{"turn":180},"anticlockwise":{"turn":-180},"full":{"turn":360},"flat":{"bend":0,"pull_back":1.4}}} */
#define N 44
#define SH .075
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-.5)*as;float b=sin(PI*t);b*=b;float e=whip(t,.35),a=-radians(p_turn),z=exp(log(p_pull_back)*b);v*=(1.+p_bend*b*dot(v,v)*2.)*z;return mix(getFromM(.5+rot(a*e)*v/as),getToM(.5+rot(a*(e-1.))*v/as),smoothstep(.46,.54,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"twist","name":"Twist","category":"spin","desc":"The middle turns further than the edges: the old shot winds up, the new one unwinds","tags":"swirl whirl whirlpool vortex wring cw swirl anti-cw","params":{"turn":{"type":"float","default":200,"min":-1080,"max":1080,"unit":"deg"},"center":{"type":"vec2","default":[0.5,0.5]},"radius":{"type":"float","default":0.9,"min":0.2,"max":2},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"clockwise":{"turn":200},"anticlockwise":{"turn":-200},"whirlpool":{"turn":720,"radius":1.1},"small":{"radius":0.45}}} */
#define N 32
#define SH .06
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-p_center)*as;float w=sat(1.-length(v)/p_radius),a=-radians(p_turn),q=min(2.*t,1.),r=max(2.-2.*t,0.);w=w*w*(3.-2.*w);return mix(getFromM(p_center+rot(a*w*q*q*q)*v/as),getToM(p_center+rot(-a*w*(1.35*r*r*r*r-.35*r*r*r))*v/as),smoothstep(.4,.6,t));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"whirl_in","name":"Whirl","category":"spin","desc":"The old shot spins away into the distance and the new one spins up out of it","tags":"spin newspaper headline rotate in out whirl batman","params":{"turns":{"type":"float","default":1,"min":-4,"max":4},"background":{"type":"color","default":"#00000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.9,"presets":{"one_turn":{"turns":1},"dizzy":{"turns":2.5},"reverse":{"turns":-1}}} */
#define N 32
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-.5)*as;bool A=t<.5;float q=A?2.*t:2.-2.*t,e=A?q*q*q:q*q*(1.9*q-.9),z=mix(1.,.02,e);vec2 u=rot(-TAU*p_turns*e*(A?1.:-1.))*v/z/as+.5;vec4 c=A?getFrom(u):getTo(u);c.rgb*=1.-.4*sat(e);return over(c*inbox(u,1./res/z),pre(p_background));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"swing","name":"Swing","category":"spin","desc":"The old shot swings off its corner like a sign that lost a nail; the new one is already there","tags":"pendulum hinge fall rotate corner drop swing","params":{"corner":{"type":"enum","options":["top_left","top_right","bottom_left","bottom_right"],"default":"top_left","desc":"The nail that holds"},"wobble":{"type":"float","default":0.7,"min":0,"max":1},"shadow":{"type":"float","default":0.6,"min":0,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.2,"presets":{"left":{"corner":"top_left"},"right":{"corner":"top_right"},"clean":{"wobble":0}}} */
#define N 24
#define SH .035
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),n=vec2(p_corner%2,p_corner/2),h=(n+(.5-n)*.08)*as;float s=n.x<.5?1.:-1.;s*=n.y<.5?1.:-1.;float w=sat(t/.95),b=mix(2.2,6.4,p_wobble),a=s*1.2*(1.-exp(-2.8*w)*(cos(w*b)+2.8/b*sin(w*b)))*(n.y<.5?1.:1.6),f=sat((t-.66)/.34);
  vec2 d=vec2(0,f*f*2.6);vec2 p=rot(-a)*(uv*as-h-d)+h;vec2 u=p/as;p=rot(-a)*(uv*as-h-d-vec2(.02,.035)*sat(w*5.))+h;vec2 us=p/as;vec4 B=seen(getTo(uv),t,getFrom(uv).a);vec2 o=max(max(-us,us-1.),0.)*as;B.rgb*=1.-p_shadow*.7*exp(-length(o)*22.)*sat(w*6.)*(1.-f);return over(getFrom(u)*inbox(u,1./res),B);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"rotate_snap","name":"Rotate and Snap","category":"spin","desc":"Both shots sit on the rim of a big wheel that turns one notch, overshoots and springs back","tags":"turn table rotate wheel snap turntable notch arc","params":{"direction":{"type":"enum","options":["clockwise","anticlockwise"],"default":"clockwise"},"background":{"type":"color","default":"#00000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"clockwise":{"direction":"clockwise"},"anticlockwise":{"direction":"anticlockwise"}}} */
#define N 32
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
// 1 inside the unit square, antialiased; w = uv per pixel
float inbox(vec2 u,vec2 w){vec2 d=sat(min(u,1.-u)/max(w,1e-6)+.5);return d.x*d.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){vec2 as=vec2(ratio,1),v=(uv-.5)*as;float s=p_direction==0?1.:-1.,e=whip(t,.9),R=1.25*ratio+.55,q=2.*atan(ratio*.5,R-.5);vec2 c=vec2(0,R);vec4 o=pre(p_background);
  vec2 a=(rot(-s*e*q)*(v-c)+c)/as+.5,b=(rot(s*(1.-e)*q)*(v-c)+c)/as+.5;o=over(getFrom(a)*inbox(a,1./res),o);return over(getTo(b)*inbox(b,1./res),o);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
