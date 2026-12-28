/*! {"id":"cube","name":"Cube Spin","category":"3d","desc":"Both shots are faces of a cube that turns a quarter, with light falling off the turning faces","tags":"cube rotate 3d box spin block cubic flip","params":{"direction":{"type":"enum","options":["left","right","up","down"],"default":"left"},"pull_back":{"type":"float","default":0.35,"min":0,"max":2,"desc":"How far the camera steps back mid-turn"},"perspective":{"type":"float","default":1,"min":0.2,"max":3},"shade":{"type":"float","default":0.6,"min":0,"max":1},"background":{"type":"color","default":"#00000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.9,"presets":{"left":{"direction":"left"},"right":{"direction":"right"},"up":{"direction":"up"},"down":{"direction":"down"},"far":{"pull_back":1.2},"flat_light":{"shade":0.1}}} */
#define N 20
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=eio(t),s=p_direction%2==0?1.:-1.;bool v=p_direction>1;float w=(v?1.:ratio)*.5,f=1.9/p_perspective;vec3 C=vec3(0,0,w+p_pull_back*sin(PI*t)*1.2);vec2 h=vec2(ratio,1)*.5;vec4 o=pre(p_background);float zb=1e9;vec4 best=vec4(0);
  for(int i=0;i<2;i++){float a=(i==0?-e:1.-e)*PI*.5*s;mat3 R=v?rx(-a):ry(-a);float z,sd;vec2 u;float m=hit(uv,f,R,C+R*vec3(0,0,-w),h,z,u,sd);vec3 nrm=R*vec3(0,0,-1);if(m>0.&&sd>0.){vec4 c=i==0?getFrom(u):getTo(u);float l=mix(1.,.12+.88*max(-nrm.z,0.)+.12*max(-nrm.y,0.),p_shade);c.rgb*=l;c*=m;best=i==0?c:over(c,best);}}
  return over(best,o);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"box_inside","name":"Inside the Box","category":"3d","desc":"The camera stands in a room whose walls are the two shots and turns from one to the other","tags":"cube inside room rotate walls box pan 3d","params":{"direction":{"type":"enum","options":["left","right","up","down"],"default":"left"},"perspective":{"type":"float","default":1,"min":0.4,"max":2},"shade":{"type":"float","default":0.5,"min":0,"max":1},"background":{"type":"color","default":"#000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.9,"presets":{"left":{"direction":"left"},"right":{"direction":"right"},"up":{"direction":"up"},"down":{"direction":"down"}}} */
#define N 24
#define SH .055
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=eio(t),s=p_direction%2==0?-1.:1.;bool v=p_direction>1;float w=(v?1.:ratio)*.5,f=max(w*1.02,1.)/p_perspective*1.05;vec3 C=vec3(0,0,-w);vec2 h=vec2(ratio,1)*.5;vec4 best=vec4(0);
  for(int i=0;i<2;i++){float a=(i==0?-e:1.-e)*PI*.5*s;mat3 R=v?rx(a):ry(a);float z,sd;vec2 u;float m=hit(uv,f,R,C+R*vec3(0,0,w),h,z,u,sd);if(m>0.&&sd>0.){vec4 c=i==0?getFrom(u):getTo(u);c.rgb*=mix(1.,.25+.75*max((R*vec3(0,0,1)).z,0.),p_shade);best=over(c*m,best);}}
  return over(best,pre(vec4(p_background.rgb,p_background.a*smoothstep(0.,.02,t)*smoothstep(1.,.98,t))));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"flip","name":"Flip","category":"3d","desc":"The picture is a card: it turns over and the new shot is on the back","tags":"card turn over spinback flip 3d rotate back side","params":{"axis":{"type":"enum","options":["vertical","horizontal","diagonal"],"default":"vertical"},"turns":{"type":"int","default":0,"min":0,"max":4,"desc":"Extra full turns"},"reverse":{"type":"bool","default":false},"pull_back":{"type":"float","default":0.35,"min":0,"max":2},"overshoot":{"type":"float","default":0.5,"min":0,"max":2},"background":{"type":"color","default":"#00000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"sideways":{"axis":"vertical"},"over":{"axis":"horizontal"},"diagonal":{"axis":"diagonal"},"spinback":{"turns":1},"wild":{"turns":3,"pull_back":0.8}}} */
float sq(float x){return x*x;}
#define N 24
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=mix(whip(t,p_overshoot),smoothstep(0.,1.,t),.25),a=e*PI*(1.+2.*float(p_turns))*(p_reverse==1?-1.:1.);float tl=.32*sin(PI*sat(t));mat3 R=p_axis==0?ry(a):p_axis==1?rx(a):rz(tl)*ry(a)*rz(-tl);float z,sd;vec2 u;float m=hit(uv,2.2,R,vec3(0,0,p_pull_back*1.5*sin(PI*t)),vec2(ratio,1)*.5,z,u,sd);if(m<=0.)return pre(p_background);
  vec4 c;if(sd>0.)c=getFrom(u);else{vec2 q=u;if(p_axis==1)q.y=1.-q.y;else q.x=1.-q.x;c=getTo(q);}
  float n=abs(R[2].z);c.rgb*=mix(1.,.35+.65*n,smoothstep(0.,.1,t)*smoothstep(1.,.9,t));c.rgb+=c.a*.22*sq(sat(1.-abs(n-.55)*3.));return over(c*m,pre(p_background));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"door","name":"Double Doors","category":"3d","desc":"The old shot swings open like a pair of doors and the camera steps through to the new one","tags":"doorway doors open gate saloon enter 3d","params":{"vertical":{"type":"bool","default":false,"desc":"Open up and down instead of sideways"},"single":{"type":"bool","default":false,"desc":"One door instead of two"},"depth":{"type":"float","default":0.8,"min":0,"max":3,"desc":"How far back the new shot starts"},"shade":{"type":"float","default":0.6,"min":0,"max":1},"background":{"type":"color","default":"#000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.0,"presets":{"double":{"single":false},"single":{"single":true},"hatch":{"vertical":true}}} */
#define N 18
#define SH .045
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=mix(t*t,smoothstep(0.,1.,t),.6),f=1.7;vec2 H=vec2(ratio,1)*.5;bool v=p_vertical==1;float z,sd;vec2 u;float dp=p_depth*pow(1.-smoothstep(0.,1.,t),1.3);vec4 o=pre(vec4(p_background.rgb,p_background.a*smoothstep(1.,.97,t)));float m=hit(uv,f,mat3(1),vec3(0,0,dp),H,z,u,sd);vec4 B=getTo(u)*m;B.rgb*=mix(1.-.75*p_shade,1.,smoothstep(0.,.75,t));o=seen(over(B,o),t,getFrom(uv).a);
  int n=p_single==1?1:2;for(int i=0;i<n;i++){float s=i==0?-1.:1.,a=e*1.72;vec2 h=H;vec3 hinge,off;mat3 R;if(v){if(n==2)h.y*=.5;hinge=vec3(0,s*H.y,0);R=rx(s*a);off=R*vec3(0,-s*h.y,0);}else{if(n==2)h.x*=.5;hinge=vec3(s*H.x,0,0);R=ry(-s*a);off=R*vec3(-s*h.x,0,0);}
    m=hit(uv,f,R,hinge+off,h,z,u,sd);if(m>0.){vec2 q=u;if(n==2){if(v)q.y=q.y*.5+(i==1?.5:0.);else q.x=q.x*.5+(i==1?.5:0.);}vec4 c=getFrom(q);if(sd<0.)c.rgb*=.12;c.rgb*=mix(1.,.2+.8*abs(R[2].z),p_shade*smoothstep(0.,.1,t));o=over(c*m*(1.-smoothstep(.9,1.,t)),o);}}
  return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"page_curl","name":"Page Curl","category":"3d","desc":"The old shot is a sheet of paper that rolls up from a corner, with a lit back and a real shadow","tags":"page peel curl turn corner paper flip page turning bottom left","params":{"angle":{"type":"angle","default":215,"desc":"Direction the paper is pulled: 215 from the lower right corner"},"radius":{"type":"float","default":170,"min":20,"max":500,"unit":"px"},"back":{"type":"color","default":"#F3F1EC","desc":"Back of the page"},"show_through":{"type":"float","default":0.18,"min":0,"max":1,"desc":"How much of the picture shows on the back"},"shadow":{"type":"float","default":0.6,"min":0,"max":1}},"dur":1.1,"presets":{"lower_right":{"angle":215},"lower_left":{"angle":325},"upper_right":{"angle":145},"sideways":{"angle":180},"tight":{"radius":50},"foil":{"back":"#C9CDD6","show_through":0}}} */
float sq(float x){return x*x;}
vec2 dirv(float deg){float a=radians(deg);return vec2(cos(a),sin(a));}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 transition(vec2 uv){vec2 d=dirv(p_angle),p=(uv-.5)*res;float r=p_radius,h=dot(abs(d),res)*.5,e=mix(progress,eio(progress),.4),L=mix(-h-1.,h+r+2.,e),x=dot(p,d);
  // the fold line sits at x=L in the pull direction; paper with x<L has been lifted
  float a=L-x;vec4 o; // a>0: outside the flat page
  vec4 B=getTo(uv);float g=smoothstep(0.,.03,progress)*smoothstep(1.,.97,progress);if(a>0.){float sh=a<r?0.:exp(-(a-r)/(r*.9));B.rgb*=1.-p_shadow*.7*(a<r?.85:sh)*g;}
  o=a>0.?B:getFrom(uv);
  if(a>0.&&a<=r){float th=asin(sat(a/r));float s1=r*th;vec2 q=(p+d*(a-s1))/res+.5;vec2 m=sat(min(q,1.-q)*res+.5);vec4 c=getFrom(q);c.rgb*=1.-.45*g*sq(sat(a/r));o=over(c*m.x*m.y,o);}
  // back of the page: over the roll and then flat on top, travelling with the pull
  float s2=a>0.?r*(PI-asin(sat(a/r))):r*PI-a;if(a<=r){vec2 q=(p+d*(a-s2))/res+.5;vec2 m=sat(min(q,1.-q)*res+.5);float k=m.x*m.y;
    if(a<0.){vec2 qs=(p+d*(a-s2)-d*r*.35+vec2(0,-r*.12))/res+.5;vec2 e2=max(max(-qs,qs-1.),0.)*res;float sh=exp(-length(e2)/(r*.35));o.rgb*=1.-p_shadow*.6*sh*(1.-k)*g;}
    vec4 c=getFrom(q);vec3 bk=mix(p_back.rgb,c.rgb,p_show_through);float n=a>0.?sqrt(1.-sq(sat(a/r))):1.;float lit=.62+.42*n+.16*exp(-sq((a/r+.02)*3.2-.9))-.12*exp(-max(-a,0.)/(r*.5));c=vec4(bk*lit*c.a,c.a);o=over(c*k*g,o);}
  return progress<=0.?getFrom(uv):progress>=1.?getTo(uv):o;}
/*! {"id":"page_turn","name":"Page Turn","category":"3d","desc":"Like a magazine: the right half lifts, bends over the spine and lands as the left half of the new spread","tags":"book magazine leaf turn spread flip page paper flip","params":{"reverse":{"type":"bool","default":false,"desc":"Turn from left to right"},"bend":{"type":"float","default":0.7,"min":0,"max":1.5},"shadow":{"type":"float","default":0.6,"min":0,"max":1}},"dur":1.1,"presets":{"forward":{"reverse":false},"back":{"reverse":true},"stiff":{"bend":0}}} */
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 transition(vec2 uv){float t=progress,e=mix(t,smoothstep(0.,1.,t),.8);if(t<=0.)return getFrom(uv);if(t>=1.)return getTo(uv);vec2 q=uv;bool rv=p_reverse==1;if(rv)q.x=1.-q.x;float x=(q.x-.5)*ratio,y=q.y-.5,W=.5*ratio,f=1.9;vec4 A=getFrom(uv),B=getTo(uv),o=q.x<.5?seen(A,1.-t,B.a):seen(B,t,A.a);
  float a=e*PI,sd=sin(a);o.rgb*=1.-p_shadow*(q.x<.5?.55*smoothstep(.5,1.,e)*(1.-smoothstep(.93,1.,e))*smoothstep(-W*1.1,0.,x):.6*(1.-smoothstep(0.,.5,e))*smoothstep(0.,.05,t)*(1.-.5*x/W));
  // the leaf is a curve from the spine; find where the view ray meets it
  float best=1e9;vec4 leaf=vec4(0);const int S=40;vec2 P0=vec2(0),pq=vec2(0);float s0=0.;for(int i=1;i<=S;i++){float s=float(i)/float(S);float an=a-p_bend*sd*1.1*(s-.35)*cos(a*.5+.3);vec2 P1=P0+vec2(cos(an),-sin(an))*W/float(S);
    float X0=P0.x*f/(f+P0.y),X1=P1.x*f/(f+P1.y);if((x-X0)*(x-X1)<=0.&&abs(X1-X0)>1e-6){float k=(x-X0)/(X1-X0);vec2 P=mix(P0,P1,k);float z=P.y;if(z<best){best=z;float ss=mix(s0,s,k),yy=y*(f+z)/f+.5;bool back=X1<X0;vec2 u=back?vec2(.5-ss*.5,yy):vec2(.5+ss*.5,yy);if(rv)u.x=1.-u.x;float m=sat(min(yy,1.-yy)*res.y+.5);vec4 c=back?getTo(u):getFrom(u);float n=abs(cos(an));c.rgb*=mix(1.,.45+.55*n+.18*sin(an)*(back?.4:1.),smoothstep(0.,.08,t)*smoothstep(1.,.92,t));leaf=c*m;}}
    P0=P1;s0=s;}
  return over(leaf,o);}
/*! {"id":"fold","name":"Fold Over","category":"3d","desc":"One half of the card folds over the middle and shows the new shot on its back, crisp as a calendar board","tags":"calendar flip board split flap half fold over hinge","params":{"direction":{"type":"enum","options":["left","right","up","down"],"default":"down"},"shade":{"type":"float","default":0.7,"min":0,"max":1},"bounce":{"type":"float","default":0.35,"min":0,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"down":{"direction":"down"},"up":{"direction":"up"},"left":{"direction":"left"},"right":{"direction":"right"}}} */
#define N 18
#define SH .05
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){if(t>=1.)return getTo(uv);bool v=p_direction>1;float s=(p_direction==0||p_direction==2)?1.:-1.;float e=t*t*(3.-2.*t);e=mix(e,t*t,.4);float q=sat((t-.72)/.28),a=PI*min(e/.72,1.);if(t>.72)a=PI*(1.-p_bounce*.12*abs(sin(q*PI*2.))*(1.-q));
  float k=(v?uv.y-.5:uv.x-.5)*s;vec4 A0=getFrom(uv),B0=getTo(uv),o=k>0.?seen(B0,t,A0.a):seen(A0,1.-t,B0.a);float g=smoothstep(0.,.06,t)*smoothstep(1.,.95,t);o.rgb*=1.-p_shade*g*(k>0.?.55*(1.-smoothstep(0.,.55,a/PI)):.55*smoothstep(.5,.95,a/PI));
  vec2 H=vec2(ratio,1)*.5,h=v?H*vec2(1,.5):H*vec2(.5,1);mat3 R=v?rx(-s*a):ry(s*a);vec3 c=R*(v?vec3(0,s*h.y,0):vec3(s*h.x,0,0));float z,sd;vec2 u;float m=hit(uv,2.2,R,c,h,z,u,sd);if(m>0.){vec2 w=u;vec4 C;if(v){w.y=s>0.?.5+.5*u.y:.5*u.y;if(sd<0.){w.y=1.-w.y;C=getTo(w);}else C=getFrom(w);}else{w.x=s>0.?.5+.5*u.x:.5*u.x;if(sd<0.){w.x=1.-w.x;C=getTo(w);}else C=getFrom(w);}
    C.rgb*=mix(1.,.3+.7*abs(cos(a)),p_shade*g);o=over(C*m,o);}
  return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"accordion","name":"Accordion","category":"3d","desc":"The old shot folds up in lit pleats while the new one unfolds beside it","tags":"pleats folding fan concertina fold zigzag","params":{"pleats":{"type":"int","default":5,"min":1,"max":16},"direction":{"type":"enum","options":["left","right","up","down"],"default":"left"},"shade":{"type":"float","default":0.65,"min":0,"max":1},"depth":{"type":"float","default":0.5,"min":0,"max":1.5}},"dur":0.9,"presets":{"left":{"direction":"left"},"up":{"direction":"up"},"single_fold":{"pleats":1},"fine":{"pleats":12}}} */
float sq(float x){return x*x;}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 transition(vec2 uv){bool v=p_direction>1;vec2 q=v?uv.yx:uv;bool f=p_direction%2==1;if(f)q.x=1.-q.x;float e=eio(progress),b=1.-e;bool A=q.x<b;float w=A?b:e,x=A?q.x/max(b,1e-4):(q.x-b)/max(e,1e-4);float n=2.*float(p_pleats),k=min(floor(x*n),n-1.),u=x*n-k,sn=sqrt(max(1.-w*w,0.));float tri=mod(k,2.)<.5?u:1.-u;float z=sn*tri*p_depth*.5/float(p_pleats)*2.;float y=(q.y-.5)*(1.+z)+.5;
  vec2 s=vec2(x,y);float aay=sat(min(y,1.-y)*(v?res.x:res.y)/(1.+z)+.5);if(f)s.x=1.-s.x;if(v)s=s.yx;vec4 c=A?getFrom(s):getTo(s);float l=1.+p_shade*sn*(mod(k,2.)<.5?.12-.1*u:-.62+.12*u);l*=1.-p_shade*.35*sn*(A?1.:1.)*sq(tri);c.rgb*=l;return c*(sn<=0.?1.:aay);}
/*! {"id":"swap","name":"Swap Places","category":"3d","desc":"The two shots circle round each other in space and change places over a polished floor","tags":"exchange orbit switch shuffle around change places reflection","params":{"direction":{"type":"enum","options":["left","right"],"default":"right"},"depth":{"type":"float","default":1.4,"min":0.3,"max":4},"reflection":{"type":"float","default":0.3,"min":0,"max":1},"background":{"type":"color","default":"#000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.1,"presets":{"right":{"direction":"right"},"left":{"direction":"left"},"deep":{"depth":2.8},"plain":{"reflection":0}}} */
#define N 24
#define SH .05
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 side_(vec2 uv,int i,float e,float s,out float z){float a=(e+float(i))*PI,sd;vec2 u;float g=sin(e*PI);vec3 c=vec3(s*sin(a)*ratio*.62,0,p_depth*(1.-cos(a))*.5+g*.35);mat3 R=ry(-s*sin(a)*.45);float m=hit(uv,2.,R,c,vec2(ratio,1)*.5,z,u,sd);vec4 o=(i==0?getFrom(u):getTo(u))*m;
  if(p_reflection>0.){float z2;vec2 u2;float m2=hit(vec2(uv.x,uv.y),2.,R,c+vec3(0,1.02,0),vec2(ratio,1)*.5,z2,u2,sd);if(m2>0.){u2.y=1.-u2.y;vec4 r=(i==0?getFrom(u2):getTo(u2))*m2*p_reflection*pow(u2.y,2.2)*sat(g*4.);if(m<=0.)z=z2;o=over(o,r);}}
  o.rgb*=1.-.45*sat((c.z)/max(p_depth,.01))*sat(g*3.+step(.5,float(i==0?e:1.-e)));return o;}
vec4 at(vec2 uv,float t){float e=eio(t),s=p_direction==0?-1.:1.,za,zb;if(t<=0.)return getFrom(uv);if(t>=1.)return getTo(uv);vec4 a=side_(uv,0,e,s,za),b=side_(uv,1,e,s,zb);vec4 o=e<.5?over(a,b):over(b,a);float g=smoothstep(0.,.03,t)*smoothstep(1.,.97,t);return over(o,pre(vec4(p_background.rgb,p_background.a*g)));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"gallery","name":"Gallery Wall","category":"3d","desc":"Step back to a wall of framed pictures, stroll along it and step up to the new one","tags":"wall museum frames pan slideshow exhibition","params":{"steps":{"type":"int","default":2,"min":1,"max":7,"desc":"Pictures to walk past"},"tilt":{"type":"float","default":0.5,"min":-1.2,"max":1.2,"desc":"How much the camera looks along the wall"},"distance":{"type":"float","default":1.3,"min":0.2,"max":4},"wall":{"type":"color","default":"#1B1C20"},"frame":{"type":"color","default":"#F5F3EE"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.3,"presets":{"dark_wall":{"wall":"#1B1C20"},"white_wall":{"wall":"#E9E6E0","frame":"#16161A"},"next_door":{"steps":1},"long_walk":{"steps":5,"distance":2}}} */
#define N 18
#define SH .04
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){if(t<=0.)return getFrom(uv);if(t>=1.)return getTo(uv);float b=smoothstep(0.,.38,t)*smoothstep(1.,.62,t),e=eio(sat((t-.12)/.76)),gap=1.22*ratio,S=float(p_steps);mat3 R=ry(-p_tilt*b);vec3 c=R*vec3(0)+vec3(0,0,p_distance*1.3*b);float z,sd;vec2 u;float m=hit(uv,1.7,R,c,vec2(ratio,1)*.5,z,u,sd);vec3 eye=vec3(0,0,-1.7),d=vec3((uv-.5)*vec2(ratio,1),1.7);float k=dot(d,R[2]);if(k<=.02)return pre(p_wall);float tt=dot(c-eye,R[2])/k;vec2 q=((eye+d*tt-c)*R).xy;q.x+=e*S*gap;
  float i=clamp(floor(q.x/gap+.5),-3.,S+3.);vec2 l=vec2(q.x-i*gap,q.y),H=vec2(ratio,1)*.5;float px=tt/res.y/max(k/length(d),.2);float dd=sdBox(l,H,0.);vec3 w=p_wall.rgb*(1.05-.35*smoothstep(0.,1.4,length(l*vec2(.7,1.)-vec2(0,-.25))));w*=1.-.55*smoothstep(.12,-.02,sdBox(l-vec2(.02,.05),H+.035,0.));vec4 o=vec4(w,1);o=mix(o,vec4(p_frame.rgb*(.88+.12*smoothstep(-.5,.5,-l.y)),1),sat(.5-(dd-.035*b)/px));
  o=seen(seen(o,t,getFrom(uv).a),1.-t,getTo(uv).a);bool B=i==S||(i!=0.&&mod(i,2.)>.5);vec2 s=l/(2.*H)+.5;vec4 P=B?getTo(s):getFrom(s);o=mix(o,over(P,o),sat(.5-dd/px));float fog=smoothstep(2.,9.,tt*1.7);o.rgb=mix(o.rgb,p_wall.rgb*.6,fog*b);return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"carousel","name":"Carousel","category":"3d","desc":"Pictures stand in a ring that turns past the camera and stops on the new shot","tags":"ring merry go round rotate gallery waltzer panels","params":{"panels":{"type":"int","default":6,"min":3,"max":14},"steps":{"type":"int","default":3,"min":1,"max":13,"desc":"Panels that pass by (odd numbers end on the new shot naturally)"},"pull_back":{"type":"float","default":0.9,"min":0,"max":3},"background":{"type":"color","default":"#000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.3,"presets":{"one_step":{"steps":1},"spin":{"steps":7,"panels":8},"tight":{"panels":4}}} */
#define N 16
#define SH .04
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){if(t<=0.)return getFrom(uv);if(t>=1.)return getTo(uv);float n=float(p_panels),e=eio(t)*float(p_steps),b=smoothstep(0.,.35,t)*smoothstep(1.,.65,t),R0=ratio*.5/tan(PI/n)*1.04;vec3 C=vec3(0,0,R0+p_pull_back*b);vec4 front=vec4(0),back=vec4(0);float zf=1e9;
  for(int i=0;i<p_panels;i++){float k=float(i),a=(k-e)*TAU/n;mat3 R=ry(-a);float z,sd;vec2 u;vec3 c=C+R*vec3(0,0,-R0);if(c.z<-1.5)continue;float m=hit(uv,1.8,R,c,vec2(ratio,1)*.5,z,u,sd);if(m<=0.)continue;float turns=round((e-k)/n),kk=k+turns*n;bool B=kk>=float(p_steps)||(kk>0.&&mod(kk,2.)>.5);if(sd<0.)u.x=1.-u.x;vec4 P=B?getTo(u):getFrom(u);float dep=(c.z-C.z+R0)/(2.*R0);P.rgb*=mix(1.,.22,sat(dep*1.25))*(sd<0.?.55:1.);P*=m;if(sd>0.)front=over(front,P);else back=over(back,P);}
  return over(over(front,back),pre(vec4(p_background.rgb,p_background.a*smoothstep(0.,.03,t)*smoothstep(1.,.97,t))));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"card_stack","name":"Card Stack","category":"3d","desc":"The front card is dealt off the pile and tucked behind; the next one steps forward","tags":"cards pile shuffle deal deck stack swipe","params":{"direction":{"type":"enum","options":["right","left","up"],"default":"right"},"cards":{"type":"int","default":3,"min":2,"max":6},"round":{"type":"float","default":40,"min":0,"max":200,"unit":"px"},"background":{"type":"color","default":"#101114"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":1.0,"presets":{"right":{"direction":"right"},"left":{"direction":"left"},"up":{"direction":"up"},"square":{"round":0}}} */
#define N 16
#define SH .045
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 card(vec2 p,vec2 c,float a,float s,bool B,float r){vec2 q=rot(-a)*(p-c)/s,H=vec2(ratio,1)*.5;float d=sdBox(q,H,r)*s*res.y;vec4 o=vec4(0);float sh=exp(-max(sdBox(q-vec2(0,.03),H,r),0.)*14.)*.4*sat(r*40.);o=vec4(0,0,0,sh);vec2 u=q/vec2(ratio,1)+.5;vec4 P=B?getTo(u):getFrom(u);return over(P*sat(.5-d),o);}
vec4 at(vec2 uv,float t){if(t<=0.)return getFrom(uv);if(t>=1.)return getTo(uv);vec2 p=(uv-.5)*vec2(ratio,1);float g=smoothstep(0.,.22,t)*smoothstep(1.,.78,t),r=p_round/res.y*g,zm=1.-.26*g;float e=eio(sat((t-.1)/.8));vec2 dir=p_direction==0?vec2(1,0):p_direction==1?vec2(-1,0):vec2(0,-1);float out_=sin(PI*e),rk=dir.x==0.?.0:dir.x;
  vec2 ac=dir*out_*(dir.x==0.?1.02:ratio*.98)*.86;float n=float(p_cards)-1.;vec4 o=pre(vec4(p_background.rgb,p_background.a*smoothstep(0.,.2,t)*smoothstep(1.,.8,t)));bool behind=e>.5;float as=zm*mix(1.,1.-.07*n,smoothstep(.5,1.,e));vec4 A=card(p,ac+vec2(0,-.055*n*g*smoothstep(.5,1.,e)),rk*out_*.16,as,false,r);A=seen(A,1.-t,getTo(uv).a);if(behind)o=over(A,o);
  for(int i=p_cards-1;i>=1;i--){float k=float(i)-e;vec4 C=card(p,vec2(0,-.055*k*g),0.,zm*(1.-.07*k),i==1||i%2==1,r);C.rgb*=1.-.22*k*g;C=seen(C,t,getFrom(uv).a);o=over(C,o);}
  if(!behind)o=over(A,o);return o;}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"prism","name":"Billboard Prisms","category":"3d","desc":"The picture is a billboard of turning slats: each prism rolls to its next face in a wave","tags":"trivision billboard slats rotate louvre prism strips triangles","params":{"slats":{"type":"int","default":9,"min":2,"max":40},"vertical":{"type":"bool","default":true},"stagger":{"type":"float","default":0.45,"min":0,"max":0.85},"shade":{"type":"float","default":0.7,"min":0,"max":1},"reverse":{"type":"bool","default":false},"background":{"type":"color","default":"#050506"}},"dur":1.0,"presets":{"wave":{"stagger":0.45},"together":{"stagger":0},"rows":{"vertical":false},"fine":{"slats":26}}} */
float sq(float x){return x*x;}
float eio(float x){x=sat(x);return x*x*x*(x*(x*6.-15.)+10.);}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 transition(vec2 uv){bool v=p_vertical==1;vec2 q=v?uv:uv.yx;float n=float(p_slats),k=min(floor(q.x*n),n-1.),x=q.x*n-k-.5,o=n>1.?k/(n-1.):0.;float t=sat(progress*(1.+p_stagger/(1.-p_stagger))-o*p_stagger/(1.-p_stagger)),e=eio(t)*TAU/3.,s=p_reverse==1?-1.:1.,R=.5/tan(PI/3.);vec4 best=vec4(0);float zb=1e9;
  for(int i=0;i<2;i++){float a=(i==0?-e:TAU/3.-e)*s;vec2 nn=vec2(sin(a),-cos(a)),tt=vec2(cos(a),sin(a)),c=nn*R;if(nn.y>-1e-3)continue;float u=(x-c.x)/tt.x;if(abs(u)>.5+.002)continue;float z=c.y+tt.y*u;if(z<zb){zb=z;vec2 w=vec2((k+u+.5)/n,(q.y-.5)*(1.+(z+R)*.16/n*3.)+.5);if(!v)w=w.yx;vec4 P=i==0?getFrom(w):getTo(w);P.rgb*=mix(1.,.18+.82*pow(-nn.y,1.4),p_shade);P.rgb+=P.a*.16*p_shade*sq(sat(1.-abs(-nn.y-.8)*5.))*sin(PI*t);best=P;}}
  if(zb>1e8)best=pre(p_background);return best;}
/*! {"id":"tumble_away","name":"Tumble Away","category":"3d","desc":"The old shot is knocked backwards and tumbles off into the distance","tags":"fall tumble throw away spin drop cards fly out","params":{"spin":{"type":"float","default":1,"min":-3,"max":3},"direction":{"type":"vec2","default":[0.5,0.8],"desc":"Where it falls, in frame heights"},"shadow":{"type":"float","default":0.5,"min":0,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.9,"presets":{"fall":{"direction":[0.3,1.4]},"fly_off":{"direction":[1.6,-0.9],"spin":1.5},"straight_back":{"direction":[0,0],"spin":2}}} */
#define N 22
#define SH .04
// a clip that waits behind a see-through one fades in instead of popping up (a = alpha of the clip in front; no effect when it is solid)
vec4 seen(vec4 c,float t,float a){return c*mix(smoothstep(0.,.2,t),1.,a);}
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float e=pow(t,1.9);vec4 B=getTo((uv-.5)*mix(.92,1.,1.-pow(1.-t,3.))+.5);if(t<=0.)return getFrom(uv);mat3 R=rz(p_spin*e*1.6)*rx(-p_spin*e*4.2)*ry(p_spin*e*1.7);vec3 c=vec3(p_direction*e*vec2(3.,1.+2.5*e),e*7.);float z,sd;vec2 u;float m=hit(uv,1.8,R,c,vec2(ratio,1)*.5,z,u,sd);B.rgb*=1.-p_shadow*exp(-t*4.5)*(1.-t);B=seen(B,t,getFrom(uv).a);vec4 A=getFrom(u);A.rgb*=.4+.6*abs(R[2].z);if(sd<0.)A.rgb*=.5;return over(A*m*(1.-smoothstep(.8,1.,t)),B);}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"perspective_push","name":"Perspective Push","category":"3d","desc":"Both shots lie on one long wall seen at a slant; the camera races along it","tags":"3d slide perspective runway wall track roller","params":{"tilt":{"type":"float","default":0.75,"min":-1.2,"max":1.2,"desc":"Slant of the wall in radians"},"roll":{"type":"float","default":0.08,"min":-0.6,"max":0.6},"background":{"type":"color","default":"#000000"},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"left":{"tilt":0.75},"right":{"tilt":-0.75},"steep":{"tilt":1.1,"roll":0.2}}} */
#define N 28
#define SH .06
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
// A picture as a flat card in space. Units: frame heights, screen plane at z=0, y down, eye at (0,0,-f). R turns it, c is its centre.
// Returns premultiplied colour (0 when missed); z = distance along the ray, u = position on the picture, side = 1 front, -1 back.
mat3 rx(float a){float c=cos(a),s=sin(a);return mat3(1,0,0, 0,c,s, 0,-s,c);} mat3 ry(float a){float c=cos(a),s=sin(a);return mat3(c,0,-s, 0,1,0, s,0,c);} mat3 rz(float a){float c=cos(a),s=sin(a);return mat3(c,s,0, -s,c,0, 0,0,1);}
float hit(vec2 uv,float f,mat3 R,vec3 c,vec2 h,out float z,out vec2 u,out float side){
  vec3 e=vec3(0,0,-f),d=vec3((uv-.5)*vec2(ratio,1),f),n=R[2];float k=dot(d,n);side=sign(k);z=1e9;u=vec2(.5);if(abs(k)<1e-5)return 0.;
  float t=dot(c-e,n)/k;if(t<=.02)return 0.;vec3 q=(e+d*t-c)*R;u=q.xy/(2.*h)+.5;z=t;
  vec2 w=vec2(t/res.y)/(2.*h)/max(abs(k)/length(d),.15);vec2 m=sat(min(u,1.-u)/w+.5);return m.x*m.y;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 at(vec2 uv,float t){float b=pow(max(sin(PI*t),0.),1.4),e=whip(t,.3),z,sd,s=p_tilt<0.?-1.:1.;mat3 R=rz(p_roll*b)*ry(-p_tilt*b);vec4 o=vec4(0);vec2 u;for(int i=1;i>=0;i--){vec3 c=R*vec3(s*(float(i)-e)*ratio*1.03,0,0)+vec3(0,0,.35*b);float m=hit(uv,1.6,R,c,vec2(ratio,1)*.5,z,u,sd);if(m>0.&&sd>0.){vec4 P=i==0?getFrom(u):getTo(u);P.rgb*=1.-.35*b*sat((z-1.)*.8);o=over(P*m,o);}}
  return over(o,pre(vec4(p_background.rgb,p_background.a*smoothstep(0.,.03,t)*smoothstep(1.,.97,t))));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
/*! {"id":"cylinder","name":"3D Roll","category":"3d","desc":"The picture wraps round a drum that rolls the new shot into view","tags":"3d roll barrel drum cylinder rolling","params":{"direction":{"type":"enum","options":["up","down","left","right"],"default":"up"},"turns":{"type":"int","default":1,"min":1,"max":6},"bend":{"type":"float","default":1,"min":0.2,"max":1.4},"shade":{"type":"float","default":0.7,"min":0,"max":1},"blur":{"type":"float","default":1,"min":0,"max":2}},"dur":0.8,"presets":{"up":{"direction":"up"},"down":{"direction":"down"},"left":{"direction":"left"},"right":{"direction":"right"},"spinning":{"turns":3}}} */
float sq(float x){return x*x;}
#define N 40
#define SH .06
// average light, not code values (gamma 2 is close enough and cheap); alpha stays right
vec4 L(vec4 c){c.rgb*=abs(c.rgb)/max(c.a,1e-4);return c;} vec4 G(vec4 c){c.rgb=sign(c.rgb)*sqrt(abs(c.rgb)*max(c.a,1e-4));return c;}
float jit(){return fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))+float(frame%97)*.61803);}
// slow start, violent middle, lands with a little overshoot
float whip(float t,float o){float x=2.*t;if(x<1.)return .5*x*x*x*x;float q=2.-x,c=2.2*o;return .5+.5*(1.+c*q*q*q-(c+1.)*q*q*q*q);}
vec4 at(vec2 uv,float t){bool h=p_direction>1;float s=p_direction%2==0?1.:-1.,b=pow(max(sin(PI*t),0.),.8)*p_bend,e=whip(t,.3)*(2.*float(p_turns)-1.)*s;vec2 q=h?uv.yx:uv;float y=(q.y-.5)*2.,a=asin(clamp(y*sin(b*1.45),-1.,1.))/1.45;float yy=b<.01?y*.5:a/b*.5;float cz=cos(a*1.45);vec2 p=vec2((q.x-.5)*(1.+(1.-cz)*.55)+.5,yy+.5+e);float k=floor(p.y),n=abs(k);p.y-=k;bool B=n>=2.*float(p_turns)-1.||mod(n,2.)>.5;vec2 w=h?p.yx:p;float aa=sat(min(p.x,1.-p.x)*(h?res.y:res.x)+.5);vec4 c=B?getTo(w):getFrom(w);c.rgb*=mix(1.,pow(cz,1.6),p_shade)*(1.+.25*p_shade*b*exp(-sq((y+.35)*3.)));return c*mix(1.,aa,smoothstep(0.,.02,b));}
// real motion blur: the whole move is evaluated at N moments while the shutter is open
vec4 transition(vec2 uv){float p=progress,w=SH*p_blur*smoothstep(0.,.1,p)*smoothstep(1.,.9,p),j=jit();if(w<=0.)return at(uv,p);
  vec4 s=vec4(0);for(int i=0;i<N;i++)s+=L(at(uv,sat(p+w*((float(i)+j)/float(N)-.5))));return G(s/float(N));}
