/*! {"id":"lens_correction","name":"Lens Correction","desc":"Straightens barrel or pincushion distortion, or adds it","tags":"barrel pincushion fisheye gopro action cam optics compensation k1 k2","params":{"k1":{"type":"float","default":0,"min":-1,"max":1,"desc":"Plus straightens barrel (wide lens), minus straightens pincushion (tele lens)"},"k2":{"type":"float","default":0,"min":-1,"max":1,"desc":"Extra correction towards the corners"},"center":{"type":"vec2","default":[0.5,0.5],"desc":"Optical centre"},"scale":{"type":"float","default":1,"min":0.5,"max":2},"fill":{"type":"bool","default":true,"desc":"Zoom just enough to avoid empty edges"}},"neutral":true,"presets":{"phone_wide":{"k1":0.12},"action_cam":{"k1":0.38,"k2":0.12},"tele":{"k1":-0.08},"add_barrel":{"k1":-0.3},"add_pincushion":{"k1":0.3}}} */
vec4 cubicZ(vec2 p){ // sharp Catmull-Rom sample, transparent outside with a soft pixel edge
  vec2 q=p*res-.5,f=fract(q);q=floor(q);vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w=w1+w2;vec2 a=(q-.5)/res,b=(q+.5+w2/w)/res,c=(q+2.5)/res;
  vec4 s=(texture(tex,vec2(b.x,a.y))*w.x*w0.y+texture(tex,vec2(a.x,b.y))*w0.x*w.y+texture(tex,b)*w.x*w.y+texture(tex,vec2(c.x,b.y))*w3.x*w.y+texture(tex,vec2(b.x,c.y))*w.x*w3.y)/(w.x*w0.y+w0.x*w.y+w.x*w.y+w3.x*w.y+w.x*w3.y);
  vec2 e=sat(p*res+.5)*sat((1.-p)*res+.5);s.a=sat(s.a);return max(s,vec4(-1.,-1.,-1.,0.))*e.x*e.y;}
vec4 effect(vec2 uv){vec2 A=vec2(res.x/res.y,1.),p=(uv-p_center)*A;float R=length(A)*.5;p/=R;float a=-p_k1*.42,b=-p_k2*.3;float f=1.;
  if(p_fill==1){float e1=1.+a+b,h=A.y*.5/R,w=A.x*.5/R,e2=1.+a*h*h+b*h*h*h*h,e3=1.+a*w*w+b*w*w*w*w;f=max(1.,max(e1,max(e2,e3)));if(a+b<0.)f=max(1e-3,min(1.,max(e2,e3)))*.0+max(max(e2,e3),e1);}
  p/=f*p_scale;float r2=dot(p,p);p*=1.+a*r2+b*r2*r2;vec2 q=p*R/A+p_center;return cubicZ(q);}

/*! {"id":"chromatic_fix","name":"Chromatic Aberration Fix","desc":"Shrinks or grows the colour channels to remove colour fringes at the frame edges","tags":"lateral ca fringe lens correction red cyan blue yellow","params":{"red_cyan":{"type":"float","default":0,"min":-20,"max":20,"unit":"px","desc":"Shift of red at the corners"},"blue_yellow":{"type":"float","default":0,"min":-20,"max":20,"unit":"px","desc":"Shift of blue at the corners"},"center":{"type":"vec2","default":[0.5,0.5]}},"neutral":true,"presets":{"cheap_wide":{"red_cyan":-1.5,"blue_yellow":1.5},"old_zoom":{"red_cyan":2,"blue_yellow":-2.5},"add_fringe":{"red_cyan":5,"blue_yellow":-5}}} */
vec4 effect(vec2 uv){vec2 d=(uv-p_center)*res;float R=length(res)*.5;vec4 c=texture(tex,uv);c.r=S(uv-d/R*p_red_cyan/res).r;c.b=S(uv-d/R*p_blue_yellow/res).b;return c;}

/*! {"id":"defringe","name":"Defringe","desc":"Removes purple and green lines next to bright edges","tags":"purple fringing chromatic aberration longitudinal green fringe","params":{"purple":{"type":"float","default":0.8,"min":0,"max":1},"green":{"type":"float","default":0.6,"min":0,"max":1},"reach":{"type":"float","default":10,"min":1,"max":80,"unit":"px","desc":"Distance from the bright edge"},"purple_hue":{"type":"float","default":312,"min":230,"max":360,"desc":"Centre of the purple range in degrees"},"green_hue":{"type":"float","default":150,"min":90,"max":200},"everywhere":{"type":"bool","default":false,"desc":"Also away from bright edges"}},"inputs":{"br":{"op":"blur","radius":"reach","pre":"brA"}},"neutral":true,"presets":{"purple_only":{"green":0},"strong":{"purple":1,"green":1,"reach":20},"whole_picture":{"everywhere":true}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float hueDist(float a,float b){float d=abs(a-b);return min(d,360.-d);} // degrees
float hueOf(vec2 ab){float h=degrees(atan(ab.y,ab.x));return h<0.?h+360.:h;}
vec4 brA(vec2 uv){float y=luma(texture(tex,uv).rgb);return vec4(smoothstep(.6,.9,y),y,0.,1.);}
vec3 grade(vec3 c,vec2 uv){vec3 o=toLab(c);float h=hueOf(o.yz),C=length(o.yz),n=p_everywhere==1?1.:smoothstep(.03,.25,texture(br,uv).r),p=(1.-smoothstep(28.,48.,hueDist(h,p_purple_hue)))*p_purple,g=(1.-smoothstep(16.,30.,hueDist(h,p_green_hue)))*p_green,k=max(p,g)*n*smoothstep(.01,.04,C);
  o.yz*=1.-k*.92;o.x+=k*.02;return fromLab(o,top_(toLin(c)));}

/*! {"id":"vignette_correct","name":"Vignette Correction","desc":"Brightens dark corners from the lens","tags":"lens shading falloff corners flat field","params":{"amount":{"type":"float","default":0.35,"min":-1,"max":1,"desc":"Stops-like strength, minus darkens"},"midpoint":{"type":"float","default":0.35,"min":0,"max":0.95,"desc":"Where the correction starts"},"power":{"type":"float","default":2,"min":1,"max":5},"center":{"type":"vec2","default":[0.5,0.5]}},"presets":{"light":{"amount":0.18},"strong":{"amount":0.7},"old_lens":{"amount":0.55,"midpoint":0.15}}} */
vec3 shoulder(vec3 e,float K){ // film-like roll-off above K, keeps hue
  float m=max(e.r,max(e.g,e.b));if(m<=K)return e;float t=K+(1.-K)*(1.-exp(-(m-K)/(1.-K)));
  vec3 q=mix(e,K+(1.-K)*(1.-exp(-(max(e,K)-K)/(1.-K))),step(K,e));return mix(e*t/m,q,.45);}
vec3 grade(vec3 c,vec2 uv){vec2 A=vec2(res.x/res.y,1.);float r=length((uv-p_center)*A)/(length(A)*.5);float k=pow(sat((r-p_midpoint)/(1.-p_midpoint)),p_power);vec3 r2=toSrgb(toLin(c)*exp2(k*p_amount*2.));return p_amount>0.?mix(r2,shoulder(r2,.75),k):r2;}

/*! {"id":"tilt_shift","name":"Tilt-Shift","desc":"A sharp band with growing blur around it, for the miniature look or a soft portrait","tags":"miniature toy town focus band iris blur gradient depth of field","params":{"shape":{"type":"enum","options":["linear","radial"],"default":"linear"},"center":{"type":"vec2","default":[0.5,0.55],"desc":"Centre of the sharp area"},"angle":{"type":"angle","default":0},"width":{"type":"float","default":0.14,"min":0,"max":1,"desc":"Sharp area, share of the frame height"},"feather":{"type":"float","default":0.32,"min":0.01,"max":1.5,"desc":"Transition to full blur"},"blur":{"type":"float","default":34,"min":0,"max":200,"unit":"px"},"highlights":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Bright spots bloom like a real lens"},"saturation":{"type":"float","default":1.18,"min":0,"max":2},"contrast":{"type":"float","default":0.12,"min":-1,"max":1}},"passes":2,"inputs":{"hb":{"op":"blur","radius":"0.01","pre":"hiB","mips":true}},"presets":{"miniature":{},"portrait":{"shape":"radial","center":[0.5,0.42],"width":0.28,"feather":0.4,"blur":26,"saturation":1,"contrast":0},"strong_toy":{"blur":60,"width":0.08,"feather":0.24,"saturation":1.4,"contrast":0.22},"gentle":{"blur":16,"feather":0.6,"saturation":1.05}}} */
#define SQZ 1.
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
#ifndef BSHAPE
#define BSHAPE 0
#endif
vec2 aper(float a,int s){ // point on the outline of the aperture
  float r=1.;if(s>=1&&s<=3){float k=TAU/(s==1?6.:s==2?8.:3.);r=cos(k*.5)/cos(mod(a,k)-k*.5);}
  else if(s==4){float n=sin(a);return vec2(16.*n*n*n,-13.*cos(a)+5.*cos(2.*a)+2.*cos(3.*a)+cos(4.*a)-2.)/16.5;}
  else if(s==5)r=mix(1.,.42,abs(fract(a*5./TAU+.5)*2.-1.)*-1.+1.);return vec2(sin(a),-cos(a))*r;}
vec3 expandHi(vec3 c,float hl){vec3 l=toLin(max(c,0.));float m=max(c.r,max(c.g,c.b));return l*(1.+hl*9.*smoothstep(.72,1.,m)*m);} // clipped lights get their energy back
vec4 gather(sampler2D src,vec2 uv,float r,float edge,float rotd){ // four rings over the mip chain, linear light in and out
  if(r<.6)return textureLod(src,uv,0.);float lod=max(log2(r*.17),0.);vec4 s=textureLod(src,uv,lod)*mix(1.,.5,edge);float w=mix(1.,.5,edge);mat2 R=rot(radians(rotd));int B=BSHAPE==5?5:BSHAPE==2?8:6;
  for(int i=1;i<=4;i++)for(int j=0;j<B*i;j++){float q=float(i)*.25*.9;vec2 d=R*aper(TAU*float(j)/float(B*i),BSHAPE)*q*r*vec2(SQZ,1.);float g=mix(1.,.45+.95*smoothstep(.4,.9,q),edge);s+=textureLod(src,uv-d/res,lod)*g;w+=g;}
  return s/w;}
vec4 fillGaps(vec2 uv,float r){float t=min(r*.19,14.);vec4 s=texture(tex,uv);if(t>.4){for(int i=0;i<18;i++){float q=sqrt((float(i)+.7)/18.),a=float(i)*2.39996323+1.;s+=texture(tex,uv+vec2(cos(a),sin(a))*t*q*vec2(SQZ,1.)/res);}s/=19.;}
  float m=max(s.r,max(s.g,s.b))/max(s.a,.01);if(m>1.)s.rgb/=m;return vec4(toSrgb(s.rgb),s.a);}
float coc(vec2 uv){vec2 p=(uv-p_center)*vec2(res.x/res.y,1.);p=rot(-radians(p_angle))*p;float d=p_shape==0?abs(p.y):length(p*vec2(.82,1.));return smoothstep(p_width*.5,p_width*.5+p_feather,d);}
vec4 hiB(vec2 uv){vec4 q=texture(tex,uv);return vec4(expandHi(unpre(q).rgb,p_highlights)*q.a,q.a);}
vec4 effect(vec2 uv){float k=coc(uv);if(pass_==0)return gather(hb,uv,p_blur*k,0.,0.);
  vec4 q=fillGaps(uv,p_blur*k);vec4 u=unpre(q);vec3 c=sc(u.rgb,p_contrast,.45);c=mix(vec3(luma(c)),c,p_saturation);return pre(vec4(c,u.a));}

/*! {"id":"lens_blur","name":"Lens Blur","desc":"Camera-style defocus with bokeh shapes, optionally driven by a depth picture or a focus point","tags":"bokeh depth of field camera blur defocus aperture hexagon portrait mode","params":{"radius":{"type":"float","default":28,"min":0,"max":160,"unit":"px"},"shape":{"type":"enum","options":["disc","hexagon","octagon","triangle","heart","star"],"default":"disc"},"rotation":{"type":"angle","default":0},"highlights":{"type":"float","default":0.55,"min":0,"max":1,"desc":"Bright spots turn into bokeh balls"},"edge":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Brighter rim on the bokeh"},"squeeze":{"type":"float","default":1,"min":0.4,"max":1,"desc":"Below 1 gives oval anamorphic bokeh"},"depth":{"type":"asset","default":null,"desc":"Optional depth picture, white = near"},"focus":{"type":"float","default":0.8,"min":0,"max":1,"desc":"Depth that is sharp"},"focus_range":{"type":"float","default":0.12,"min":0,"max":1},"focus_point":{"type":"vec2","default":[0.5,0.45],"desc":"Used without a depth picture when focus_radius is above 0"},"focus_radius":{"type":"float","default":0,"min":0,"max":1.5,"desc":"Sharp circle in frame heights, 0 blurs everything"}},"passes":2,"inputs":{"hb":{"op":"blur","radius":"0.01","pre":"hiB","mips":true}},"presets":{"background":{"radius":26},"hexagon":{"shape":"hexagon","radius":36,"highlights":0.8},"anamorphic":{"squeeze":0.55,"radius":36,"highlights":0.7},"hearts":{"shape":"heart","radius":40,"highlights":1},"portrait_spot":{"focus_radius":0.32,"radius":24},"night_bokeh":{"radius":60,"highlights":1,"edge":0.6}}} */
#define SQZ p_squeeze
#define BSHAPE p_shape
#ifndef BSHAPE
#define BSHAPE 0
#endif
vec2 aper(float a,int s){ // point on the outline of the aperture
  float r=1.;if(s>=1&&s<=3){float k=TAU/(s==1?6.:s==2?8.:3.);r=cos(k*.5)/cos(mod(a,k)-k*.5);}
  else if(s==4){float n=sin(a);return vec2(16.*n*n*n,-13.*cos(a)+5.*cos(2.*a)+2.*cos(3.*a)+cos(4.*a)-2.)/16.5;}
  else if(s==5)r=mix(1.,.42,abs(fract(a*5./TAU+.5)*2.-1.)*-1.+1.);return vec2(sin(a),-cos(a))*r;}
vec3 expandHi(vec3 c,float hl){vec3 l=toLin(max(c,0.));float m=max(c.r,max(c.g,c.b));return l*(1.+hl*9.*smoothstep(.72,1.,m)*m);} // clipped lights get their energy back
vec4 gather(sampler2D src,vec2 uv,float r,float edge,float rotd){ // four rings over the mip chain, linear light in and out
  if(r<.6)return textureLod(src,uv,0.);float lod=max(log2(r*.17),0.);vec4 s=textureLod(src,uv,lod)*mix(1.,.5,edge);float w=mix(1.,.5,edge);mat2 R=rot(radians(rotd));int B=BSHAPE==5?5:BSHAPE==2?8:6;
  for(int i=1;i<=4;i++)for(int j=0;j<B*i;j++){float q=float(i)*.25*.9;vec2 d=R*aper(TAU*float(j)/float(B*i),BSHAPE)*q*r*vec2(SQZ,1.);float g=mix(1.,.45+.95*smoothstep(.4,.9,q),edge);s+=textureLod(src,uv-d/res,lod)*g;w+=g;}
  return s/w;}
vec4 fillGaps(vec2 uv,float r){float t=min(r*.19,14.);vec4 s=texture(tex,uv);if(t>.4){for(int i=0;i<18;i++){float q=sqrt((float(i)+.7)/18.),a=float(i)*2.39996323+1.;s+=texture(tex,uv+vec2(cos(a),sin(a))*t*q*vec2(SQZ,1.)/res);}s/=19.;}
  float m=max(s.r,max(s.g,s.b))/max(s.a,.01);if(m>1.)s.rgb/=m;return vec4(toSrgb(s.rgb),s.a);}
float coc(vec2 uv){if(has_depth==1){float d=abs(texture(p_depth,uv).r-p_focus);return smoothstep(p_focus_range*.5,p_focus_range*.5+.45,d);}if(p_focus_radius<=0.)return 1.;return smoothstep(p_focus_radius*.75,p_focus_radius*2.,length((uv-p_focus_point)*vec2(res.x/res.y,1.)));}
vec4 hiB(vec2 uv){vec4 q=texture(tex,uv);return vec4(expandHi(unpre(q).rgb,p_highlights)*q.a,q.a);}
vec4 effect(vec2 uv){float k=coc(uv);if(pass_==0)return gather(hb,uv,p_radius*k,p_edge,p_rotation);return fillGaps(uv,p_radius*k);}

/*! {"id":"perspective_correct","name":"Perspective Correction","desc":"Straightens leaning buildings and walls: vertical, horizontal, rotate, scale","tags":"keystone upright transform straighten horizon skew geometry","params":{"vertical":{"type":"float","default":0,"min":-100,"max":100,"desc":"Plus widens the top"},"horizontal":{"type":"float","default":0,"min":-100,"max":100,"desc":"Plus widens the left side"},"rotate":{"type":"float","default":0,"min":-45,"max":45,"desc":"Degrees"},"aspect":{"type":"float","default":0,"min":-100,"max":100,"desc":"Plus is taller"},"scale":{"type":"float","default":100,"min":50,"max":200,"desc":"Percent"},"offset_x":{"type":"float","default":0,"min":-100,"max":100},"offset_y":{"type":"float","default":0,"min":-100,"max":100},"fill":{"type":"bool","default":true,"desc":"Zoom just enough to avoid empty edges"}},"neutral":true,"presets":{"tall_building":{"vertical":28},"looking_down":{"vertical":-24},"straighten_left":{"rotate":2},"from_the_side":{"horizontal":30}}} */
vec4 cubicZ(vec2 p){ // sharp Catmull-Rom sample, transparent outside with a soft pixel edge
  vec2 q=p*res-.5,f=fract(q);q=floor(q);vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f),w=w1+w2;vec2 a=(q-.5)/res,b=(q+.5+w2/w)/res,c=(q+2.5)/res;
  vec4 s=(texture(tex,vec2(b.x,a.y))*w.x*w0.y+texture(tex,vec2(a.x,b.y))*w0.x*w.y+texture(tex,b)*w.x*w.y+texture(tex,vec2(c.x,b.y))*w3.x*w.y+texture(tex,vec2(b.x,c.y))*w.x*w3.y)/(w.x*w0.y+w0.x*w.y+w.x*w.y+w3.x*w.y+w.x*w3.y);
  vec2 e=sat(p*res+.5)*sat((1.-p)*res+.5);s.a=sat(s.a);return max(s,vec4(-1.,-1.,-1.,0.))*e.x*e.y;}
vec2 map(vec2 p,float z){p=rot(-radians(p_rotate))*p/z;p.y*=exp2(-p_aspect*.005);float w=1.+p_vertical*.0055*p.y+p_horizontal*.0055*p.x;return p/max(w,.05);}
vec4 effect(vec2 uv){vec2 H=vec2(res.x/res.y,1.)*.5,p=(uv-.5)*H*2.;float z=p_scale*.01;if(p_fill==1){float m=1.;for(int k=0;k<6;k++){float o=0.;for(int i=0;i<8;i++){vec2 e=i<4?vec2(float(i%2)*2.-1.,float(i/2)*2.-1.):(i<6?vec2(float(i-4)*2.-1.,0.):vec2(0.,float(i-6)*2.-1.));vec2 q=abs(map(e*H,m))/H;o=max(o,max(q.x,q.y));}m*=mix(1.,max(o,.2),.9);}z*=max(m,.2);}
  vec2 q=map(p,z)/(H*2.)+.5-vec2(p_offset_x,p_offset_y)*.005;return cubicZ(q);}

/*! {"id":"hdr_look","name":"HDR Look","desc":"Compressed light and strong local detail, from natural to grungy","tags":"hdr toning tone mapping dramatic detail surreal photomatix","params":{"strength":{"type":"float","default":0.55,"min":0,"max":1,"desc":"Evens out light and dark areas"},"detail":{"type":"float","default":0.5,"min":0,"max":2},"radius":{"type":"float","default":70,"min":8,"max":300,"unit":"px"},"saturation":{"type":"float","default":1.12,"min":0,"max":2},"gamma":{"type":"float","default":1,"min":0.5,"max":2}},"inputs":{"gf1":{"op":"blur","radius":"radius","pre":"gfA"},"gf2":{"op":"blur","radius":"radius","pre":"gfB"}},"presets":{"natural":{"strength":0.4,"detail":0.3,"saturation":1.05},"dramatic":{"strength":0.75,"detail":1,"saturation":1.05,"gamma":0.9},"grunge":{"strength":0.85,"detail":1.6,"saturation":0.7},"surreal":{"strength":1,"detail":1.3,"saturation":1.45,"radius":120}}} */
#define GF_EPS .02
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec4 gfA(vec2 uv){vec4 q=texture(tex,uv);float y=luma(sat(unpre(q).rgb))-.5;return vec4(y,y*y,0.,1.)*q.a;}
vec4 gfB(vec2 uv){vec4 m=texture(gf1,uv);if(m.a<.004)return vec4(0);vec2 q=m.rg/m.a;float v=max(q.y-q.x*q.x,0.),a=v/(v+GF_EPS);return vec4(a,q.x*(1.-a),0.,1.);}
float gfBase(vec2 uv,float y){vec4 k=texture(gf2,uv);if(k.a<.004)return y;k.rg/=k.a;return k.x*(y-.5)+k.y+.5;} // edge-aware local brightness (guided filter)
vec4 effect(vec2 uv){vec4 q=unpre(texture(tex,uv));vec3 c=sat(q.rgb);float y=luma(c),B=sat(gfBase(uv,y)),d=y-B;d/=1.+abs(d)*1.2;float t=mix(B,.5+(B-.5)*.42+.03,p_strength*.85);t=mix(t,B,smoothstep(.12,0.,B)*.6);float n=max(t+d*(1.+p_detail*1.5),0.);n=pow(n,1./p_gamma);n=n>.85?.85+.15*(1.-exp(-(n-.85)/.15)):n;
  vec3 r=mix(c+(n-y),c*n/max(y,.015),.7*smoothstep(.02,.12,y));vec3 o=toLab(max(r,0.));o.yz*=mix(p_saturation,1.,.5*skinMask(c));return pre(vec4(fromLab(o,1.02),q.a));}

/*! {"id":"frequency_separation","name":"Frequency Separation","desc":"Splits colour and texture so each can be changed alone, or shown for checking","tags":"high low frequency retouch skin texture layers","params":{"view":{"type":"enum","options":["result","low","high"],"default":"result"},"radius":{"type":"float","default":14,"min":1,"max":120,"unit":"px"},"texture":{"type":"float","default":1.35,"min":0,"max":3,"desc":"Strength of the fine layer"},"smooth_tones":{"type":"float","default":0.25,"min":0,"max":1,"desc":"Evens out the soft layer"},"low_contrast":{"type":"float","default":0,"min":-1,"max":1}},"inputs":{"lo":{"op":"blur","radius":"radius"},"lo2":{"op":"blur","radius":"radius*4"}},"presets":{"retouch":{"texture":1,"smooth_tones":0.6},"more_texture":{"texture":1.8,"smooth_tones":0},"show_low":{"view":"low"},"show_high":{"view":"high"}}} */
vec4 effect(vec2 uv){vec4 q=texture(tex,uv),l=texture(lo,uv),m=texture(lo2,uv);vec3 h=q.rgb-l.rgb,d=l.rgb-m.rgb;if(p_view==1)return vec4(l.rgb,max(l.a,q.a));if(p_view==2)return vec4(vec3(.5*q.a)+h,q.a);
  float e=smoothstep(.12,.02,abs(luma(d)));vec3 L=m.rgb+d*(1.-p_smooth_tones*.8*e);L+=(L-.45*q.a)*p_low_contrast*.5;return vec4(max(L+h/(1.+abs(h)*1.2)*p_texture+h*0.,0.),q.a);}

/*! {"id":"dodge_burn","name":"Dodge & Burn","desc":"Lightens and darkens like a darkroom print, and deepens the form of faces and objects","tags":"darkroom contour sculpt shadows midtones highlights stops shape","params":{"sculpt":{"type":"float","default":0.45,"min":0,"max":1.5,"desc":"Strengthens existing light and shade"},"size":{"type":"float","default":90,"min":10,"max":500,"unit":"px","desc":"Size of the shapes"},"shadows":{"type":"float","default":0,"min":-2,"max":2,"desc":"Stops"},"midtones":{"type":"float","default":0,"min":-2,"max":2},"highlights":{"type":"float","default":0,"min":-2,"max":2},"protect_ends":{"type":"float","default":0.6,"min":0,"max":1}},"inputs":{"b1":{"op":"blur","radius":"size*0.3"},"b2":{"op":"blur","radius":"size*2.2"}},"presets":{"contour":{},"strong_contour":{"sculpt":1},"brighten_face":{"sculpt":0.3,"midtones":0.35},"burn_highlights":{"sculpt":0,"highlights":-0.7},"dodge_shadows":{"sculpt":0,"shadows":0.7}}} */
vec3 grade(vec3 c,vec2 uv){float y=luma(sat(c)),a=luma(unpre(texture(b1,uv)).rgb),b=luma(unpre(texture(b2,uv)).rgb),d=(a-b);d/=1.+abs(d)*2.5;float m=mix(1.,smoothstep(0.,.22,y)*(1.-smoothstep(.75,1.,y)*.9),p_protect_ends),lo=1.-smoothstep(0.,.5,a),hi=smoothstep(.45,1.,a),md=max(1.-lo-hi,0.);
  float e=d*p_sculpt*3.6*m+p_shadows*lo+p_midtones*md+p_highlights*hi;vec3 r=toSrgb(toLin(c)*exp2(e));float M=max(r.r,max(r.g,r.b)),T=max(1.,max(c.r,max(c.g,c.b)));return M>T?mix(r*T/M,vec3(T),sat(M-T)*.3):r;}

/*! {"id":"graduated_filter","name":"Graduated Filter","desc":"A soft gradient of exposure, warmth and colour, as for skies","tags":"grad nd linear gradient mask sky darken lightroom","params":{"angle":{"type":"angle","default":90,"desc":"Direction the effect fades towards, 90 fades downwards"},"position":{"type":"float","default":0.42,"min":-0.5,"max":1.5,"desc":"Middle of the gradient"},"feather":{"type":"float","default":0.5,"min":0.01,"max":2},"exposure":{"type":"float","default":-0.9,"min":-5,"max":5},"temperature":{"type":"float","default":-12,"min":-100,"max":100},"tint":{"type":"float","default":0,"min":-100,"max":100},"saturation":{"type":"float","default":1.15,"min":0,"max":3},"contrast":{"type":"float","default":0.1,"min":-1,"max":1},"dehaze":{"type":"float","default":0.1,"min":0,"max":1},"show_mask":{"type":"bool","default":false}},"presets":{"darker_sky":{},"sunset_grad":{"exposure":-0.5,"temperature":45,"tint":18,"saturation":1.25},"bright_ground":{"angle":-90,"position":0.35,"exposure":0.7,"temperature":0,"saturation":1.05,"dehaze":0},"blue_grad":{"temperature":-55,"exposure":-0.7,"saturation":1.2},"black_side":{"angle":0,"exposure":-3,"temperature":0,"saturation":1,"position":0.25}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 dayLMS(float m,float g){ // Bradford cone response of daylight at mired m, g = green/magenta
  float t=1e6/clamp(m,40.,250.),x=t<=7000.?.244063+99.11/t+2.9678e6/(t*t)-4.607e9/(t*t*t):.23704+247.48/t+1.9018e6/(t*t)-2.0064e9/(t*t*t),y=-3.*x*x+2.87*x-.275;
  x+=g*.012;y-=g*.034;return mat3(.8951,-.7502,.0389,.2664,1.7135,-.0685,-.1614,.0367,1.0296)*vec3(x/y,1.,(1.-x-y)/y);}
vec3 wb(vec3 l,float t,float g){ // linear RGB; t warm(+)/cool(-), g magenta(+)/green(-), both -1..1
  vec3 k=dayLMS(153.8+t*95.,g)/dayLMS(153.8,0.);
  return mat3(2.538448,-.146,-.042288,-1.293482,1.116622,-.07159,-.040243,-.022328,1.022507)*(k*(mat3(.422658,.055691,.021379,.491357,.961556,.087644,.027364,.023189,.980743)*l));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){float a=radians(p_angle);vec2 d=vec2(cos(a),sin(a));float t=dot(uv-.5,d)/(abs(d.x)+abs(d.y))+.5,k=1.-smoothstep(p_position-p_feather*.5,p_position+p_feather*.5,t);if(p_show_mask==1)return mix(c,vec3(1.,.15,.1),k*.6);
  vec3 l=toLin(c);float hdr=top_(l);l=wb(l,p_temperature*.01,p_tint*.01)*exp2(p_exposure);vec3 r=toSrgb(l);r=(r-p_dehaze*.18)/(1.-p_dehaze*.18);r=sc(max(r,0.),p_contrast,.42);r=mix(vec3(luma(r)),r,p_saturation);r=toSrgb(fit(toLin(r),hdr*max(1.,exp2(p_exposure))));return mix(c,r,k);}

/*! {"id":"radial_filter","name":"Radial Filter","desc":"Changes light and colour inside or outside a soft ellipse","tags":"radial gradient mask lightroom spotlight subject dodge vignette","params":{"center":{"type":"vec2","default":[0.5,0.45]},"width":{"type":"float","default":0.5,"min":0.02,"max":3,"desc":"Of the frame height"},"height":{"type":"float","default":0.6,"min":0.02,"max":3},"angle":{"type":"angle","default":0},"feather":{"type":"float","default":0.6,"min":0,"max":1},"outside":{"type":"bool","default":false,"desc":"Change the outside instead"},"exposure":{"type":"float","default":0.55,"min":-5,"max":5},"temperature":{"type":"float","default":10,"min":-100,"max":100},"tint":{"type":"float","default":0,"min":-100,"max":100},"saturation":{"type":"float","default":1.06,"min":0,"max":3},"contrast":{"type":"float","default":0,"min":-1,"max":1},"show_mask":{"type":"bool","default":false}},"presets":{"lift_subject":{},"darken_around":{"outside":true,"exposure":-1,"temperature":0,"saturation":0.85},"warm_glow":{"exposure":0.45,"temperature":45,"feather":1},"cool_around":{"outside":true,"exposure":-0.4,"temperature":-35}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 dayLMS(float m,float g){ // Bradford cone response of daylight at mired m, g = green/magenta
  float t=1e6/clamp(m,40.,250.),x=t<=7000.?.244063+99.11/t+2.9678e6/(t*t)-4.607e9/(t*t*t):.23704+247.48/t+1.9018e6/(t*t)-2.0064e9/(t*t*t),y=-3.*x*x+2.87*x-.275;
  x+=g*.012;y-=g*.034;return mat3(.8951,-.7502,.0389,.2664,1.7135,-.0685,-.1614,.0367,1.0296)*vec3(x/y,1.,(1.-x-y)/y);}
vec3 wb(vec3 l,float t,float g){ // linear RGB; t warm(+)/cool(-), g magenta(+)/green(-), both -1..1
  vec3 k=dayLMS(153.8+t*95.,g)/dayLMS(153.8,0.);
  return mat3(2.538448,-.146,-.042288,-1.293482,1.116622,-.07159,-.040243,-.022328,1.022507)*(k*(mat3(.422658,.055691,.021379,.491357,.961556,.087644,.027364,.023189,.980743)*l));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 shoulder(vec3 e,float K){ // film-like roll-off above K, keeps hue
  float m=max(e.r,max(e.g,e.b));if(m<=K)return e;float t=K+(1.-K)*(1.-exp(-(m-K)/(1.-K)));
  vec3 q=mix(e,K+(1.-K)*(1.-exp(-(max(e,K)-K)/(1.-K))),step(K,e));return mix(e*t/m,q,.45);}
vec3 grade(vec3 c,vec2 uv){vec2 p=rot(-radians(p_angle))*((uv-p_center)*vec2(res.x/res.y,1.))/vec2(p_width,p_height)*2.;float d=length(p),k=1.-smoothstep(1.-p_feather,1.+p_feather*.6+.004,d);if(p_outside==1)k=1.-k;if(p_show_mask==1)return mix(c,vec3(1.,.15,.1),k*.6);
  vec3 l=toLin(c);l=wb(l,p_temperature*.01,p_tint*.01)*exp2(p_exposure);vec3 r=sc(toSrgb(l),p_contrast,.44);r=mix(r,shoulder(r,.75),smoothstep(0.,.6,p_exposure));r=mix(vec3(luma(r)),r,p_saturation);return mix(c,toSrgb(fit(toLin(r),top_(toLin(c)))),k);}

/*! {"id":"red_eye","name":"Red Eye Removal","desc":"Turns flash-red pupils dark again; works only on strong red spots","tags":"red eye flash pupil pet eye fix portrait","params":{"amount":{"type":"float","default":1,"min":0,"max":1},"darken":{"type":"float","default":0.55,"min":0,"max":1},"sensitivity":{"type":"float","default":0.5,"min":0,"max":1},"left_eye":{"type":"vec2","default":[0.42,0.4],"desc":"0..1"},"right_eye":{"type":"vec2","default":[0.58,0.4]},"size":{"type":"float","default":0,"min":0,"max":0.5,"desc":"Circle around each eye in frame heights, 0 is the whole picture"}},"neutral":true,"presets":{"people":{},"careful":{"sensitivity":0.25,"size":0.06}}} */
vec3 grade(vec3 c,vec2 uv){vec3 q=sat(c);float g=max(q.g,q.b),t=mix(.62,.34,p_sensitivity),r=(q.r-g)/max(q.r,.05),k=smoothstep(t,t+.16,r)*smoothstep(.16,.32,q.r)*smoothstep(.75,.45,g);if(p_size>0.){vec2 A=vec2(res.x/res.y,1.);float d=min(length((uv-p_left_eye)*A),length((uv-p_right_eye)*A));k*=1.-smoothstep(p_size*.7,p_size,d);}
  float n=(q.g+q.b)*.5;return mix(c,vec3(n*1.02,n,n*1.01)*(1.-p_darken*.6),k*p_amount);}

/*! {"id":"sky_enhance","name":"Sky Enhance","desc":"Deeper, bluer or warmer skies; finds the sky by colour, brightness and height","tags":"blue sky polarizer replace sky landscape clouds","params":{"amount":{"type":"float","default":0.65,"min":0,"max":1},"color":{"type":"color","default":"#3F86D8","desc":"Colour the sky leans towards"},"darken":{"type":"float","default":0.45,"min":0,"max":1},"clouds":{"type":"float","default":0.4,"min":0,"max":1,"desc":"Cloud contrast"},"horizon":{"type":"float","default":0.62,"min":0.05,"max":1,"desc":"How far down the sky reaches"},"grey_sky":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Also treats white and grey skies"},"show_mask":{"type":"bool","default":false}},"inputs":{"sm":{"op":"blur","radius":"14","pre":"skyA"},"lb":{"op":"blur","radius":"70"}},"neutral":true,"presets":{"polarizer":{"color":"#2F6FC4","darken":0.6,"grey_sky":0.2},"fix_white_sky":{"grey_sky":1,"amount":0.8,"color":"#5E9BE0"},"sunset_sky":{"color":"#F08A4B","darken":0.4,"amount":0.7},"stormy":{"color":"#5C6B7D","darken":0.8,"clouds":0.9}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float hueDist(float a,float b){float d=abs(a-b);return min(d,360.-d);} // degrees
float hueOf(vec2 ab){float h=degrees(atan(ab.y,ab.x));return h<0.?h+360.:h;}
float sky1(vec3 c){vec3 o=toLab(c);float C=length(o.yz),b=(1.-smoothstep(28.,55.,hueDist(hueOf(o.yz),250.)))*smoothstep(.015,.05,C)*smoothstep(.35,.55,o.x),g=smoothstep(.74,.88,o.x)*(1.-smoothstep(.02,.055,C))*p_grey_sky;return max(b,g);}
vec4 skyA(vec2 uv){vec2 h=2.5*uscale/res;float a=luma(S(uv+vec2(h.x,0.)).rgb)-luma(S(uv-vec2(h.x,0.)).rgb),b=luma(S(uv+vec2(0.,h.y)).rgb)-luma(S(uv-vec2(0.,h.y)).rgb);return vec4(sky1(unpre(texture(tex,uv)).rgb)*(1.-smoothstep(.03,.12,length(vec2(a,b)))));}
vec3 grade(vec3 c,vec2 uv){float s=smoothstep(.25,.75,texture(sm,uv).r)*smoothstep(0.,.35,sky1(c))*(1.-smoothstep(p_horizon*.55,p_horizon,uv.y));if(p_show_mask==1)return mix(c*.35,vec3(.3,.7,1.),s);s*=p_amount;vec3 o=toLab(c),t=toLab(p_color.rgb);float g=1.-.55*uv.y/max(p_horizon,.05),d=luma(c)-luma(unpre(texture(lb,uv)).rgb);
  o.x+=d*p_clouds*1.4*s;o.x-=s*p_darken*.26*g;o.yz=mix(o.yz,t.yz*(.55+.45*g),s*.72*(1.-smoothstep(.04,.16,d)*.6));return fromLab(o,1.);}

/*! {"id":"auto_enhance","name":"Auto Enhance","desc":"One slider for a better picture: balance, light, local contrast, colour and crispness","tags":"magic wand one click improve auto tone enhance hdr","params":{"amount":{"type":"float","default":0.6,"min":0,"max":1},"balance":{"type":"float","default":0.4,"min":0,"max":1,"desc":"Correct the colour cast"},"light":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Open shadows, tame highlights"},"color":{"type":"float","default":0.5,"min":0,"max":1},"crisp":{"type":"float","default":0.4,"min":0,"max":1}},"mips":true,"inputs":{"gf1":{"op":"blur","radius":"70","pre":"gfA"},"gf2":{"op":"blur","radius":"70","pre":"gfB"},"b1":{"op":"blur","radius":"4"}},"presets":{"gentle":{"amount":0.35},"full":{"amount":1},"portrait":{"amount":0.55,"crisp":0.15,"color":0.3},"landscape":{"amount":0.8,"crisp":0.7,"color":0.75}}} */
#define GF_EPS .015
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec4 gfA(vec2 uv){vec4 q=texture(tex,uv);float y=luma(sat(unpre(q).rgb))-.5;return vec4(y,y*y,0.,1.)*q.a;}
vec4 gfB(vec2 uv){vec4 m=texture(gf1,uv);if(m.a<.004)return vec4(0);vec2 q=m.rg/m.a;float v=max(q.y-q.x*q.x,0.),a=v/(v+GF_EPS);return vec4(a,q.x*(1.-a),0.,1.);}
float gfBase(vec2 uv,float y){vec4 k=texture(gf2,uv);if(k.a<.004)return y;k.rg/=k.a;return k.x*(y-.5)+k.y+.5;} // edge-aware local brightness (guided filter)
vec4 effect(vec2 uv){vec4 q=unpre(texture(tex0,uv));vec3 c=q.rgb,a=vec3(0);float n=0.,b=0.,m=0.;
  for(int i=0;i<64;i++){vec4 s=textureLod(tex,(vec2(float(i%8),float(i/8))+.5)/8.,max(log2(max(res.x,res.y))-3.5,0.));vec3 u=toLin(max(unpre(s).rgb,0.));float C=length(lin2oklab(u).yz),w=s.a;b+=w*toSrgb(vec3(dot(u,vec3(.2126,.7152,.0722)))).r;m+=w;w*=exp(-C*C*900.)*smoothstep(0.,.03,u.g)+.02;a+=u*w;n+=w;}
  a/=max(n,.01);b/=max(m,.01);vec3 k=clamp(dot(a,vec3(.2126,.7152,.0722))/max(a,vec3(1e-4)),.6,1.7);k=pow(k,vec3(p_balance*.7));k/=dot(k,vec3(.2126,.7152,.0722));float e=clamp((.46-b)*2.2,-.6,1.2)*p_light;
  vec3 l=toLin(c)*k;float y=luma(sat(c)),B=sat(gfBase(uv,y));l*=exp2(e+p_light*(.75*(1.-smoothstep(0.,.5,B))*smoothstep(-.04,.1,B)-.5*smoothstep(.62,1.,B)));vec3 r=toSrgb(l);float d=y-B;r+=d/(1.+abs(d)*2.)*.28*p_light;r+=(y-luma(texture(b1,uv).rgb)/max(q.a,.05))*p_crisp*.9;r=sc(max(r,0.),.16*p_light,.42);
  vec3 o=toLab(r);float C=length(o.yz);o.yz*=1.+p_color*.55*(1.-smoothstep(.03,.24,C))*(1.-.7*skinMask(c))+p_color*.06;r=fromLab(o,top_(toLin(c)));return pre(vec4(mix(c,r,p_amount),q.a));}
