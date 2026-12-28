/*! {"id":"exposure","name":"Exposure","desc":"Brighten or darken in camera stops, in linear light","tags":"ev stops brightness gamma offset gain","params":{"exposure":{"type":"float","default":0,"min":-6,"max":6,"desc":"Stops: +1 doubles the light"},"offset":{"type":"float","default":0,"min":-1,"max":1,"desc":"Lifts or sinks the blacks"},"gamma":{"type":"float","default":1,"min":0.2,"max":4,"desc":"Midtones, above 1 is brighter"},"rolloff":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Rolls highlights off instead of clipping them when brightening"}},"neutral":true,"presets":{"brighter":{"exposure":0.7},"much_brighter":{"exposure":1.6,"rolloff":0.9},"darker":{"exposure":-0.8},"low_key":{"exposure":-1.6,"gamma":0.9},"lift_midtones":{"gamma":1.35}}} */
vec3 shoulder(vec3 e,float K){ // film-like roll-off above K, keeps hue
  float m=max(e.r,max(e.g,e.b));if(m<=K)return e;float t=K+(1.-K)*(1.-exp(-(m-K)/(1.-K)));
  vec3 q=mix(e,K+(1.-K)*(1.-exp(-(max(e,K)-K)/(1.-K))),step(K,e));return mix(e*t/m,q,.45);}
vec3 grade(vec3 c,vec2 uv){
  vec3 l=toLin(c)*exp2(p_exposure)+p_offset*.05;l=mix(sign(l)*pow(abs(l),vec3(1./p_gamma)),l,step(1.,l));c=toSrgb(l);
  return mix(c,shoulder(c,.72),p_rolloff*smoothstep(0.,.8,p_exposure));}

/*! {"id":"brightness_contrast","name":"Brightness & Contrast","desc":"Simple brightness and contrast that never clips black or white","tags":"lighter darker procamp adjust","params":{"brightness":{"type":"float","default":0,"min":-1,"max":1},"contrast":{"type":"float","default":0,"min":-1,"max":1},"legacy":{"type":"bool","default":false,"desc":"Plain add and multiply, clips like old editors"}},"neutral":true,"presets":{"brighten":{"brightness":0.3},"darken":{"brightness":-0.3},"punch":{"brightness":0.05,"contrast":0.35},"flat":{"contrast":-0.35}}} */
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){
  if(p_legacy==1)return (c+p_brightness*.5-.5)*(p_contrast>0.?1./(1.001-p_contrast):1.+p_contrast)+.5;
  vec3 s=sign(c);c=s*pow(abs(c),vec3(exp2(-p_brightness*1.4)));return sc(c,p_contrast,.45);}

/*! {"id":"contrast","name":"Contrast","desc":"Contrast around a pivot with a film-like shoulder and toe","tags":"pivot punch s-curve flat tone","params":{"amount":{"type":"float","default":0.35,"min":-1,"max":1},"pivot":{"type":"float","default":0.42,"min":0.05,"max":0.95,"desc":"Brightness that stays put"},"film":{"type":"float","default":1,"min":0,"max":1,"desc":"1 bends into black and white, 0 is straight and can clip"},"color":{"type":"float","default":0.4,"min":0,"max":1,"desc":"How much the contrast also raises saturation"}},"presets":{"soft":{"amount":0.2},"strong":{"amount":0.65},"punchy":{"amount":0.5,"color":0.8},"dark_and_moody":{"amount":0.5,"pivot":0.55,"color":0.2},"airy":{"amount":0.35,"pivot":0.25},"flat":{"amount":-0.35}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){
  vec3 a=sc(c,p_amount,p_pivot),b=p_pivot+(c-p_pivot)*(p_amount>0.?1.+p_amount*1.3:1.+p_amount);vec3 r=mix(b,a,p_film);
  float y0=luma(c);vec3 y=vec3(y0),y1=mix(p_pivot+(y-p_pivot)*(p_amount>0.?1.+p_amount*1.3:1.+p_amount),sc(y,p_amount,p_pivot),p_film);
  vec3 k=c*(y1/max(y0,1e-3));k=mix(k,vec3(y1),smoothstep(.02,0.,y0));vec3 n=toSrgb(fit(toLin(k),top_(toLin(c))));return mix(n,r,p_color);}

/*! {"id":"basic_correction","name":"Basic Correction","desc":"The complete Lightroom-style basic panel: white balance, exposure, tone and colour in one effect","tags":"lumetri basic light develop camera raw lightroom highlights shadows whites blacks","params":{"temperature":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus is cooler, plus is warmer"},"tint":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus is greener, plus is more magenta"},"exposure":{"type":"float","default":0,"min":-5,"max":5,"desc":"Stops"},"contrast":{"type":"float","default":0,"min":-100,"max":100},"highlights":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus recovers bright areas, keeps local detail"},"shadows":{"type":"float","default":0,"min":-100,"max":100,"desc":"Plus opens dark areas, keeps local detail"},"whites":{"type":"float","default":0,"min":-100,"max":100,"desc":"White point"},"blacks":{"type":"float","default":0,"min":-100,"max":100,"desc":"Black point"},"vibrance":{"type":"float","default":0,"min":-100,"max":100,"desc":"Lifts muted colours first and protects skin"},"saturation":{"type":"float","default":0,"min":-100,"max":100}},"inputs":{"gf1":{"op":"blur","radius":"44","pre":"gfA"},"gf2":{"op":"blur","radius":"44","pre":"gfB"}},"neutral":true,"presets":{"natural":{"contrast":12,"highlights":-25,"shadows":22,"vibrance":14},"bright_airy":{"exposure":0.45,"contrast":-8,"highlights":-35,"shadows":40,"blacks":12,"vibrance":12},"punchy":{"contrast":28,"highlights":-20,"shadows":12,"whites":14,"blacks":-14,"vibrance":26},"moody":{"exposure":-0.35,"contrast":18,"highlights":-45,"shadows":-12,"blacks":-8,"saturation":-16},"recover_sky":{"highlights":-85,"whites":-20,"shadows":20,"vibrance":12},"backlit":{"exposure":0.35,"highlights":-60,"shadows":70,"contrast":10},"warm_evening":{"temperature":26,"tint":4,"contrast":10,"highlights":-20,"vibrance":12},"matte":{"contrast":-6,"blacks":42,"highlights":-20,"saturation":-8}}} */
#define GF_EPS .012
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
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
vec4 gfA(vec2 uv){vec4 q=texture(tex,uv);float y=luma(sat(unpre(q).rgb))-.5;return vec4(y,y*y,0.,1.)*q.a;}
vec4 gfB(vec2 uv){vec4 m=texture(gf1,uv);if(m.a<.004)return vec4(0);vec2 q=m.rg/m.a;float v=max(q.y-q.x*q.x,0.),a=v/(v+GF_EPS);return vec4(a,q.x*(1.-a),0.,1.);}
float gfBase(vec2 uv,float y){vec4 k=texture(gf2,uv);if(k.a<.004)return y;k.rg/=k.a;return k.x*(y-.5)+k.y+.5;} // edge-aware local brightness (guided filter)
vec4 effect(vec2 uv){
  vec4 q=unpre(texture(tex,uv));vec3 c=q.rgb,l=toLin(c);float hdr=top_(l),y0=luma(sat(c)),B=max(gfBase(uv,y0),0.),gain=exp2(p_exposure);
  if(p_temperature!=0.||p_tint!=0.)l=wb(l,p_temperature*.01,p_tint*.01);
  l*=gain;B=toSrgb(vec3(toLin(vec3(B))*gain)).r;
  float hi=smoothstep(.38,.95,B),lo=(1.-smoothstep(0.,.62,B))*smoothstep(-.06,.1,B);
  float ev=p_highlights*.01*hi*(p_highlights<0.?1.25:.6)+p_shadows*.01*lo*(p_shadows>0.?1.7:1.3);
  c=toSrgb(l*exp2(ev));
  c=mix(c,shoulder(c,.72),smoothstep(0.,.8,p_exposure)*.75);
  float w=p_whites*.01,k=p_blacks*.01;vec3 x=sat(c);c+=w*.16*x*x*x*x+k*.11*pow(1.-x,vec3(5.));
  c=sc(c,p_contrast*.006,.44);
  if(p_vibrance!=0.||p_saturation!=0.){vec3 o=toLab(c);float C=length(o.yz),v=p_vibrance*.01;
    float s=1.+v*(v>0.?1.1*(1.-smoothstep(.02,.26,C)):.75*(1.-.5*smoothstep(.05,.25,C)))*(1.-.65*skinMask(c)*step(0.,v));
    o.yz*=max(s*(1.+p_saturation*.01),0.);c=fromLab(o,hdr*max(gain,1.));}
  return pre(vec4(c,q.a));}

/*! {"id":"white_balance","name":"White Balance","desc":"Shift the light warmer, cooler, greener or pinker, or neutralise a colour cast","tags":"temperature tint kelvin cast warm cool","params":{"temperature":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus is cooler, plus is warmer"},"tint":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus is greener, plus is more magenta"},"neutral_point":{"type":"color","default":"#FFFFFF","desc":"A colour from the picture that should become neutral grey"},"strength":{"type":"float","default":1,"min":0,"max":1,"desc":"How completely neutral_point is corrected"}},"neutral":true,"presets":{"warm":{"temperature":28,"tint":3},"cool":{"temperature":-28},"tungsten_to_daylight":{"temperature":-85,"tint":-6},"daylight_to_tungsten":{"temperature":85},"fluorescent_fix":{"temperature":10,"tint":32},"shade_fix":{"temperature":35,"tint":6}}} */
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
vec3 grade(vec3 c,vec2 uv){
  vec3 l=toLin(c),n=max(toLin(p_neutral_point.rgb),1e-3);float hdr=top_(l);n/=dot(n,vec3(.2126,.7152,.0722));
  l*=mix(vec3(1),1./n,p_strength);l=wb(l,p_temperature*.01,p_tint*.01);return toSrgb(fit(l,hdr*1.02));}

/*! {"id":"saturation","name":"Saturation","desc":"Colour strength, evenly for all hues, without clipping channels","tags":"colour intensity rich muted density desaturate","params":{"amount":{"type":"float","default":1.3,"min":0,"max":3,"desc":"1 = unchanged, 0 = black and white"},"density":{"type":"float","default":0,"min":0,"max":1,"desc":"Film-like: stronger colours also get deeper instead of brighter"},"protect_skin":{"type":"float","default":0,"min":0,"max":1}},"presets":{"muted":{"amount":0.65},"rich":{"amount":1.35,"density":0.35},"film_density":{"amount":1.45,"density":0.8,"protect_skin":0.4},"vivid":{"amount":1.7,"density":0.15,"protect_skin":0.5},"monochrome":{"amount":0}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c);float C=length(o.yz),s=mix(p_amount,1.,p_protect_skin*skinMask(c));float g=C*s;
  if(s>1.){float m=max(C,.30);g=min(g,m*(1.-exp(-g/m*1.6))/(1.-exp(-1.6)));g=max(g,C);}
  o.x-=p_density*(g-mix(C*.4,C,step(1.,s)))*.55*step(1e-4,p_density);o.yz*=C>1e-5?g/C:1.;return fromLab(o,top_(toLin(c)));}

/*! {"id":"vibrance","name":"Vibrance","desc":"Lifts muted colours first, leaves strong colours and skin alone","tags":"saturation smart color boost skin","params":{"amount":{"type":"float","default":0.5,"min":-1,"max":1},"saturation":{"type":"float","default":0,"min":-1,"max":1,"desc":"Even change for all colours on top"},"protect_skin":{"type":"float","default":0.7,"min":0,"max":1}},"presets":{"subtle":{"amount":0.28},"strong":{"amount":0.9,"saturation":0.08},"muted":{"amount":-0.5}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c);float C=length(o.yz),w=p_amount>0.?1.15*(1.-smoothstep(.02,.25,C)):.85*(1.-.6*smoothstep(.04,.25,C));
  o.yz*=max((1.+p_amount*w*(1.-p_protect_skin*skinMask(c)*step(0.,p_amount)))*(1.+p_saturation),0.);return fromLab(o,top_(toLin(c)));}

/*! {"id":"hue_shift","name":"Hue / Saturation","desc":"Rotate all hues, with saturation and lightness; can cycle over time","tags":"hue rotate rainbow cycle hsl colour change","params":{"angle":{"type":"angle","default":25,"desc":"Degrees of hue rotation"},"saturation":{"type":"float","default":1,"min":0,"max":3},"lightness":{"type":"float","default":0,"min":-1,"max":1},"speed":{"type":"float","default":0,"min":-720,"max":720,"desc":"Degrees per second for a colour cycle"},"protect_skin":{"type":"float","default":0,"min":0,"max":1}},"presets":{"rainbow_cycle":{"angle":0,"speed":120,"saturation":1.2},"opposite":{"angle":180},"slight_warm":{"angle":12},"slight_cool":{"angle":-14}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c);float k=1.-p_protect_skin*skinMask(c);o.yz=rot(radians(p_angle+p_speed*time)*k)*o.yz*mix(1.,p_saturation,k);
  c=fromLab(o,top_(toLin(c)));return p_lightness>0.?mix(c,vec3(1),p_lightness):c*(1.+p_lightness);}

/*! {"id":"color_wheels","name":"Colour Wheels","desc":"Lift, gamma, gain and offset, each with a colour and a brightness","tags":"primaries lgg 3-way color corrector lumetri wheels resolve","params":{"lift":{"type":"color","default":"#808080","desc":"Shadow colour, any grey is neutral"},"lift_luma":{"type":"float","default":0,"min":-1,"max":1},"gamma":{"type":"color","default":"#808080","desc":"Midtone colour"},"gamma_luma":{"type":"float","default":0,"min":-1,"max":1},"gain":{"type":"color","default":"#808080","desc":"Highlight colour"},"gain_luma":{"type":"float","default":0,"min":-1,"max":1},"offset":{"type":"color","default":"#808080","desc":"Colour added everywhere"},"offset_luma":{"type":"float","default":0,"min":-1,"max":1},"contrast":{"type":"float","default":0,"min":-1,"max":1},"pivot":{"type":"float","default":0.435,"min":0.05,"max":0.95},"saturation":{"type":"float","default":1,"min":0,"max":3}},"neutral":true,"presets":{"teal_orange":{"lift":"#66828C","gain":"#8F7E6B","contrast":0.12},"golden":{"lift":"#7A7C88","gamma":"#88806F","gain":"#94815F"},"moonlight":{"lift":"#707A92","gamma":"#747E92","gain":"#7C8290","gamma_luma":-0.12,"saturation":0.75},"green_shadows":{"lift":"#768A7C","gain":"#8A8078","contrast":0.1},"rose_highlights":{"lift":"#7C7C8A","gain":"#917A80"}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 dev(vec3 w){return w-dot(w,vec3(1./3.));}
vec3 grade(vec3 c,vec2 uv){
  vec3 L=dev(p_lift.rgb)*.45+p_lift_luma*.25,G=exp2(-(dev(p_gamma.rgb)*1.6+p_gamma_luma*1.1)),A=exp2(dev(p_gain.rgb)*1.5+p_gain_luma*.9),O=dev(p_offset.rgb)*.4+p_offset_luma*.3;
  float hdr=top_(toLin(c));c=A*(c+L*(1.-sat(c)))+O;c=sign(c)*pow(abs(c),G);c=sc(c,p_contrast,p_pivot);
  c=mix(vec3(luma(c)),c,p_saturation);return toSrgb(fit(toLin(c),max(hdr,1.)*max(1.,max(A.r,max(A.g,A.b)))));}

/*! {"id":"log_wheels","name":"Log Wheels","desc":"Shadow, midtone and highlight wheels that stay inside their tonal range","tags":"resolve log tonal ranges low high","params":{"shadows":{"type":"color","default":"#808080","desc":"Any grey is neutral"},"shadows_luma":{"type":"float","default":0,"min":-1,"max":1},"midtones":{"type":"color","default":"#808080"},"midtones_luma":{"type":"float","default":0,"min":-1,"max":1},"highlights":{"type":"color","default":"#808080"},"highlights_luma":{"type":"float","default":0,"min":-1,"max":1},"offset":{"type":"color","default":"#808080"},"offset_luma":{"type":"float","default":0,"min":-1,"max":1},"low_range":{"type":"float","default":0.33,"min":0.05,"max":0.9,"desc":"Where shadows hand over to midtones"},"high_range":{"type":"float","default":0.6,"min":0.1,"max":0.98,"desc":"Where midtones hand over to highlights"},"softness":{"type":"float","default":0.2,"min":0.02,"max":0.5}},"neutral":true,"presets":{"cool_shadows":{"shadows":"#6C7E96"},"warm_highlights":{"highlights":"#96806A"},"clean_blacks":{"shadows_luma":-0.25,"low_range":0.2},"pastel_highlights":{"highlights":"#8C7C92","shadows":"#7A8488","shadows_luma":0.12}}} */
vec3 dev(vec3 w){return (w-dot(w,vec3(1./3.)))*.75;}
vec3 grade(vec3 c,vec2 uv){
  float y=luma(c),lo=1.-smoothstep(p_low_range-p_softness,p_low_range+p_softness,y),hi=smoothstep(p_high_range-p_softness,p_high_range+p_softness,y),md=max(1.-lo-hi,0.);
  float bl=smoothstep(0.,.05,y)*.6+.4;
  c+=(dev(p_shadows.rgb)+p_shadows_luma*.3)*lo*bl+(dev(p_midtones.rgb)+p_midtones_luma*.3)*md+(dev(p_highlights.rgb)+p_highlights_luma*.3)*hi*mix(1.,.55,smoothstep(.85,1.,y))+dev(p_offset.rgb)*.6+p_offset_luma*.3;return max(c,min(c,0.)*.0);}

/*! {"id":"color_balance","name":"Colour Balance","desc":"Push shadows, midtones and highlights between opposite colours","tags":"cyan red magenta green yellow blue photoshop","params":{"shadows_red":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus cyan, plus red"},"shadows_green":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus magenta, plus green"},"shadows_blue":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus yellow, plus blue"},"midtones_red":{"type":"float","default":0,"min":-100,"max":100},"midtones_green":{"type":"float","default":0,"min":-100,"max":100},"midtones_blue":{"type":"float","default":0,"min":-100,"max":100},"highlights_red":{"type":"float","default":0,"min":-100,"max":100},"highlights_green":{"type":"float","default":0,"min":-100,"max":100},"highlights_blue":{"type":"float","default":0,"min":-100,"max":100},"preserve_luminosity":{"type":"bool","default":true}},"neutral":true,"presets":{"cinematic":{"shadows_red":-22,"shadows_blue":18,"highlights_red":14,"highlights_blue":-16},"warm_film":{"shadows_blue":10,"midtones_red":14,"midtones_blue":-12,"highlights_blue":-18},"cold":{"midtones_red":-18,"midtones_blue":20,"shadows_blue":14},"green_night":{"shadows_green":22,"midtones_green":10,"midtones_red":-12,"highlights_red":8}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 grade(vec3 c,vec2 uv){
  float y=luma(c),lo=1.-smoothstep(0.,.58,y),hi=smoothstep(.42,1.,y),md=max(1.-lo-hi,0.)*1.25;
  vec3 d=(vec3(p_shadows_red,p_shadows_green,p_shadows_blue)*lo+vec3(p_midtones_red,p_midtones_green,p_midtones_blue)*md+vec3(p_highlights_red,p_highlights_green,p_highlights_blue)*hi)*.0028;
  vec3 r=c+d*mix(1.,smoothstep(0.,.08,y),.6);if(p_preserve_luminosity==1){vec3 a=toLab(c),b=toLab(r);b.x=a.x;r=fromLab(b,top_(toLin(c)));}return r;}

/*! {"id":"levels","name":"Levels","desc":"Black point, white point and gamma, for all channels and for each one","tags":"input output histogram gamma correction extract","params":{"in_black":{"type":"float","default":0,"min":0,"max":0.99},"in_white":{"type":"float","default":1,"min":0.01,"max":1},"gamma":{"type":"float","default":1,"min":0.1,"max":9.99,"desc":"Above 1 brightens the midtones"},"out_black":{"type":"float","default":0,"min":0,"max":1},"out_white":{"type":"float","default":1,"min":0,"max":1},"red_black":{"type":"float","default":0,"min":0,"max":0.99},"red_white":{"type":"float","default":1,"min":0.01,"max":1},"red_gamma":{"type":"float","default":1,"min":0.1,"max":9.99},"green_black":{"type":"float","default":0,"min":0,"max":0.99},"green_white":{"type":"float","default":1,"min":0.01,"max":1},"green_gamma":{"type":"float","default":1,"min":0.1,"max":9.99},"blue_black":{"type":"float","default":0,"min":0,"max":0.99},"blue_white":{"type":"float","default":1,"min":0.01,"max":1},"blue_gamma":{"type":"float","default":1,"min":0.1,"max":9.99}},"neutral":true,"presets":{"add_punch":{"in_black":0.05,"in_white":0.93},"brighten_mids":{"gamma":1.35},"darken_mids":{"gamma":0.75},"faded":{"out_black":0.09,"out_white":0.95},"crushed":{"in_black":0.14,"in_white":0.96,"gamma":0.95},"warm_faded":{"out_black":0.05,"out_white":0.98,"blue_white":1,"blue_gamma":0.88,"red_gamma":1.08}}} */
vec3 lv(vec3 x,vec3 a,vec3 b,vec3 g){x=(x-a)/max(b-a,vec3(1e-3));return mix(pow(max(x,0.),1./g),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){
  c=max(lv(c,vec3(p_red_black,p_green_black,p_blue_black),vec3(p_red_white,p_green_white,p_blue_white),vec3(p_red_gamma,p_green_gamma,p_blue_gamma)),0.);
  c=max(lv(c,vec3(p_in_black),vec3(p_in_white),vec3(p_gamma)),0.);return p_out_black+c*(p_out_white-p_out_black);}

/*! {"id":"curves","name":"Curves","desc":"RGB, per-channel and luma tone curves","tags":"rgb curves tone curve s-curve point","params":{"master":{"type":"curve","default":null,"desc":"[[x,y],...] 0..1 applied to red, green and blue together"},"red":{"type":"curve","default":null},"green":{"type":"curve","default":null},"blue":{"type":"curve","default":null},"luma":{"type":"curve","default":null,"desc":"Changes brightness only, colours stay"},"amount":{"type":"float","default":1,"min":0,"max":1}},"neutral":true,"presets":{"s_curve":{"master":[[0,0],[0.25,0.19],[0.5,0.5],[0.75,0.82],[1,1]]},"strong_s":{"master":[[0,0],[0.22,0.11],[0.5,0.5],[0.77,0.89],[1,1]]},"matte":{"master":[[0,0.085],[0.12,0.13],[0.3,0.28],[0.72,0.77],[1,0.96]]},"lifted_mids":{"master":[[0,0],[0.5,0.6],[1,1]]},"darker":{"master":[[0,0],[0.5,0.4],[1,1]]},"faded_print":{"master":[[0,0.07],[0.25,0.25],[0.75,0.78],[1,0.95]],"blue":[[0,0.05],[0.5,0.5],[1,0.92]],"red":[[0,0],[0.5,0.52],[1,1]]},"cross_processed":{"red":[[0,0],[0.3,0.22],[0.7,0.8],[1,1]],"green":[[0,0],[0.3,0.27],[0.7,0.77],[1,1]],"blue":[[0,0.13],[0.5,0.5],[1,0.86]]},"negative":{"master":[[0,1],[1,0]]}}} */
float cv(sampler2D s,float x){return texture(s,vec2(sat(x)*(1023./1024.)+.5/1024.,.5)).r+max(x-1.,0.)+min(x,0.);}
vec3 grade(vec3 c,vec2 uv){vec3 o=c;
  if(has_master==1)c=vec3(cv(p_master,c.r),cv(p_master,c.g),cv(p_master,c.b));
  if(has_red==1)c.r=cv(p_red,c.r);if(has_green==1)c.g=cv(p_green,c.g);if(has_blue==1)c.b=cv(p_blue,c.b);
  if(has_luma==1){float y=luma(c),n=cv(p_luma,y);c=y>.004?mix(c+(n-y),c*n/y,smoothstep(0.,.15,y)):vec3(n);}
  return mix(o,c,p_amount);}

/*! {"id":"hue_curves","name":"Hue & Saturation Curves","desc":"Change hue, saturation or brightness by hue, brightness or saturation","tags":"hue vs hue sat lum secondary curves lumetri resolve","params":{"hue_vs_hue":{"type":"curve","default":null,"desc":"[[hue,y],...] hue: 0 red, .17 yellow, .33 green, .5 cyan, .67 blue, .83 magenta. y .5 = no change, 0/1 = -/+60 degrees"},"hue_vs_sat":{"type":"curve","default":null,"desc":"y .5 = no change, 0 = grey, 1 = double"},"hue_vs_lum":{"type":"curve","default":null,"desc":"y .5 = no change, 0/1 = -/+ 1.5 stops"},"lum_vs_sat":{"type":"curve","default":null,"desc":"x = brightness, y .5 = no change"},"sat_vs_sat":{"type":"curve","default":null,"desc":"x = saturation, y .5 = no change"},"sat_vs_lum":{"type":"curve","default":null,"desc":"x = saturation, y .5 = no change"}},"neutral":true,"presets":{"deep_blue_skies":{"hue_vs_sat":[[0,0.5],[0.45,0.5],[0.58,0.72],[0.68,0.7],[0.78,0.5],[1,0.5]],"hue_vs_lum":[[0,0.5],[0.45,0.5],[0.58,0.32],[0.68,0.34],[0.78,0.5],[1,0.5]]},"muted_greens":{"hue_vs_hue":[[0,0.5],[0.12,0.5],[0.22,0.42],[0.33,0.42],[0.45,0.5],[1,0.5]],"hue_vs_sat":[[0,0.5],[0.12,0.5],[0.22,0.3],[0.36,0.26],[0.46,0.5],[1,0.5]],"hue_vs_lum":[[0,0.5],[0.12,0.5],[0.25,0.42],[0.36,0.42],[0.46,0.5],[1,0.5]]},"clean_ends":{"lum_vs_sat":[[0,0.1],[0.12,0.4],[0.25,0.5],[0.8,0.5],[0.95,0.3],[1,0.1]]},"autumn":{"hue_vs_hue":[[0,0.5],[0.1,0.5],[0.2,0.2],[0.33,0.1],[0.45,0.45],[0.5,0.5],[1,0.5]]},"tame_strong_colors":{"sat_vs_sat":[[0,0.5],[0.45,0.5],[0.8,0.36],[1,0.28]]}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float cv(sampler2D s,float x){return texture(s,vec2(sat(x)*(1023./1024.)+.5/1024.,.5)).r+max(x-1.,0.)+min(x,0.);}
vec3 grade(vec3 c,vec2 uv){
  vec3 h=rgb2hsv(max(c,0.)),o=toLab(c);float C=length(o.yz),w=smoothstep(.012,.06,C),y=luma(c),s=1.,e=0.,a=0.;
  if(has_hue_vs_hue==1)a=(cv(p_hue_vs_hue,h.x)-.5)*120.*w;
  if(has_hue_vs_sat==1)s*=mix(1.,cv(p_hue_vs_sat,h.x)*2.,w);
  if(has_hue_vs_lum==1)e+=(cv(p_hue_vs_lum,h.x)-.5)*3.*smoothstep(.01,.13,C);
  if(has_lum_vs_sat==1)s*=cv(p_lum_vs_sat,sat(y))*2.;
  if(has_sat_vs_sat==1)s*=cv(p_sat_vs_sat,sat(C/.3))*2.;
  if(has_sat_vs_lum==1)e+=(cv(p_sat_vs_lum,sat(C/.3))-.5)*3.;
  o.yz=rot(radians(a))*o.yz*max(s,0.);o*=exp2(e/3.);return fromLab(o,top_(toLin(c)));}

/*! {"id":"hsl_mixer","name":"HSL Colour Mixer","desc":"Hue, saturation and brightness of eight colour ranges, as in Lightroom","tags":"color mixer hsl selective ranges orange teal aqua","params":{"red_hue":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus towards magenta, plus towards orange"},"red_sat":{"type":"float","default":0,"min":-100,"max":100},"red_lum":{"type":"float","default":0,"min":-100,"max":100},"orange_hue":{"type":"float","default":0,"min":-100,"max":100},"orange_sat":{"type":"float","default":0,"min":-100,"max":100},"orange_lum":{"type":"float","default":0,"min":-100,"max":100,"desc":"Skin brightness lives here"},"yellow_hue":{"type":"float","default":0,"min":-100,"max":100},"yellow_sat":{"type":"float","default":0,"min":-100,"max":100},"yellow_lum":{"type":"float","default":0,"min":-100,"max":100},"green_hue":{"type":"float","default":0,"min":-100,"max":100},"green_sat":{"type":"float","default":0,"min":-100,"max":100},"green_lum":{"type":"float","default":0,"min":-100,"max":100},"aqua_hue":{"type":"float","default":0,"min":-100,"max":100},"aqua_sat":{"type":"float","default":0,"min":-100,"max":100},"aqua_lum":{"type":"float","default":0,"min":-100,"max":100},"blue_hue":{"type":"float","default":0,"min":-100,"max":100},"blue_sat":{"type":"float","default":0,"min":-100,"max":100},"blue_lum":{"type":"float","default":0,"min":-100,"max":100},"purple_hue":{"type":"float","default":0,"min":-100,"max":100},"purple_sat":{"type":"float","default":0,"min":-100,"max":100},"purple_lum":{"type":"float","default":0,"min":-100,"max":100},"magenta_hue":{"type":"float","default":0,"min":-100,"max":100},"magenta_sat":{"type":"float","default":0,"min":-100,"max":100},"magenta_lum":{"type":"float","default":0,"min":-100,"max":100}},"neutral":true,"presets":{"teal_blues":{"blue_hue":-45,"blue_sat":-12,"aqua_hue":12,"aqua_sat":10,"blue_lum":-8},"film_greens":{"green_hue":36,"green_sat":-42,"green_lum":-14,"yellow_hue":-14,"yellow_sat":-28},"glowing_skin":{"orange_lum":18,"orange_sat":-8,"red_sat":-10,"red_lum":6},"deep_sky":{"blue_lum":-38,"blue_sat":18,"aqua_lum":-24,"aqua_sat":8},"autumn":{"green_hue":-90,"yellow_hue":-55,"green_sat":10,"orange_sat":16},"only_warm":{"green_sat":-85,"aqua_sat":-90,"blue_sat":-90,"purple_sat":-90,"magenta_sat":-70,"yellow_sat":-20}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 grade(vec3 c,vec2 uv){
  vec3 K[9]=vec3[9](vec3(p_red_hue,p_red_sat,p_red_lum),vec3(p_orange_hue,p_orange_sat,p_orange_lum),vec3(p_yellow_hue,p_yellow_sat,p_yellow_lum),vec3(p_green_hue,p_green_sat,p_green_lum),vec3(p_aqua_hue,p_aqua_sat,p_aqua_lum),vec3(p_blue_hue,p_blue_sat,p_blue_lum),vec3(p_purple_hue,p_purple_sat,p_purple_lum),vec3(p_magenta_hue,p_magenta_sat,p_magenta_lum),vec3(p_red_hue,p_red_sat,p_red_lum));
  float N[9]=float[9](0.,28.,58.,115.,180.,235.,272.,312.,360.);
  vec3 o=toLab(c),k=vec3(0);float h=rgb2hsv(max(c,0.)).x*360.,C=length(o.yz);
  for(int i=0;i<8;i++)if(h>=N[i]&&h<=N[i+1])k=mix(K[i],K[i+1],smoothstep(0.,1.,(h-N[i])/(N[i+1]-N[i])));
  k*=.01;float w=smoothstep(.01,.05,C),v=smoothstep(.01,.12,C);
  o.yz=rot(radians(k.x*34.*w))*o.yz*(1.+k.y*w*(k.y>0.?1.1:1.));o*=exp2(k.z*v*1.5/3.);return fromLab(o,top_(toLin(c)));}

/*! {"id":"channel_mixer","name":"Channel Mixer","desc":"Build each output channel from any mix of red, green and blue","tags":"swap channels matrix infrared monochrome rgb mixer","params":{"red_red":{"type":"float","default":1,"min":-2,"max":2},"red_green":{"type":"float","default":0,"min":-2,"max":2},"red_blue":{"type":"float","default":0,"min":-2,"max":2},"red_constant":{"type":"float","default":0,"min":-1,"max":1},"green_red":{"type":"float","default":0,"min":-2,"max":2},"green_green":{"type":"float","default":1,"min":-2,"max":2},"green_blue":{"type":"float","default":0,"min":-2,"max":2},"green_constant":{"type":"float","default":0,"min":-1,"max":1},"blue_red":{"type":"float","default":0,"min":-2,"max":2},"blue_green":{"type":"float","default":0,"min":-2,"max":2},"blue_blue":{"type":"float","default":1,"min":-2,"max":2},"blue_constant":{"type":"float","default":0,"min":-1,"max":1},"monochrome":{"type":"bool","default":false,"desc":"Use the red row for all channels"},"preserve_luminosity":{"type":"bool","default":false}},"neutral":true,"presets":{"swap_red_blue":{"red_red":0,"red_blue":1,"blue_blue":0,"blue_red":1},"copper":{"red_red":0.9,"red_green":0.25,"red_blue":-0.15,"green_green":0.85,"green_red":0.15,"blue_blue":0.7,"blue_green":0.2,"blue_red":0.1,"preserve_luminosity":true},"teal_boost":{"red_red":1.1,"red_green":-0.1,"green_blue":0.15,"green_green":0.85,"blue_green":0.25,"blue_blue":0.75},"red_filter_bw":{"monochrome":true,"red_red":1,"red_green":0.15,"red_blue":-0.15},"green_filter_bw":{"monochrome":true,"red_red":0.2,"red_green":0.8,"red_blue":0}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 grade(vec3 c,vec2 uv){
  vec3 r=vec3(dot(c,vec3(p_red_red,p_red_green,p_red_blue))+p_red_constant,dot(c,vec3(p_green_red,p_green_green,p_green_blue))+p_green_constant,dot(c,vec3(p_blue_red,p_blue_green,p_blue_blue))+p_blue_constant);
  if(p_monochrome==1)r=r.rrr;if(p_preserve_luminosity==1&&p_monochrome==0){r+=luma(c)-luma(r);r=toSrgb(fit(toLin(r),top_(toLin(c))));}return max(r,0.);}

/*! {"id":"black_white","name":"Black & White","desc":"Monochrome with control over how bright each colour becomes, plus toning","tags":"monochrome noir grayscale desaturate sepia selenium mono","params":{"reds":{"type":"float","default":45,"min":-200,"max":300,"desc":"Brightness of each colour in percent"},"yellows":{"type":"float","default":65,"min":-200,"max":300},"greens":{"type":"float","default":42,"min":-200,"max":300},"cyans":{"type":"float","default":58,"min":-200,"max":300},"blues":{"type":"float","default":20,"min":-200,"max":300},"magentas":{"type":"float","default":75,"min":-200,"max":300},"contrast":{"type":"float","default":0.15,"min":-1,"max":1},"tint":{"type":"color","default":"#B08D5B"},"tint_amount":{"type":"float","default":0,"min":0,"max":1}},"presets":{"neutral":{"contrast":0},"noir":{"reds":30,"yellows":50,"greens":25,"cyans":35,"blues":5,"magentas":45,"contrast":0.7},"red_filter":{"reds":115,"yellows":105,"greens":25,"cyans":-15,"blues":-35,"magentas":95,"contrast":0.3},"green_filter":{"reds":18,"yellows":80,"greens":85,"cyans":60,"blues":8,"magentas":20,"contrast":0.2},"soft_portrait":{"reds":75,"yellows":78,"greens":45,"cyans":55,"blues":25,"magentas":80,"contrast":-0.08},"sepia":{"tint":"#A9793F","tint_amount":0.75,"contrast":0.1},"selenium":{"tint":"#6E5A78","tint_amount":0.45,"contrast":0.35},"cyanotype":{"tint":"#2C6E9E","tint_amount":0.95,"contrast":0.2},"platinum":{"tint":"#8F8371","tint_amount":0.4,"contrast":-0.1}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){
  c=max(c,0.);float m=min(c.r,min(c.g,c.b));vec3 d=c-m;float y=min(d.r,d.g),n=min(d.g,d.b),g=min(d.r,d.b);
  float v=m+((d.r-y-g)*p_reds+(d.g-y-n)*p_greens+(d.b-n-g)*p_blues+y*p_yellows+n*p_cyans+g*p_magentas)*.01;
  v=sc(vec3(max(v,0.)),p_contrast,.42).r;if(p_tint_amount<=0.)return vec3(v);
  vec3 o=toLab(vec3(v));vec2 t=toLab(p_tint.rgb).yz;float L=sat(o.x);o.yz+=t*p_tint_amount*smoothstep(0.,.35,L)*(1.-smoothstep(.75,1.02,L)*.85);return fromLab(o,1.);}

/*! {"id":"split_toning","name":"Split Toning","desc":"One colour in the shadows and another in the highlights","tags":"tone shadows highlights tint creative","params":{"shadows":{"type":"color","default":"#1F6F8C"},"shadows_amount":{"type":"float","default":0.5,"min":0,"max":1},"highlights":{"type":"color","default":"#E8A85C"},"highlights_amount":{"type":"float","default":0.45,"min":0,"max":1},"balance":{"type":"float","default":0,"min":-1,"max":1,"desc":"Minus gives the shadow colour more room, plus the highlight colour"},"protect_skin":{"type":"float","default":0.3,"min":0,"max":1}},"presets":{"teal_gold":{},"blue_cream":{"shadows":"#3A55A0","highlights":"#F0D9A8"},"green_magenta":{"shadows":"#2E7A55","highlights":"#E59BB8"},"purple_orange":{"shadows":"#5A3E9A","highlights":"#F0A050"},"sepia_print":{"shadows":"#5B3A1E","highlights":"#E6C48A","shadows_amount":0.4},"cold_steel":{"shadows":"#2B4C78","highlights":"#A9C7DC","highlights_amount":0.35}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c);float L=sat(o.x),p=.55-p_balance*.3,h=smoothstep(p-.32,p+.36,L),s=1.-h;
  vec2 a=toLab(p_shadows.rgb).yz,b=toLab(p_highlights.rgb).yz;float k=1.-p_protect_skin*skinMask(c);
  o.yz+=k*(a*p_shadows_amount*.62*s*smoothstep(0.,.22,L)+b*p_highlights_amount*.62*h*(1.-.7*smoothstep(.86,1.,L)));return fromLab(o,top_(toLin(c)));}

/*! {"id":"color_grading","name":"Colour Grading","desc":"Hue, saturation and brightness for shadows, midtones, highlights and everything","tags":"3-way lightroom grading wheels tint global","params":{"shadows_hue":{"type":"float","default":210,"min":0,"max":360},"shadows_sat":{"type":"float","default":0,"min":0,"max":100},"shadows_lum":{"type":"float","default":0,"min":-100,"max":100},"midtones_hue":{"type":"float","default":40,"min":0,"max":360},"midtones_sat":{"type":"float","default":0,"min":0,"max":100},"midtones_lum":{"type":"float","default":0,"min":-100,"max":100},"highlights_hue":{"type":"float","default":45,"min":0,"max":360},"highlights_sat":{"type":"float","default":0,"min":0,"max":100},"highlights_lum":{"type":"float","default":0,"min":-100,"max":100},"global_hue":{"type":"float","default":30,"min":0,"max":360},"global_sat":{"type":"float","default":0,"min":0,"max":100},"global_lum":{"type":"float","default":0,"min":-100,"max":100},"blending":{"type":"float","default":50,"min":0,"max":100,"desc":"Overlap between the ranges"},"balance":{"type":"float","default":0,"min":-100,"max":100,"desc":"Plus favours highlights"}},"neutral":true,"presets":{"blockbuster":{"shadows_hue":195,"shadows_sat":38,"highlights_hue":38,"highlights_sat":26,"midtones_hue":28,"midtones_sat":8},"dusk":{"shadows_hue":255,"shadows_sat":34,"highlights_hue":22,"highlights_sat":32,"shadows_lum":6},"emerald":{"shadows_hue":160,"shadows_sat":30,"highlights_hue":52,"highlights_sat":20},"vintage_rose":{"shadows_hue":230,"shadows_sat":18,"highlights_hue":345,"highlights_sat":22,"shadows_lum":20},"honey":{"global_hue":42,"global_sat":20,"shadows_hue":25,"shadows_sat":16}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec2 tint(float h,float s){vec2 t=toLab(hsv2rgb(vec3(h/360.,1.,.85))).yz;return normalize(t+1e-6)*s*.0011;}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c);float L=sat(o.x),b=p_balance*.0025,w=mix(.08,.45,p_blending*.01),lo=1.-smoothstep(.42-b-w,.42-b+w,L),hi=smoothstep(.7-b-w,.7-b+w,L),md=max(1.-lo-hi,0.);
  o.yz+=(tint(p_shadows_hue,p_shadows_sat)*lo+tint(p_midtones_hue,p_midtones_sat)*md+tint(p_highlights_hue,p_highlights_sat)*hi*(1.-.6*smoothstep(.9,1.,L))+tint(p_global_hue,p_global_sat))*smoothstep(0.,.2,L);
  float e=(p_shadows_lum*lo*.9+p_midtones_lum*md+p_highlights_lum*hi*.7+p_global_lum)*.01;o*=exp2(e*1.2/3.);o.x+=max(p_shadows_lum*lo,0.)*.0008;return fromLab(o,top_(toLin(c)));}

/*! {"id":"duotone","name":"Duotone","desc":"Two colours: one for the darks, one for the lights","tags":"two color spotify tint map black white","params":{"shadows":{"type":"color","default":"#1B1464"},"highlights":{"type":"color","default":"#FF9E7A"},"contrast":{"type":"float","default":0.2,"min":-1,"max":1},"amount":{"type":"float","default":1,"min":0,"max":1}},"presets":{"spotify":{"shadows":"#191414","highlights":"#1ED760","contrast":0.3},"blue_pink":{"shadows":"#1E2A78","highlights":"#FF8FB1"},"violet_yellow":{"shadows":"#3B0F70","highlights":"#FFE66D"},"red_cream":{"shadows":"#7A0C1D","highlights":"#FFF1D6"},"teal_sand":{"shadows":"#0B3C49","highlights":"#F4D9A8"},"ink":{"shadows":"#101820","highlights":"#F2F2EC"}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){float y=sat(sc(vec3(luma(c)),p_contrast,.42).r);vec3 r=fromLab(mix(toLab(p_shadows.rgb),toLab(p_highlights.rgb),y),1.);return mix(c,r,p_amount);}

/*! {"id":"tritone","name":"Tritone","desc":"Three colours for darks, midtones and lights","tags":"three color toning sepia toner","params":{"shadows":{"type":"color","default":"#14213D"},"midtones":{"type":"color","default":"#C1666B"},"highlights":{"type":"color","default":"#FDF0D5"},"midpoint":{"type":"float","default":0.5,"min":0.1,"max":0.9},"contrast":{"type":"float","default":0.1,"min":-1,"max":1},"amount":{"type":"float","default":1,"min":0,"max":1}},"presets":{"sepia":{"shadows":"#20130A","midtones":"#93683C","highlights":"#F6E7C8"},"sunset":{"shadows":"#2A0A3A","midtones":"#E0475B","highlights":"#FFD79A"},"forest":{"shadows":"#0C1C17","midtones":"#4F8A5B","highlights":"#EAF2CF"},"chrome":{"shadows":"#0B0D12","midtones":"#6F7C8C","highlights":"#F3F7FA"},"gold":{"shadows":"#1A0F05","midtones":"#B27A1F","highlights":"#FFF0B8"}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){
  float y=sat(sc(vec3(luma(c)),p_contrast,.42).r),m=p_midpoint;vec3 a=toLab(p_shadows.rgb),b=toLab(p_midtones.rgb),d=toLab(p_highlights.rgb);
  float t=y<m?.5*y/m:.5+.5*(y-m)/(1.-m);vec3 q=mix(mix(a,b,sat(t*2.)),mix(b,d,sat(t*2.-1.)),smoothstep(.35,.65,t));return mix(c,fromLab(q,1.),p_amount);}

/*! {"id":"gradient_map","name":"Gradient Map","desc":"Replace brightness with a colour gradient of up to five colours","tags":"thermal heatmap synthwave colorama recolor","params":{"color1":{"type":"color","default":"#0D0221","desc":"Darkest"},"color2":{"type":"color","default":"#541388"},"color3":{"type":"color","default":"#D90368"},"color4":{"type":"color","default":"#FB8B24"},"color5":{"type":"color","default":"#FFF3B0","desc":"Lightest"},"stops":{"type":"int","default":5,"min":2,"max":5,"desc":"How many of the colours are used"},"contrast":{"type":"float","default":0.1,"min":-1,"max":1},"offset":{"type":"float","default":0,"min":-1,"max":1,"desc":"Slides the gradient"},"cycle":{"type":"float","default":0,"min":-2,"max":2,"desc":"Moves the gradient over time, loops per second"},"reverse":{"type":"bool","default":false},"amount":{"type":"float","default":1,"min":0,"max":1},"keep_luma":{"type":"float","default":0,"min":0,"max":1,"desc":"Keep the picture's own brightness"}},"presets":{"thermal":{"color1":"#00001A","color2":"#3A00A8","color3":"#E0218A","color4":"#FF9A00","color5":"#FFFFE0"},"synthwave":{"color1":"#0B0033","color2":"#370031","color3":"#D4145A","color4":"#FF5E78","color5":"#7DF9FF"},"gold":{"color1":"#120A02","color2":"#4E2A07","color3":"#A8691C","color4":"#E9B949","color5":"#FFF6D5"},"ice":{"color1":"#03071E","color2":"#0B3866","color3":"#2E86AB","color4":"#94D2E6","color5":"#FFFFFF"},"toxic":{"color1":"#04110A","color2":"#0B3D20","color3":"#25A244","color4":"#B9FF38","color5":"#FBFFE0"},"peach":{"color1":"#2B1B2E","color2":"#7A3B52","color3":"#D97B66","color4":"#F7C59F","color5":"#FFF4E6"},"psychedelic":{"cycle":0.25,"contrast":0.2,"color1":"#FF006E","color2":"#FB5607","color3":"#FFBE0B","color4":"#3A86FF","color5":"#FF006E"}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){
  vec3 k[5]=vec3[5](toLab(p_color1.rgb),toLab(p_color2.rgb),toLab(p_color3.rgb),toLab(p_color4.rgb),toLab(p_color5.rgb));
  float y=sat(sc(vec3(luma(c)),p_contrast,.42).r);if(p_reverse==1)y=1.-y;y+=p_offset;if(p_cycle!=0.)y=fract(y+p_cycle*time);y=sat(y)*float(p_stops-1);
  int i=int(min(floor(y),float(p_stops-2)));vec3 q=mix(k[i],k[i+1],y-float(i));q.x=mix(q.x,toLab(c).x,p_keep_luma);return mix(c,fromLab(q,1.),p_amount);}

/*! {"id":"photo_filter","name":"Photo Filter","desc":"A coloured glass filter in front of the lens","tags":"warming cooling 85 80 81 lens gel","params":{"color":{"type":"color","default":"#EC8A00"},"density":{"type":"float","default":0.35,"min":0,"max":1},"preserve_luminosity":{"type":"bool","default":true}},"presets":{"warming_85":{"color":"#EC8A00","density":0.35},"warming_81":{"color":"#EBB113","density":0.28},"cooling_80":{"color":"#006DFF","density":0.3},"cooling_82":{"color":"#00B5FF","density":0.25},"sepia":{"color":"#AC7A33","density":0.6},"underwater":{"color":"#00C2B1","density":0.5},"rose":{"color":"#E84A78","density":0.25},"sunset_grad":{"color":"#FF5A1F","density":0.4}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 grade(vec3 c,vec2 uv){
  vec3 l=toLin(c),f=toLin(p_color.rgb),g=f/max(max(f.r,max(f.g,f.b)),1e-3);vec3 r=l*mix(vec3(1),g,p_density);
  if(p_preserve_luminosity==1)r*=dot(l,vec3(.2126,.7152,.0722))/max(dot(r,vec3(.2126,.7152,.0722)),1e-5);return toSrgb(fit(r,top_(l)));}

/*! {"id":"colorize","name":"Colorize","desc":"One hue over the whole picture, brightness kept","tags":"tint monochrome hue single colour wash","params":{"color":{"type":"color","default":"#3E7CB1"},"strength":{"type":"float","default":0.8,"min":0,"max":1,"desc":"Colour strength"},"amount":{"type":"float","default":1,"min":0,"max":1,"desc":"Mix with the original colours"},"lightness":{"type":"float","default":0,"min":-1,"max":1}},"presets":{"blueprint":{"color":"#2A6FDB","strength":1},"sepia":{"color":"#A8743A","strength":0.7},"night_green":{"color":"#2FA36B","strength":0.9,"lightness":-0.15},"rose":{"color":"#D9668A","strength":0.7},"amber":{"color":"#E0912F","strength":0.95}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 grade(vec3 c,vec2 uv){vec3 o=vec3(toLab(c).x,0.,0.);float L=sat(o.x);o.yz=toLab(p_color.rgb).yz*p_strength*smoothstep(0.,.45,L)*(1.-.75*smoothstep(.7,1.,L));
  o.x+=p_lightness*.4*(p_lightness>0.?1.-L:L);vec3 r=fromLab(o,top_(toLin(c)));return mix(c,r,p_amount);}

/*! {"id":"selective_color","name":"Selective Colour","desc":"Add or remove cyan, magenta, yellow and black inside one colour range; stack several","tags":"cmyk photoshop reds yellows whites neutrals blacks","params":{"range":{"type":"enum","options":["reds","yellows","greens","cyans","blues","magentas","whites","neutrals","blacks"],"default":"reds"},"cyan":{"type":"float","default":0,"min":-100,"max":100},"magenta":{"type":"float","default":0,"min":-100,"max":100},"yellow":{"type":"float","default":0,"min":-100,"max":100},"black":{"type":"float","default":0,"min":-100,"max":100},"method":{"type":"enum","options":["relative","absolute"],"default":"relative"}},"neutral":true,"presets":{"calmer_red_skin":{"range":"reds","cyan":18,"magenta":-10,"black":-6},"clean_whites":{"range":"whites","yellow":-40,"black":-12},"teal_blacks":{"range":"blacks","cyan":22,"yellow":-14},"deeper_blacks":{"range":"blacks","black":22},"emerald_greens":{"range":"greens","cyan":50,"yellow":-15,"black":18},"warm_neutrals":{"range":"neutrals","cyan":-10,"yellow":12}}} */
vec3 grade(vec3 c,vec2 uv){
  vec3 q=sat(c);float M=max(q.r,max(q.g,q.b)),m=min(q.r,min(q.g,q.b)),d=q.r+q.g+q.b-M-m,s=0.;
  if(p_range==0)s=q.r==M?M-d:0.;else if(p_range==1)s=q.b==m?d-m:0.;else if(p_range==2)s=q.g==M?M-d:0.;else if(p_range==3)s=q.r==m?d-m:0.;else if(p_range==4)s=q.b==M?M-d:0.;else if(p_range==5)s=q.g==m?d-m:0.;
  else if(p_range==6)s=max(m-.5,0.)*2.;else if(p_range==7)s=1.-(abs(M-.5)+abs(m-.5));else s=max(.5-M,0.)*2.;
  vec3 a=vec3(p_cyan,p_magenta,p_yellow)*.01;float k=p_black*.01;vec3 r=(-1.-a)*k-a;if(p_method==0)r*=1.-q;return c+clamp(r,-q,1.-q)*s;}

/*! {"id":"color_replace","name":"Replace Colour","desc":"Turn one colour into another and keep the shading","tags":"change color to color swap recolor hue","params":{"from":{"type":"color","default":"#1D7FC4"},"to":{"type":"color","default":"#E2572B"},"tolerance":{"type":"float","default":28,"min":1,"max":180,"desc":"Hue range in degrees"},"softness":{"type":"float","default":22,"min":0,"max":90,"desc":"Soft edge of the range in degrees"},"min_saturation":{"type":"float","default":0.2,"min":0,"max":1,"desc":"Ignore colours weaker than this"},"match_brightness":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Also move brightness towards the new colour"},"show_mask":{"type":"bool","default":false}},"presets":{"blue_to_red":{},"green_to_autumn":{"from":"#7FA03A","to":"#D9862B","tolerance":40,"min_saturation":0.12},"magenta_to_teal":{"from":"#D8309A","to":"#17A6A0"},"red_to_blue":{"from":"#C8322B","to":"#2B5FC8","tolerance":20}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float hueDist(float a,float b){float d=abs(a-b);return min(d,360.-d);} // degrees
float hueOf(vec2 ab){float h=degrees(atan(ab.y,ab.x));return h<0.?h+360.:h;}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c),f=toLab(p_from.rgb),t=toLab(p_to.rgb);float C=length(o.yz),Cf=length(f.yz),mc=p_min_saturation*.2;
  float k=(1.-smoothstep(p_tolerance,p_tolerance+p_softness+.5,hueDist(hueOf(o.yz),hueOf(f.yz))))*smoothstep(mc*.45,mc+.012,C);if(p_show_mask==1)return vec3(k);
  float dh=mod(hueOf(o.yz)-hueOf(f.yz)+540.,360.)-180.,a=radians(hueOf(t.yz)+dh*.35);vec3 r=vec3(o.x+(t.x-f.x)*p_match_brightness*sat(C/max(Cf,.02)),vec2(cos(a),sin(a))*C*mix(1.,length(t.yz)/max(Cf,.02),.8));
  return mix(c,fromLab(r,top_(toLin(c))),k);}

/*! {"id":"leave_color","name":"Leave Colour","desc":"Keep one colour and turn the rest black and white","tags":"color pop splash selective isolate color pass sin city","params":{"color":{"type":"color","default":"#1D7FC4","desc":"Colour to keep"},"tolerance":{"type":"float","default":26,"min":1,"max":180,"desc":"Hue range in degrees"},"softness":{"type":"float","default":18,"min":0,"max":90},"min_saturation":{"type":"float","default":0.2,"min":0,"max":1},"background":{"type":"float","default":0,"min":0,"max":1,"desc":"Saturation of everything else"},"boost":{"type":"float","default":1.15,"min":0,"max":3,"desc":"Saturation of the kept colour"},"invert":{"type":"bool","default":false,"desc":"Remove the colour instead"},"show_mask":{"type":"bool","default":false}},"presets":{"blue":{},"red":{"color":"#C8322B","tolerance":24},"skin":{"color":"#D49A7A","tolerance":24,"min_saturation":0.12},"green":{"color":"#7FA03A","tolerance":34,"min_saturation":0.12},"pink":{"color":"#D8309A"},"yellow":{"color":"#E5C32E","tolerance":18}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float hueDist(float a,float b){float d=abs(a-b);return min(d,360.-d);} // degrees
float hueOf(vec2 ab){float h=degrees(atan(ab.y,ab.x));return h<0.?h+360.:h;}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c);float C=length(o.yz),mc=p_min_saturation*.2,k=(1.-smoothstep(p_tolerance,p_tolerance+p_softness+.5,hueDist(hueOf(o.yz),hueOf(toLab(p_color.rgb).yz))))*smoothstep(mc*.45,mc+.012,C);
  if(p_invert==1)k=1.-k;if(p_show_mask==1)return vec3(k);o.yz*=mix(p_background,p_boost,k);return fromLab(o,top_(toLin(c)));}

/*! {"id":"invert","name":"Invert","desc":"Negative of the picture, or of one channel","tags":"negative x-ray reverse","params":{"channel":{"type":"enum","options":["rgb","luma","red","green","blue","color"],"default":"rgb"},"amount":{"type":"float","default":1,"min":0,"max":1}},"presets":{"negative":{"channel":"rgb"},"lights_only":{"channel":"luma"},"colors_only":{"channel":"color"}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 grade(vec3 c,vec2 uv){vec3 r=c;
  if(p_channel==0)r=1.-c;else if(p_channel==1){vec3 o=toLab(c);o.x=1.-o.x*.98;r=fromLab(o,1.);}else if(p_channel<5)r[p_channel-2]=1.-c[p_channel-2];else{vec3 o=toLab(c);o.yz=-o.yz;r=fromLab(o,1.);}
  return mix(c,r,p_amount);}

/*! {"id":"posterize","name":"Posterize","desc":"Few flat tones, like a screen print","tags":"levels quantize poster pop art flat","params":{"levels":{"type":"int","default":5,"min":2,"max":32},"mode":{"type":"enum","options":["luma","rgb"],"default":"luma","desc":"luma keeps hues clean, rgb gives the classic colour shifts"},"smoothness":{"type":"float","default":0.12,"min":0,"max":1,"desc":"Softens the steps"},"saturation":{"type":"float","default":1.15,"min":0,"max":2}},"presets":{"poster":{"levels":4,"saturation":1.4},"pop_art":{"levels":3,"mode":"rgb","saturation":1.5},"subtle":{"levels":9,"smoothness":0.4,"saturation":1},"silk":{"levels":6,"smoothness":0.6}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float q(float x,float n){x*=n-1.;float f=fract(x),w=max(p_smoothness*.5,fwidth(x)*.6);w=min(w,.5);return (floor(x)+smoothstep(.5-w,.5+w,f))/(n-1.);}
vec3 grade(vec3 c,vec2 uv){c=sat(c);float n=float(p_levels);
  if(p_mode==1)c=vec3(q(c.r,n),q(c.g,n),q(c.b,n));else{float y=luma(c),t=q(y,n);c=mix(vec3(t),c*t/max(y,.004),smoothstep(0.,.05,y));}
  vec3 o=toLab(c);o.yz*=p_saturation;return fromLab(o,1.);}

/*! {"id":"threshold","name":"Threshold","desc":"Pure two-colour picture, split by brightness","tags":"stamp stencil black white bitmap photocopy","params":{"level":{"type":"float","default":0.45,"min":0,"max":1},"softness":{"type":"float","default":0.02,"min":0,"max":0.5},"adaptive":{"type":"float","default":0,"min":0,"max":1,"desc":"Compare with the neighbourhood: keeps detail in dark and bright areas"},"radius":{"type":"float","default":80,"min":2,"max":600,"unit":"px","desc":"Neighbourhood size for adaptive"},"dark":{"type":"color","default":"#111111"},"light":{"type":"color","default":"#F5F5F0"}},"inputs":{"near_":{"op":"blur","radius":"radius"}},"presets":{"photocopy":{"adaptive":0.85,"softness":0.06,"radius":70,"level":0.47},"stencil":{"dark":"#D7263D","light":"#FFF6E5"},"night":{"level":0.6},"blueprint":{"dark":"#0B3D91","light":"#EAF2FF","adaptive":0.7}}} */
vec3 grade(vec3 c,vec2 uv){float y=luma(c),n=luma(unpre(texture(near_,uv)).rgb),t=mix(p_level,n+(p_level-.5)*.35,p_adaptive),w=max(p_softness,fwidth(y)*.7);
  return mix(p_dark.rgb,p_light.rgb,smoothstep(t-w,t+w+1e-4,y));}

/*! {"id":"solarize","name":"Solarize","desc":"Partly reversed tones, the darkroom accident of Man Ray","tags":"sabattier darkroom invert highlights","params":{"threshold":{"type":"float","default":0.5,"min":0,"max":1,"desc":"Tones above this flip"},"amount":{"type":"float","default":1,"min":0,"max":1},"monochrome":{"type":"bool","default":false},"contrast":{"type":"float","default":0.3,"min":-1,"max":1}},"presets":{"silver":{"monochrome":true,"threshold":0.45,"contrast":0.5},"psychedelic":{"threshold":0.35,"contrast":0.5},"gentle":{"amount":0.45,"threshold":0.6,"contrast":0}}} */
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){vec3 q=sat(c);if(p_monochrome==1)q=vec3(luma(q));float t=max(p_threshold,.02);
  vec3 a=q/t,b=1.-(q-t)/max(1.-t,.02),r=mix(a,b,smoothstep(t-.03,t+.03,q));r=sc(sat(r)*.95,p_contrast,.45);return mix(c,r,p_amount);}

/*! {"id":"false_color","name":"False Colour","desc":"Colours show exposure: check skin, clipping and black levels","tags":"exposure tool monitor ire el zone heatmap zebra","params":{"mode":{"type":"enum","options":["exposure","el_zone","heat","zebra"],"default":"exposure","desc":"exposure: blue crushed, green 18% grey, pink skin, yellow near clip, red clipped"},"exposure":{"type":"float","default":0,"min":-4,"max":4,"desc":"Stops, to test before grading"},"zebra_level":{"type":"float","default":0.95,"min":0.3,"max":1},"legend":{"type":"bool","default":true,"desc":"Scale along the bottom edge"},"amount":{"type":"float","default":1,"min":0,"max":1}},"presets":{"arri":{},"el_zone":{"mode":"el_zone"},"heatmap":{"mode":"heat"},"zebra":{"mode":"zebra","zebra_level":0.85,"legend":false}}} */
vec3 heat(float x){x=sat(x);return sat(vec3(1.5)-abs(4.*x-vec3(3.,2.,1.)))*mix(.35,1.,smoothstep(0.,.12,x));}
vec3 map(float y,vec2 uv){vec3 g=vec3(y*.85);
  if(p_mode==0){if(y<.025)return vec3(.45,.1,.75);if(y<.06)return vec3(.1,.25,.9);if(y>.38&&y<.44)return vec3(.2,.7,.25);if(y>.52&&y<.58)return vec3(.95,.55,.65);if(y>.99)return vec3(.92,.08,.08);if(y>.94)return vec3(.98,.88,.15);return g;}
  if(p_mode==1){float e=floor(log2(max(toLin(vec3(y)).r,1e-5)/.18)*2.+.5)*.5;if(abs(e)<.26)return vec3(.5);if(e>=2.4)return vec3(1);if(e<=-6.)return vec3(0);
    return e>0.?(e<.75?vec3(.45,.75,.35):e<1.25?vec3(.2,.6,.2):e<1.75?vec3(.95,.9,.2):e<2.2?vec3(.95,.55,.1):vec3(.85,.1,.1)):(e>-.75?vec3(.45,.75,.85):e>-1.25?vec3(.15,.6,.85):e>-2.25?vec3(.1,.35,.8):e>-3.25?vec3(.35,.2,.75):e>-4.25?vec3(.5,.1,.6):vec3(.25,.05,.3));}
  return heat(y);}
vec3 grade(vec3 c,vec2 uv){float y=luma(toSrgb(max(toLin(c),0.)*exp2(p_exposure)));vec3 r;
  if(p_mode==3){float s=step(.5,fract((gl_FragCoord.x+gl_FragCoord.y)/(14.*uscale)+time*.8));r=y>=p_zebra_level?mix(c,vec3(s),.85):c;}else r=map(y,uv);
  if(p_legend==1&&p_mode!=3){float h=26.*uscale/res.y;if(uv.y>1.-h){r=map(uv.x,uv);if(uv.y<1.-h*.92)r=vec3(0);}}return mix(c,r,p_amount);}

/*! {"id":"color_warmth","name":"Warmth","desc":"Warm or cool the mood, strongest in the lights, skin stays natural","tags":"warm cool golden hour sunset cosy winter temperature","params":{"amount":{"type":"float","default":0.45,"min":-1,"max":1,"desc":"Plus is warm, minus is cool"},"highlights":{"type":"float","default":0.5,"min":0,"max":1,"desc":"How much of it goes into the highlights"},"glow":{"type":"float","default":0.15,"min":0,"max":1,"desc":"Slight brightness and richness that follows the warmth"}},"presets":{"golden_hour":{"amount":0.6,"highlights":0.7,"glow":0.4},"sunset":{"amount":0.95,"highlights":0.45,"glow":0.35},"cosy":{"amount":0.4,"highlights":0.2,"glow":0.1},"overcast":{"amount":-0.3,"highlights":0.3,"glow":0},"winter":{"amount":-0.65,"highlights":0.7,"glow":0.1}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 dayLMS(float m,float g){ // Bradford cone response of daylight at mired m, g = green/magenta
  float t=1e6/clamp(m,40.,250.),x=t<=7000.?.244063+99.11/t+2.9678e6/(t*t)-4.607e9/(t*t*t):.23704+247.48/t+1.9018e6/(t*t)-2.0064e9/(t*t*t),y=-3.*x*x+2.87*x-.275;
  x+=g*.012;y-=g*.034;return mat3(.8951,-.7502,.0389,.2664,1.7135,-.0685,-.1614,.0367,1.0296)*vec3(x/y,1.,(1.-x-y)/y);}
vec3 wb(vec3 l,float t,float g){ // linear RGB; t warm(+)/cool(-), g magenta(+)/green(-), both -1..1
  vec3 k=dayLMS(153.8+t*95.,g)/dayLMS(153.8,0.);
  return mat3(2.538448,-.146,-.042288,-1.293482,1.116622,-.07159,-.040243,-.022328,1.022507)*(k*(mat3(.422658,.055691,.021379,.491357,.961556,.087644,.027364,.023189,.980743)*l));}
vec3 grade(vec3 c,vec2 uv){
  vec3 l=toLin(c);float hdr=top_(l),y=luma(c),w=mix(1.,smoothstep(.05,.8,y)*1.25,p_highlights);vec3 r=wb(l,p_amount*.75*w,abs(p_amount)*.05*w);
  vec3 o=lin2oklab(r);o.yz*=1.+p_glow*.4*abs(p_amount);o.x+=p_glow*abs(p_amount)*.05*sin(PI*sat(o.x));return toSrgb(fit(oklab2lin(o),hdr*1.02));}

/*! {"id":"teal_orange","name":"Teal & Orange","desc":"The blockbuster look: warm skin against teal shadows","tags":"cinematic hollywood blockbuster complementary","params":{"amount":{"type":"float","default":0.6,"min":0,"max":1},"shadows":{"type":"float","default":0.5,"min":0,"max":1,"desc":"Teal in the dark areas"},"highlights":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Warmth in the bright areas"},"protect_skin":{"type":"float","default":0.6,"min":0,"max":1},"contrast":{"type":"float","default":0.18,"min":-1,"max":1}},"presets":{"subtle":{"amount":0.35,"shadows":0.3,"highlights":0.2,"contrast":0.08},"blockbuster":{"amount":0.8,"shadows":0.75,"highlights":0.5,"contrast":0.3},"desert":{"amount":0.7,"shadows":0.35,"highlights":0.8,"contrast":0.2},"cold_teal":{"amount":0.75,"shadows":0.95,"highlights":0.05,"contrast":0.2}}} */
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
vec3 grade(vec3 c,vec2 uv){
  float k=skinMask(c),hdr=top_(toLin(c));vec3 o=toLab(sc(c,p_contrast,.42));float L=sat(o.x),C=length(o.yz);
  vec2 wa=vec2(cos(radians(57.)),sin(radians(57.))),te=vec2(cos(radians(212.)),sin(radians(212.)));float s=C>1e-5?dot(o.yz/C,wa):0.;
  vec2 t=mix(te,wa,smoothstep(-.35,.45,s))*C*mix(1.,.9,smoothstep(.2,-.4,s));o.yz=mix(o.yz,t,p_amount*.72*(1.-p_protect_skin*k*.8));
  float g=1.-.75*p_protect_skin*k;o.yz+=te*.055*p_shadows*(1.-smoothstep(.12,.68,L))*smoothstep(0.,.25,L)*g+wa*.05*p_highlights*smoothstep(.45,.9,L)*(1.-.5*smoothstep(.92,1.,L))*g;return fromLab(o,hdr);}

/*! {"id":"bleach_bypass","name":"Bleach Bypass","desc":"Silver left in the print: hard contrast, little colour","tags":"skip bleach silver retention saving private ryan gritty","params":{"amount":{"type":"float","default":0.7,"min":0,"max":1},"saturation":{"type":"float","default":0.55,"min":0,"max":1},"contrast":{"type":"float","default":0.5,"min":0,"max":1},"cool":{"type":"float","default":0.15,"min":0,"max":1,"desc":"Slight steel tint"}},"presets":{"subtle":{"amount":0.4,"saturation":0.7,"contrast":0.3},"war_film":{"amount":0.9,"saturation":0.4,"contrast":0.6,"cool":0.25},"extreme":{"amount":1,"saturation":0.2,"contrast":0.9,"cool":0.1}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 grade(vec3 c,vec2 uv){
  float y=luma(sat(c));vec3 b=vec3(y),q=sat(c),h=mix(2.*q*b,1.-2.*(1.-q)*(1.-b),smoothstep(.42,.58,y));
  vec3 r=mix(q,h,mix(.45,1.,p_contrast));vec3 o=toLab(r);o.yz*=p_saturation;float L=sat(o.x);o.yz+=vec2(-.35,-.94)*.03*p_cool*sin(PI*L);o.x+=.015*p_contrast*(1.-L)*(1.-L);return mix(c,fromLab(o,1.),p_amount);}

/*! {"id":"cross_process","name":"Cross Process","desc":"Film developed in the wrong chemistry: shifted, contrasty colour","tags":"xpro lomo e6 c41 lomography fashion","params":{"process":{"type":"enum","options":["slide_in_c41","negative_in_e6","lomo"],"default":"slide_in_c41"},"amount":{"type":"float","default":0.7,"min":0,"max":1},"contrast":{"type":"float","default":0.25,"min":0,"max":1}},"presets":{"slide_in_c41":{},"negative_in_e6":{"process":"negative_in_e6"},"lomo":{"process":"lomo","amount":0.8,"contrast":0.4},"faint":{"amount":0.35,"contrast":0.1}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 s3(vec3 x,vec3 lo,vec3 hi,vec3 g){return lo+(hi-lo)*pow(sat(x),g);}
vec3 grade(vec3 c,vec2 uv){vec3 q=sat(c),r;
  if(p_process==0){r=vec3(sc(q,.42,.5).r,sc(q,.3,.46).g,0.);r.b=.11+.72*q.b;r.g=r.g*.98+.025;}
  else if(p_process==1){r=s3(q,vec3(.09,.03,.02),vec3(1.,.93,.86),vec3(.92,1.08,1.02));r.b=mix(r.b,sc(q,.25,.55).b,.4);r.r+=.02;}
  else{r=vec3(sc(q,.6,.5).r,sc(q,.45,.48).g,sc(q,-.12,.5).b);r=mix(vec3(luma(r)),r,1.2);}
  r=sc(r,p_contrast*.6,.45);return mix(c,toSrgb(fit(toLin(r),1.)),p_amount);}

/*! {"id":"technicolor","name":"Technicolor","desc":"Dye-transfer colour from two or three separate negatives","tags":"two strip three strip 1930s vintage hollywood saturated","params":{"process":{"type":"enum","options":["three_strip","two_strip"],"default":"three_strip"},"amount":{"type":"float","default":0.75,"min":0,"max":1},"density":{"type":"float","default":0.5,"min":0,"max":1,"desc":"Depth of the dyes"}},"presets":{"musical_1939":{"process":"three_strip","amount":0.85,"density":0.6},"two_strip_1929":{"process":"two_strip","amount":0.95,"density":0.4},"pastel_print":{"process":"three_strip","amount":0.5,"density":0.2}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec3 grade(vec3 c,vec2 uv){vec3 q=sat(c),r;
  if(p_process==0){vec3 m=1.-sat(q-(q.gbr+q.brg)*.5);r=q*vec3(m.g*m.b,m.r*m.b,m.r*m.g);r=mix(r,r*r*(3.-2.*r),.35);r*=1.12;}
  else{float a=q.r,b=dot(q,vec3(0.,.62,.38));r=vec3(a,mix(b,a,.12),mix(b,a,.06)*.93);r=mix(r,r*r*(3.-2.*r),.3);r=mix(vec3(luma(r)),r,1.25)*vec3(1.03,1.,.95);}
  vec3 o=toLab(max(r,0.)),s=toLab(q);float C=length(o.yz),k=skinMask(c);o.x-=p_density*C*.32*(1.-.5*k);o.yz*=1.+p_density*.18*(1.-k);o.yz=mix(o.yz,s.yz*1.12+vec2(.006,0.),k*.68);o.x=mix(o.x,s.x,k*.4);return mix(c,fromLab(o,1.),p_amount);}

/*! {"id":"day_for_night","name":"Day for Night","desc":"Turns daylight footage into moonlit night","tags":"nuit americaine moonlight night","params":{"darkness":{"type":"float","default":1.7,"min":0,"max":4,"desc":"Stops"},"moon":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Strength of the blue moonlight"},"sky":{"type":"float","default":0.55,"min":0,"max":1,"desc":"Extra darkening of bright areas in the upper part"},"lights":{"type":"float","default":0.4,"min":0,"max":1,"desc":"Keep warm, bright spots glowing as lamps"},"contrast":{"type":"float","default":0.4,"min":0,"max":1}},"presets":{"moonlit":{},"deep_night":{"darkness":2.4,"moon":0.7,"sky":0.8,"contrast":0.4},"blue_hour":{"darkness":0.95,"moon":0.65,"sky":0.3,"contrast":0.15},"silver_moon":{"darkness":1.7,"moon":0.25,"contrast":0.5}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){
  vec3 l=max(toLin(c),0.);float y=dot(l,vec3(.2126,.7152,.0722)),rod=dot(l,vec3(.06,.55,.39)),g=toSrgb(vec3(y)).r;
  float sky=smoothstep(.55,.95,g)*(1.-smoothstep(.2,.85,uv.y));float lamp=smoothstep(.72,.98,max(c.r,c.g))*smoothstep(.12,.4,c.r-c.b)*p_lights;
  vec3 n=mix(l,vec3(rod),.72)*mix(vec3(1),vec3(.30,.74,1.62),p_moon);n*=exp2(-p_darkness-sky*p_sky*2.2);
  vec3 r=toSrgb(n)*1.06;r=sc(r,p_contrast,.24);r=max(r,vec3(.006,.012,.026)*p_moon);return mix(r,min(c*vec3(1.05,.92,.7),vec3(1)),lamp);}

/*! {"id":"tone_map","name":"Tone Map","desc":"Film-style display rendering for bright, flat or HDR footage","tags":"aces agx filmic reinhard hable hdr sdr highlight compression","params":{"operator":{"type":"enum","options":["agx","aces","filmic","reinhard","neutral"],"default":"agx"},"exposure":{"type":"float","default":0.7,"min":-5,"max":5,"desc":"Stops, before the curve"},"contrast":{"type":"float","default":0.15,"min":-1,"max":1},"saturation":{"type":"float","default":1.12,"min":0,"max":2},"amount":{"type":"float","default":1,"min":0,"max":1}},"presets":{"agx":{},"aces":{"operator":"aces","exposure":0.3,"contrast":0,"saturation":1},"filmic":{"operator":"filmic","exposure":0.35},"soft_reinhard":{"operator":"reinhard","exposure":0.6,"contrast":0.1},"hdr_to_sdr":{"operator":"neutral","exposure":0,"contrast":0.06,"saturation":1.04}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 agx(vec3 v){v=mat3(.842479,.0423283,.0423756,.0784336,.878469,.0784336,.0792237,.0791661,.879143)*v;v=sat((log2(max(v,1e-10))+12.47393)/16.5);
  vec3 a=v*v,b=a*a;v=15.5*b*a-40.14*b*v+31.96*b-6.868*a*v+.4298*a+.1191*v-.00232;return toLin(sat(v))*0.+pow(sat(mat3(1.19688,-.0528969,-.0529716,-.0980209,1.1519,-.0980434,-.0990297,-.0989612,1.15107)*v),vec3(2.2));}
vec3 aces(vec3 v){v=mat3(.59719,.076,.0284,.35458,.90834,.13383,.04823,.01566,.83777)*v;v=(v*(v+.0245786)-.000090537)/(v*(.983729*v+.432951)+.238081);return sat(mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602)*v);}
vec3 hable(vec3 x){return (x*(.22*x+.03)+.002)/(x*(.22*x+.3)+.06)-.01/.3;}
vec3 pbrNeutral(vec3 c){float p=max(c.r,max(c.g,c.b));if(p<.76)return c;float d=.24,n=1.-d*d/(p+d-.76);c*=n/p;return mix(vec3(n),c,1./(.15*(p-n)+1.));}
vec3 grade(vec3 c,vec2 uv){
  vec3 l=max(toLin(c),0.)*exp2(p_exposure),r;if(p_operator==0)r=agx(l);else if(p_operator==1)r=aces(l*1.4);else if(p_operator==2)r=hable(l*2.6)/hable(vec3(11.2)).r;else if(p_operator==3){float y=dot(l,vec3(.2126,.7152,.0722)),t=y*(1.+y/9.)/(1.+y);r=mix(l*t/max(y,1e-5),l*(1.+l/9.)/(1.+l),.5)*1.15;}else r=pbrNeutral(l);
  r=toSrgb(max(r,0.));r=sc(r,p_contrast,.45);r=mix(vec3(luma(r)),r,p_saturation);return mix(c,toSrgb(fit(toLin(r),1.)),p_amount);}

/*! {"id":"legal_limit","name":"Broadcast Safe","desc":"Soft limits for brightness and colour so nothing clips on air","tags":"video limiter gamut legal clamp broadcast colors","params":{"low":{"type":"float","default":0,"min":0,"max":0.2,"desc":"Darkest allowed level"},"high":{"type":"float","default":0.95,"min":0.5,"max":1,"desc":"Brightest allowed level"},"knee":{"type":"float","default":0.08,"min":0,"max":0.4,"desc":"Soft start before the limit"},"max_saturation":{"type":"float","default":0.9,"min":0.1,"max":1,"desc":"Strongest allowed colour"},"warn":{"type":"bool","default":false,"desc":"Mark limited areas with stripes instead"}},"neutral":true,"presets":{"broadcast":{},"print_safe":{"low":0.04,"high":0.94,"max_saturation":0.8},"web_soft":{"high":1,"knee":0.15,"max_saturation":0.96},"show_problems":{"warn":true}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float lim(float x,float a,float b,float k){k=max(k,1e-3);if(x>b-k)x=b-k+k*(1.-exp(-(x-b+k)/k));if(x<a+k)x=a+k-k*(1.-exp(-(a+k-x)/k));return x;}
vec3 grade(vec3 c,vec2 uv){
  float y=luma(c),n=lim(y,p_low,p_high,p_knee);vec3 r=c+(n-y);r=n+(r-n)*mix(1.,.98,step(.001,abs(n-y)));vec3 d=r-n;
  float M=max(d.r,max(d.g,d.b)),m=min(d.r,min(d.g,d.b)),k=min(1.,min(M>0.?(p_high-n)/M:1.,m<0.?(n-p_low)/-m:1.)),w=max(M-m,0.),t=w>p_max_saturation*.8?p_max_saturation*(1.-.2*exp(-(w-p_max_saturation*.8)/(p_max_saturation*.2)))/w:1.;
  r=n+d*max(min(k,t),0.);if(p_warn==1){float bad=step(.02,max(abs(r.r-c.r),max(abs(r.g-c.g),abs(r.b-c.b)))),s=step(.5,fract((gl_FragCoord.x-gl_FragCoord.y)/(12.*uscale)));return mix(c,mix(vec3(1.,.1,.2),vec3(1),s),bad*.8);}return r;}

/*! {"id":"skin_tone","name":"Skin Tone","desc":"Finds skin and pulls it onto a natural hue, evens it out and brightens it","tags":"portrait complexion vectorscope skin line correct redness beauty","params":{"hue_correct":{"type":"float","default":0.5,"min":0,"max":1,"desc":"Pull towards the natural skin hue"},"hue_offset":{"type":"float","default":0,"min":-30,"max":30,"desc":"Degrees: minus is rosier, plus is more golden"},"evenness":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Reduce blotches and redness"},"saturation":{"type":"float","default":1,"min":0,"max":2},"brightness":{"type":"float","default":0.1,"min":-1,"max":1},"show_mask":{"type":"bool","default":false}},"inputs":{"skn":{"op":"blur","radius":"9","pre":"skinA"}},"presets":{"natural":{},"less_red":{"hue_correct":0.75,"evenness":0.6,"saturation":0.94},"golden_tan":{"hue_offset":10,"saturation":1.22,"brightness":-0.06,"hue_correct":0.6},"porcelain":{"saturation":0.72,"brightness":0.35,"evenness":0.6},"rosy":{"hue_offset":-11,"saturation":1.08,"brightness":0.12}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec4 skinA(vec2 uv){vec4 c=unpre(texture(tex,uv));return vec4(skinMask(c.rgb),0.,0.,1.)*c.a;}
vec3 grade(vec3 c,vec2 uv){
  vec4 m=texture(skn,uv);float k=m.r/max(m.a,.01)*smoothstep(0.,.25,skinMask(c)+.1);if(p_show_mask==1)return mix(vec3(luma(c)*.3),c,k);vec3 o=toLab(c);float h=degrees(atan(o.z,o.y)),C=length(o.yz),t=54.+p_hue_offset;
  float d=(t-h)*p_hue_correct*.8+p_hue_offset*(1.-p_hue_correct*.8);d+=(t-h-d)*p_evenness*.4;C=mix(C,mix(C,.082,.35),p_evenness)*p_saturation;h=radians(h+d);
  o=vec3(o.x+p_brightness*.1*sin(PI*sat(o.x)),vec2(cos(h),sin(h))*C);return mix(c,fromLab(o,top_(toLin(c))),k);}

/*! {"id":"skin_tone_protect","name":"Grade Around Skin","desc":"Changes everything except skin, so people stay natural in a strong grade","tags":"protect skin isolate background grade","params":{"temperature":{"type":"float","default":-30,"min":-100,"max":100},"tint":{"type":"float","default":0,"min":-100,"max":100},"saturation":{"type":"float","default":0.7,"min":0,"max":2},"exposure":{"type":"float","default":-0.25,"min":-3,"max":3},"protect":{"type":"float","default":0.9,"min":0,"max":1},"show_mask":{"type":"bool","default":false}},"inputs":{"skn":{"op":"blur","radius":"12","pre":"skinA"}},"presets":{"cool_world":{},"muted_world":{"temperature":0,"saturation":0.35,"exposure":-0.1},"green_world":{"temperature":-8,"tint":-35,"saturation":0.85},"warm_world":{"temperature":35,"saturation":1.05,"exposure":0},"dark_world":{"temperature":-12,"exposure":-1,"saturation":0.75}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec3 dayLMS(float m,float g){ // Bradford cone response of daylight at mired m, g = green/magenta
  float t=1e6/clamp(m,40.,250.),x=t<=7000.?.244063+99.11/t+2.9678e6/(t*t)-4.607e9/(t*t*t):.23704+247.48/t+1.9018e6/(t*t)-2.0064e9/(t*t*t),y=-3.*x*x+2.87*x-.275;
  x+=g*.012;y-=g*.034;return mat3(.8951,-.7502,.0389,.2664,1.7135,-.0685,-.1614,.0367,1.0296)*vec3(x/y,1.,(1.-x-y)/y);}
vec3 wb(vec3 l,float t,float g){ // linear RGB; t warm(+)/cool(-), g magenta(+)/green(-), both -1..1
  vec3 k=dayLMS(153.8+t*95.,g)/dayLMS(153.8,0.);
  return mat3(2.538448,-.146,-.042288,-1.293482,1.116622,-.07159,-.040243,-.022328,1.022507)*(k*(mat3(.422658,.055691,.021379,.491357,.961556,.087644,.027364,.023189,.980743)*l));}
vec4 skinA(vec2 uv){vec4 c=unpre(texture(tex,uv));return vec4(skinMask(c.rgb),0.,0.,1.)*c.a;}
vec3 grade(vec3 c,vec2 uv){
  vec4 m=texture(skn,uv);float k=1.-p_protect*smoothstep(0.,.85,m.r/max(m.a,.01));if(p_show_mask==1)return mix(c,vec3(luma(c)*.3),k);vec3 l=toLin(c);float hdr=top_(l);l=wb(l,p_temperature*.01,p_tint*.01)*exp2(p_exposure);
  vec3 o=lin2oklab(l);o.yz*=p_saturation;return mix(c,toSrgb(fit(oklab2lin(o),hdr*max(1.,exp2(p_exposure)))),k);}

/*! {"id":"hsl_secondary","name":"HSL Secondary","desc":"Pick a range by hue, saturation and brightness, then grade only that","tags":"qualifier key secondary isolate lumetri hsl mask","params":{"key":{"type":"color","default":"#7FA03A","desc":"Colour at the centre of the range"},"hue_width":{"type":"float","default":34,"min":1,"max":180,"desc":"Degrees either side"},"hue_softness":{"type":"float","default":20,"min":0,"max":90},"sat_low":{"type":"float","default":0.1,"min":0,"max":1},"sat_high":{"type":"float","default":1,"min":0,"max":1},"sat_softness":{"type":"float","default":0.08,"min":0,"max":0.5},"lum_low":{"type":"float","default":0,"min":0,"max":1},"lum_high":{"type":"float","default":1,"min":0,"max":1},"lum_softness":{"type":"float","default":0.1,"min":0,"max":0.5},"blur":{"type":"float","default":6,"min":0,"max":200,"unit":"px","desc":"Softens the selection"},"invert":{"type":"bool","default":false},"hue_shift":{"type":"float","default":0,"min":-180,"max":180,"desc":"Degrees"},"saturation":{"type":"float","default":0.55,"min":0,"max":3},"exposure":{"type":"float","default":-0.35,"min":-4,"max":4},"temperature":{"type":"float","default":0,"min":-100,"max":100},"tint":{"type":"float","default":0,"min":-100,"max":100},"contrast":{"type":"float","default":0,"min":-1,"max":1},"show_mask":{"type":"enum","options":["off","mask","color_on_gray","color_on_black"],"default":"off"}},"inputs":{"cs":{"op":"blur","radius":"12"},"sel":{"op":"blur","radius":"blur","pre":"selA"}},"presets":{"calm_greens":{},"deep_blue_sky":{"key":"#5B8FD0","hue_width":36,"exposure":-0.5,"saturation":1.25},"brighter_skin":{"key":"#D49A7A","hue_width":22,"sat_low":0.06,"sat_high":0.75,"lum_low":0.2,"exposure":0.3,"saturation":0.95},"cool_shadows":{"hue_width":180,"sat_low":0,"lum_high":0.32,"lum_softness":0.2,"temperature":-40,"saturation":0.9,"exposure":0},"bright_areas":{"hue_width":180,"sat_low":0,"lum_low":0.7,"lum_softness":0.15,"exposure":-0.5,"saturation":1},"show_selection":{"show_mask":"color_on_gray"}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 dayLMS(float m,float g){ // Bradford cone response of daylight at mired m, g = green/magenta
  float t=1e6/clamp(m,40.,250.),x=t<=7000.?.244063+99.11/t+2.9678e6/(t*t)-4.607e9/(t*t*t):.23704+247.48/t+1.9018e6/(t*t)-2.0064e9/(t*t*t),y=-3.*x*x+2.87*x-.275;
  x+=g*.012;y-=g*.034;return mat3(.8951,-.7502,.0389,.2664,1.7135,-.0685,-.1614,.0367,1.0296)*vec3(x/y,1.,(1.-x-y)/y);}
vec3 wb(vec3 l,float t,float g){ // linear RGB; t warm(+)/cool(-), g magenta(+)/green(-), both -1..1
  vec3 k=dayLMS(153.8+t*95.,g)/dayLMS(153.8,0.);
  return mat3(2.538448,-.146,-.042288,-1.293482,1.116622,-.07159,-.040243,-.022328,1.022507)*(k*(mat3(.422658,.055691,.021379,.491357,.961556,.087644,.027364,.023189,.980743)*l));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
float hueDist(float a,float b){float d=abs(a-b);return min(d,360.-d);} // degrees
float hueOf(vec2 ab){float h=degrees(atan(ab.y,ab.x));return h<0.?h+360.:h;}
float sel1(vec3 c){vec3 o=toLab(c);float C=length(o.yz)/.3,y=luma(c),a=p_hue_width>=179.?1.:1.-smoothstep(p_hue_width,p_hue_width+p_hue_softness+.5,hueDist(hueOf(o.yz),hueOf(toLab(p_key.rgb).yz)));
  a*=smoothstep(p_sat_low-p_sat_softness-1e-3,p_sat_low+1e-3,C+step(p_sat_low,0.))*(1.-smoothstep(p_sat_high,p_sat_high+p_sat_softness+1e-3,C)*step(p_sat_high,.999));
  return a*smoothstep(p_lum_low-p_lum_softness-1e-3,p_lum_low+1e-3,y+step(p_lum_low,0.))*(1.-smoothstep(p_lum_high-1e-3,p_lum_high+p_lum_softness+1e-3,y)*step(p_lum_high,.999));}
vec4 selA(vec2 uv){vec3 f=unpre(texture(tex,uv)).rgb,s=unpre(texture(cs,uv)).rgb;return vec4(sel1(max(luma(f)+s-luma(s),0.)));}
vec3 grade(vec3 c,vec2 uv){
  float k=texture(sel,uv).r;if(p_invert==1)k=1.-k;if(p_show_mask==1)return vec3(k);if(p_show_mask==2)return mix(vec3(luma(c)),c,k);if(p_show_mask==3)return c*k;
  vec3 l=toLin(c);float hdr=top_(l);l=wb(l,p_temperature*.01,p_tint*.01)*exp2(p_exposure);vec3 o=lin2oklab(l);o.yz=rot(radians(p_hue_shift))*o.yz*p_saturation;
  vec3 r=toSrgb(fit(oklab2lin(o),hdr*max(1.,exp2(p_exposure))));return mix(c,sc(r,p_contrast,.44),k);}

/*! {"id":"dehaze","name":"Dehaze","desc":"Cuts through haze and mist, or adds it with minus values","tags":"fog mist atmosphere clear contrast smog","params":{"amount":{"type":"float","default":0.5,"min":-1,"max":1,"desc":"Minus adds haze"},"haze":{"type":"color","default":"#E8ECF0","desc":"Colour of the haze"},"saturation":{"type":"float","default":0.2,"min":0,"max":1,"desc":"Colour recovery"},"shadows":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Keeps dark areas from blocking up"}},"inputs":{"gf1":{"op":"blur","radius":"70","pre":"dcA"},"gf2":{"op":"blur","radius":"70","pre":"gfB"}},"presets":{"light":{"amount":0.28},"strong":{"amount":0.85,"saturation":0.35},"add_mist":{"amount":-0.45},"warm_haze":{"amount":-0.5,"haze":"#F2D9B8"}}} */
#define GF_EPS .004
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
float skinMask(vec3 c){ // soft mask of believable skin colours, any complexion
  vec3 l=lin2oklab(toLin(c));float h=degrees(atan(l.z,l.y)),C=length(l.yz);
  return smoothstep(12.,34.,h)*(1.-smoothstep(72.,92.,h))*smoothstep(.01,.034,C)*(1.-smoothstep(.15,.23,C))*smoothstep(.05,.2,l.x);}
vec4 gfA(vec2 uv){vec4 q=texture(tex,uv);float y=luma(sat(unpre(q).rgb))-.5;return vec4(y,y*y,0.,1.)*q.a;}
vec4 gfB(vec2 uv){vec4 m=texture(gf1,uv);if(m.a<.004)return vec4(0);vec2 q=m.rg/m.a;float v=max(q.y-q.x*q.x,0.),a=v/(v+GF_EPS);return vec4(a,q.x*(1.-a),0.,1.);}
float gfBase(vec2 uv,float y){vec4 k=texture(gf2,uv);if(k.a<.004)return y;k.rg/=k.a;return k.x*(y-.5)+k.y+.5;} // edge-aware local brightness (guided filter)
vec4 dcA(vec2 uv){vec4 q=texture(tex,uv);vec3 c=sat(unpre(q).rgb)/max(p_haze.rgb,vec3(.2));float y=min(min(c.r,min(c.g,c.b)),1.)-.5;return vec4(y,y*y,0.,1.)*q.a;}
vec3 grade(vec3 c,vec2 uv){
  vec3 q=sat(c)/max(p_haze.rgb,vec3(.2));float d=sat(gfBase(uv,min(min(q.r,min(q.g,q.b)),1.)));vec3 A=p_haze.rgb;float y=luma(c);
  if(p_amount<0.){float h=-p_amount*mix(.55,1.,d);return mix(c,A*.96,h*.75);}
  float t=max(1.-p_amount*(.82-.34*skinMask(c))*d,.22);vec3 r=(c-A)/t+A;float n=luma(r);r+=max(y*.72-n,0.)*p_shadows*(1.-smoothstep(0.,.5,n));r=mix(vec3(luma(r)),r,1.+p_saturation*.6*p_amount);
  return toSrgb(fit(toLin(r),top_(toLin(c))));}

/*! {"id":"shadows_highlights","name":"Shadows & Highlights","desc":"Opens dark areas and recovers bright ones, local contrast stays","tags":"fill light recover backlit hdr tone","params":{"shadows":{"type":"float","default":0.45,"min":-1,"max":1},"highlights":{"type":"float","default":-0.35,"min":-1,"max":1,"desc":"Minus recovers"},"radius":{"type":"float","default":60,"min":4,"max":400,"unit":"px"},"range":{"type":"float","default":0.5,"min":0,"max":1,"desc":"How far both reach into the midtones"},"midtone_contrast":{"type":"float","default":0.1,"min":-1,"max":1},"color":{"type":"float","default":0.2,"min":0,"max":1,"desc":"Saturation of the opened shadows"}},"inputs":{"gf1":{"op":"blur","radius":"radius","pre":"gfA"},"gf2":{"op":"blur","radius":"radius","pre":"gfB"}},"presets":{"backlit":{"shadows":0.8,"highlights":-0.4},"soft":{"shadows":0.25,"highlights":-0.2,"midtone_contrast":0},"flat_hdr":{"shadows":0.7,"highlights":-0.75,"midtone_contrast":0.25,"color":0.35},"deeper":{"shadows":-0.5,"highlights":0.15}}} */
#define GF_EPS .012
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec4 gfA(vec2 uv){vec4 q=texture(tex,uv);float y=luma(sat(unpre(q).rgb))-.5;return vec4(y,y*y,0.,1.)*q.a;}
vec4 gfB(vec2 uv){vec4 m=texture(gf1,uv);if(m.a<.004)return vec4(0);vec2 q=m.rg/m.a;float v=max(q.y-q.x*q.x,0.),a=v/(v+GF_EPS);return vec4(a,q.x*(1.-a),0.,1.);}
float gfBase(vec2 uv,float y){vec4 k=texture(gf2,uv);if(k.a<.004)return y;k.rg/=k.a;return k.x*(y-.5)+k.y+.5;} // edge-aware local brightness (guided filter)
vec4 effect(vec2 uv){vec4 q=unpre(texture(tex,uv));vec3 c=q.rgb,l=toLin(c);float B=sat(gfBase(uv,luma(sat(c)))),lo=(1.-smoothstep(0.,mix(.35,.85,p_range),B))*smoothstep(-.05,.09,B),hi=smoothstep(mix(.75,.25,p_range),1.,B);
  float e=p_shadows*lo*1.9+p_highlights*hi*1.4;l*=exp2(e);float y=dot(l,vec3(.2126,.7152,.0722));l=mix(vec3(y),l,1.+p_color*lo*max(p_shadows,0.));
  return pre(vec4(sc(toSrgb(fit(l,top_(l))),p_midtone_contrast,.44),q.a));}

/*! {"id":"cdl","name":"ASC CDL","desc":"Slope, offset, power and saturation, the industry exchange format for grades","tags":"slope offset power color decision list","params":{"slope_red":{"type":"float","default":1,"min":0,"max":4},"slope_green":{"type":"float","default":1,"min":0,"max":4},"slope_blue":{"type":"float","default":1,"min":0,"max":4},"offset_red":{"type":"float","default":0,"min":-1,"max":1},"offset_green":{"type":"float","default":0,"min":-1,"max":1},"offset_blue":{"type":"float","default":0,"min":-1,"max":1},"power_red":{"type":"float","default":1,"min":0.1,"max":4},"power_green":{"type":"float","default":1,"min":0.1,"max":4},"power_blue":{"type":"float","default":1,"min":0.1,"max":4},"saturation":{"type":"float","default":1,"min":0,"max":4}},"neutral":true,"presets":{"warm_print":{"slope_red":1.06,"slope_blue":0.92,"power_red":0.98,"power_blue":1.04,"saturation":0.95},"cool_contrast":{"slope_red":1.02,"slope_green":1.05,"slope_blue":1.1,"offset_red":-0.03,"offset_green":-0.02,"offset_blue":-0.01,"power_red":1.08},"faded":{"offset_red":0.05,"offset_green":0.045,"offset_blue":0.055,"slope_red":0.92,"slope_green":0.92,"slope_blue":0.9,"saturation":0.85}}} */
vec3 grade(vec3 c,vec2 uv){c=max(c*vec3(p_slope_red,p_slope_green,p_slope_blue)+vec3(p_offset_red,p_offset_green,p_offset_blue),0.);c=pow(c,vec3(p_power_red,p_power_green,p_power_blue));return max(mix(vec3(luma(c)),c,p_saturation),0.);}

/*! {"id":"printer_lights","name":"Printer Lights","desc":"Red, green and blue printer points, the lab way to time a print","tags":"printer points lab timing density offset","params":{"master":{"type":"float","default":0,"min":-25,"max":25,"desc":"Points, plus is brighter"},"red":{"type":"float","default":0,"min":-25,"max":25},"green":{"type":"float","default":0,"min":-25,"max":25},"blue":{"type":"float","default":0,"min":-25,"max":25}},"neutral":true,"presets":{"one_stop_up":{"master":6},"warmer":{"red":2,"blue":-2.5},"cooler":{"red":-2,"blue":2.5},"minus_green":{"green":-2,"red":0.5,"blue":0.5}}} */
vec3 shoulder(vec3 e,float K){ // film-like roll-off above K, keeps hue
  float m=max(e.r,max(e.g,e.b));if(m<=K)return e;float t=K+(1.-K)*(1.-exp(-(m-K)/(1.-K)));
  vec3 q=mix(e,K+(1.-K)*(1.-exp(-(max(e,K)-K)/(1.-K))),step(K,e));return mix(e*t/m,q,.45);}
vec3 grade(vec3 c,vec2 uv){vec3 p=vec3(p_red,p_green,p_blue)+p_master;c=toSrgb(toLin(c)*exp2(p/6.));return mix(c,shoulder(c,.75),smoothstep(0.,5.,max(p.r,max(p.g,p.b))));}

/*! {"id":"color_compressor","name":"Colour Compressor","desc":"Pulls nearby hues towards one colour for a tidier palette","tags":"unify palette hue compression resolve skin even","params":{"target":{"type":"color","default":"#D49A7A"},"hue":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Pull hue"},"saturation":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Pull colour strength"},"brightness":{"type":"float","default":0,"min":0,"max":1,"desc":"Pull brightness"},"range":{"type":"float","default":60,"min":5,"max":180,"desc":"Degrees of hue around the target"}},"presets":{"even_skin":{"target":"#D29A7C","hue":0.7,"saturation":0.45,"range":45},"unified_greens":{"target":"#7C8C3A","hue":0.6,"saturation":0.4,"range":60},"one_blue":{"target":"#2E62B8","hue":1,"saturation":0.8,"range":90},"limited_palette":{"target":"#D08A4A","hue":0.75,"saturation":0.25,"range":110}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float hueDist(float a,float b){float d=abs(a-b);return min(d,360.-d);} // degrees
float hueOf(vec2 ab){float h=degrees(atan(ab.y,ab.x));return h<0.?h+360.:h;}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c),t=toLab(p_target.rgb);float C=length(o.yz),h=hueOf(o.yz),ht=hueOf(t.yz),d=mod(ht-h+540.,360.)-180.,k=(1.-smoothstep(p_range*.35,p_range,abs(d)))*smoothstep(.01,.04,C);
  float Ct=length(t.yz),a=radians(h+d*p_hue*k);o=vec3(mix(o.x,t.x,p_brightness*k*.7),vec2(cos(a),sin(a))*mix(C,Ct,p_saturation*k*.8));return fromLab(o,top_(toLin(c)));}

/*! {"id":"hdr_zones","name":"HDR Zones","desc":"Exposure and saturation in six brightness zones, from black to specular","tags":"hdr palette resolve zones exposure dark shadow light highlight specular","params":{"black":{"type":"float","default":0,"min":-4,"max":4,"desc":"Stops for each zone"},"dark":{"type":"float","default":0,"min":-4,"max":4},"shadow":{"type":"float","default":0,"min":-4,"max":4},"light":{"type":"float","default":0,"min":-4,"max":4},"highlight":{"type":"float","default":0,"min":-4,"max":4},"specular":{"type":"float","default":0,"min":-4,"max":4},"shadow_saturation":{"type":"float","default":1,"min":0,"max":2},"highlight_saturation":{"type":"float","default":1,"min":0,"max":2},"temperature":{"type":"float","default":0,"min":-100,"max":100},"falloff":{"type":"float","default":1,"min":0.3,"max":3,"desc":"Softness between the zones"}},"neutral":true,"presets":{"open_shadows":{"dark":0.8,"shadow":0.5},"dramatic":{"black":-0.6,"dark":-0.4,"light":0.15,"highlight":0.3,"highlight_saturation":0.85},"tame_highlights":{"light":-0.15,"highlight":-0.6,"specular":-0.5},"low_contrast":{"dark":0.7,"shadow":0.35,"light":-0.2,"highlight":-0.45}}} */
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
vec3 shoulder(vec3 e,float K){ // film-like roll-off above K, keeps hue
  float m=max(e.r,max(e.g,e.b));if(m<=K)return e;float t=K+(1.-K)*(1.-exp(-(m-K)/(1.-K)));
  vec3 q=mix(e,K+(1.-K)*(1.-exp(-(max(e,K)-K)/(1.-K))),step(K,e));return mix(e*t/m,q,.45);}
float z(float x,float c,float w){x=(x-c)/w;return exp(-x*x);}
vec3 grade(vec3 c,vec2 uv){
  vec3 l=max(toLin(c),0.);float e=log2(max(dot(l,vec3(.2126,.7152,.0722)),1e-4)/.18),f=1.1*p_falloff;float w[6]=float[6](z(e,-6.5,f*1.3),z(e,-4.2,f),z(e,-2.2,f),z(e,.2,f),z(e,1.6,f*.7),z(e,2.6,f*.5));
  float s=w[0]+w[1]+w[2]+w[3]+w[4]+w[5]+1e-4,g=(p_black*w[0]+p_dark*w[1]+p_shadow*w[2]+p_light*w[3]+p_highlight*w[4]+p_specular*w[5])/s;
  l=wb(l*exp2(g),p_temperature*.01,0.);float y=dot(l,vec3(.2126,.7152,.0722)),h=smoothstep(-1.,1.5,e);l=mix(vec3(y),l,mix(p_shadow_saturation,p_highlight_saturation,h));
  vec3 r=toSrgb(fit(l,top_(l)));return mix(r,shoulder(r,.78),smoothstep(0.,1.,g));}

/*! {"id":"calibration","name":"Primary Calibration","desc":"Rotate and boost the red, green and blue primaries of the whole picture","tags":"camera calibration lightroom primaries shadow tint","params":{"red_hue":{"type":"float","default":0,"min":-100,"max":100},"red_sat":{"type":"float","default":0,"min":-100,"max":100},"green_hue":{"type":"float","default":0,"min":-100,"max":100},"green_sat":{"type":"float","default":0,"min":-100,"max":100},"blue_hue":{"type":"float","default":0,"min":-100,"max":100},"blue_sat":{"type":"float","default":0,"min":-100,"max":100},"shadow_tint":{"type":"float","default":0,"min":-100,"max":100,"desc":"Minus green, plus magenta"}},"neutral":true,"presets":{"influencer":{"blue_hue":-60,"blue_sat":25,"red_hue":18,"green_hue":20},"rich_film":{"red_hue":10,"red_sat":12,"green_hue":28,"green_sat":-10,"blue_hue":-18,"blue_sat":14},"cyan_world":{"blue_hue":-95,"blue_sat":10,"green_hue":45}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 prim(vec3 b,vec3 n,vec3 p,float h,float s){h*=.01;s*=.01;vec3 q=b+(h>0.?n:p)*abs(h)*.36;q=mix(vec3(dot(q,vec3(1./3.))),q,1.+s*.6);return q;}
vec3 grade(vec3 c,vec2 uv){
  vec3 R=vec3(1,0,0),G=vec3(0,1,0),B=vec3(0,0,1);mat3 m=mat3(prim(R,G,B,p_red_hue,p_red_sat),prim(G,B,R,p_green_hue,p_green_sat),prim(B,R,G,p_blue_hue,p_blue_sat));vec3 w=m*vec3(1);
  vec3 l=toLin(c);float y=dot(l,vec3(.2126,.7152,.0722));vec3 r=m*l/w;r*=y/max(dot(r,vec3(.2126,.7152,.0722)),1e-5);c=toSrgb(fit(mix(l,r,smoothstep(0.,.0005,y)),top_(l)));
  float s=1.-smoothstep(0.,.45,luma(c));c+=vec3(.5,-.5,.5)*p_shadow_tint*.0009*s*smoothstep(0.,.05,luma(c));return c;}

/*! {"id":"infrared","name":"Infrared","desc":"Foliage glows and skies go dark, as on infrared film","tags":"aerochrome false color ir foliage pink trees","params":{"film":{"type":"enum","options":["aerochrome","white_foliage","black_white"],"default":"aerochrome"},"amount":{"type":"float","default":0.9,"min":0,"max":1},"reach":{"type":"float","default":0.5,"min":0,"max":1,"desc":"How much of the green range reacts"}},"presets":{"aerochrome":{},"pale_pink":{"film":"aerochrome","amount":0.55,"reach":0.4},"white_foliage":{"film":"white_foliage"},"hie_bw":{"film":"black_white"}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
float hueDist(float a,float b){float d=abs(a-b);return min(d,360.-d);} // degrees
float hueOf(vec2 ab){float h=degrees(atan(ab.y,ab.x));return h<0.?h+360.:h;}
vec3 grade(vec3 c,vec2 uv){
  vec3 o=toLab(c);float C=length(o.yz),h=hueOf(o.yz),g=(1.-smoothstep(18.+p_reach*22.,34.+p_reach*32.,hueDist(h,122.)))*smoothstep(.012,.05,C),b=(1.-smoothstep(30.,60.,hueDist(h,245.)))*smoothstep(.02,.07,C);vec3 r;
  if(p_film==0){r=vec3(o.x*1.02+.03*g,mix(o.yz,vec2(cos(radians(8.)),sin(radians(8.)))*(C*1.35+.07),g));r.yz=mix(r.yz,vec2(-.05,-.06)*(.5+C*4.),b*.5);r=vec3(r);}
  else{r=vec3(o.x+g*.26*(1.-o.x)*1.5-b*.2,o.yz*mix(1.,.12,g));if(p_film==2)r.yz=vec2(0);else r.yz=mix(r.yz,r.zy*vec2(.8,-.6),.35*(1.-g));}
  return mix(c,fromLab(r,1.),p_amount);}

/*! {"id":"auto_balance","name":"Auto Balance","desc":"Evens out colour cast and exposure from the average of each frame","tags":"auto white balance auto exposure auto color grey world neutralize","params":{"white_balance":{"type":"float","default":0.6,"min":0,"max":1,"desc":"How much of the cast is removed"},"exposure":{"type":"float","default":0.6,"min":0,"max":1,"desc":"How strongly brightness is pulled to the target"},"target":{"type":"float","default":0.42,"min":0.1,"max":0.8,"desc":"Average brightness to aim for"},"max_stops":{"type":"float","default":1.5,"min":0,"max":4,"desc":"Limit of the exposure change"}},"mips":true,"presets":{"gentle":{"white_balance":0.35,"exposure":0.3},"full":{"white_balance":0.95,"exposure":0.9},"color_only":{"white_balance":0.8,"exposure":0},"brighter":{"target":0.52,"exposure":0.8}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 shoulder(vec3 e,float K){ // film-like roll-off above K, keeps hue
  float m=max(e.r,max(e.g,e.b));if(m<=K)return e;float t=K+(1.-K)*(1.-exp(-(m-K)/(1.-K)));
  vec3 q=mix(e,K+(1.-K)*(1.-exp(-(max(e,K)-K)/(1.-K))),step(K,e));return mix(e*t/m,q,.45);}
vec3 grade(vec3 c,vec2 uv){
  vec3 a=vec3(0);float n=0.,b=0.,m=0.;for(int i=0;i<36;i++){vec4 q=textureLod(tex,(vec2(float(i%6),float(i/6))+.5)/6.,max(log2(max(res.x,res.y))-3.5,0.));vec3 u=toLin(max(unpre(q).rgb,0.));float C=length(lin2oklab(u).yz),w=q.a;b+=w*dot(u,vec3(.2126,.7152,.0722));m+=w;w*=exp(-C*C*900.)*smoothstep(.0,.03,u.g)+.02;a+=u*w;n+=w;}a/=max(n,.01);
  float y=max(dot(a,vec3(.2126,.7152,.0722)),1e-4);vec3 k=clamp(y/max(a,vec3(1e-4)),.45,2.2);k=pow(k,vec3(p_white_balance*.8));k/=dot(k,vec3(.2126,.7152,.0722));
  float e=clamp(log2(toLin(vec3(p_target)).r/max(b/max(m,.01),1e-4)),-p_max_stops,p_max_stops)*p_exposure;vec3 l=toLin(c);vec3 r=toSrgb(l*k*exp2(e));return mix(r,shoulder(r,.72),smoothstep(0.,.6,e));}
