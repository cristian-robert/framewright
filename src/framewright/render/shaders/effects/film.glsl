/*! {"id":"film_grain","name":"Film Grain","desc":"Organic film grain that sits in the picture instead of on top of it","tags":"noise 35mm 16mm analog texture iso grainy","params":{"amount":{"type":"float","default":0.35,"min":0,"max":1},"size":{"type":"float","default":2,"min":0.6,"max":10,"unit":"px","desc":"Grain size"},"roughness":{"type":"float","default":0.5,"min":0,"max":1,"desc":"Clumping and unevenness"},"color":{"type":"float","default":0.25,"min":0,"max":1,"desc":"0 is silver grain, 1 is full colour grain"},"shadows":{"type":"float","default":0.7,"min":0,"max":1,"desc":"Grain in the dark areas"},"highlights":{"type":"float","default":0.3,"min":0,"max":1,"desc":"Grain in the bright areas"},"fps":{"type":"float","default":24,"min":0,"max":60,"desc":"New grain per second, 0 freezes it"}},"presets":{"35mm_fine":{"amount":0.2,"size":1.5,"roughness":0.3,"color":0.15},"35mm":{"amount":0.35,"size":2},"16mm":{"amount":0.55,"size":3,"roughness":0.6,"color":0.25},"super8":{"amount":0.75,"size":4.4,"roughness":0.75,"color":0.25},"pushed_iso":{"amount":0.7,"size":2.6,"roughness":0.7,"shadows":1,"color":0.3},"silver":{"amount":0.5,"size":2.4,"color":0,"roughness":0.55},"frozen_texture":{"amount":0.35,"fps":0}}} */
vec2 gr2(vec2 p,float s,vec2 o){float c=cos(s),n=sin(s);return mat2(c,n,-n,c)*p+o;}
vec3 grain(vec2 uv,float size,float rough,float fps){ // three grain fields; size in buffer px. Finer than a pixel fades out like a real downscale
  vec2 p=uv*res;float f=fps>0.?floor(time*fps+1e-3):0.,z=max(size,.9);vec2 o=(hash22(vec2(f,seed+1.7))*811.);vec3 g;
  for(int i=0;i<3;i++){vec2 q=o+float(i)*vec2(61.7,23.9);
    float a=vnoise(gr2(p/z,.5+float(i),q))-.5,b=vnoise(gr2(p/(z*.61),2.1+float(i),q.yx))-.5,c=vnoise(gr2(p/(z*1.9),3.7+float(i),q+9.))-.5;g[i]=(a*1.+b*.8+c*rough*1.1)/(1.25+rough*.35);}
  g*=1.+rough*1.4*(vnoise(gr2(p/(z*5.),1.1,o))-.5);return g*2.1*min(1.,pow(size/.9,.8));}
vec3 grainOn(vec3 c,vec3 g,float amt,float col,float lo,float hi){ // density-like: strongest in the midtones, clean blacks and whites
  float y=sat(luma(c)),w=mix(lo,1.,smoothstep(.02,.38,y))*mix(1.,hi,smoothstep(.45,.95,y))*smoothstep(-.02,.08,y);vec3 n=mix(vec3(g.x),g*vec3(1.05,.9,1.25),col);
  return c+n*amt*.2*w*(.55+.45*sqrt(max(4.*y*(1.-y),0.)));}
vec3 grade(vec3 c,vec2 uv){return grainOn(c,grain(uv,p_size,p_roughness,p_fps),p_amount,p_color,p_shadows,p_highlights);}

/*! {"id":"halation","name":"Halation","desc":"Red-orange glow around bright edges, from light bouncing inside the film","tags":"film glow red halo cinestill","params":{"amount":{"type":"float","default":0.5,"min":0,"max":2},"radius":{"type":"float","default":40,"min":2,"max":400,"unit":"px"},"threshold":{"type":"float","default":0.72,"min":0,"max":1,"desc":"How bright an area must be to glow"},"color":{"type":"color","default":"#FF4A1C"},"spread":{"type":"float","default":0.45,"min":0,"max":1,"desc":"Share of the wide, faint second glow"},"contain":{"type":"float","default":0.65,"min":0,"max":1,"desc":"Keep the glow out of the bright area itself"}},"expand":"radius","inputs":{"h1":{"op":"blur","radius":"radius*0.45","pre":"hi"},"h2":{"op":"blur","radius":"radius*1.8","pre":"hi"}},"presets":{"subtle":{"amount":0.28,"radius":30,"threshold":0.78},"tungsten_800":{"amount":0.9,"radius":56,"threshold":0.68,"color":"#FF3A1A"},"golden":{"amount":0.7,"radius":70,"color":"#FF8A32"},"heavy":{"amount":1.4,"radius":90,"threshold":0.62,"spread":0.6}}} */
vec4 hi(vec2 uv){vec4 q=texture(tex,uv);vec3 c=unpre(q).rgb;float y=max(luma(c),max(c.r,max(c.g,c.b))*.8),k=smoothstep(p_threshold,min(p_threshold+.3,1.05),y);return vec4(toLin(max(c,0.))*k*(1.+k*1.2),1.)*q.a;}
vec4 effect(vec2 uv){
  vec4 q=texture(tex,uv);vec3 c=unpre(q).rgb,l=toLin(c);vec3 a=texture(h1,uv).rgb,b=texture(h2,uv).rgb;float self=luma(hi(uv).rgb);
  float n=luma(a)*(1.-p_spread*.6),w=luma(b)*p_spread*1.1;n=max(n-self*p_contain*.8,0.);w=max(w-self*p_contain*.5,0.);
  vec3 t=toLin(p_color.rgb);t/=max(max(t.r,max(t.g,t.b)),1e-3);vec3 add=(t*n+t*vec3(1.,.55,.4)*w)*p_amount;add/=1.+luma(add)*2.2;float A=max(q.a,sat(luma(add)*2.));
  vec3 r=toSrgb(l*q.a+add);return vec4(q.a>0.?mix(r,toSrgb(l+add)*q.a,step(.999,q.a)):r,A);}

/*! {"id":"bloom_film","name":"Diffusion Filter","desc":"Soft bloom and gentler contrast from a glass diffusion filter on the lens","tags":"pro mist black mist glimmerglass soft filter bloom dreamy","params":{"strength":{"type":"float","default":0.5,"min":0,"max":1},"radius":{"type":"float","default":90,"min":4,"max":500,"unit":"px"},"highlights":{"type":"float","default":0.6,"min":0,"max":1,"desc":"1 blooms only the lights, 0 softens everything"},"lift":{"type":"float","default":0.25,"min":0,"max":1,"desc":"Milky shadows"},"warmth":{"type":"float","default":0.15,"min":-1,"max":1}},"inputs":{"h1":{"op":"blur","radius":"radius*0.3","pre":"hi"},"h2":{"op":"blur","radius":"radius*1.4","pre":"hi"}},"presets":{"black_mist_eighth":{"strength":0.25,"lift":0.05},"black_mist_quarter":{"strength":0.45,"lift":0.1},"white_mist":{"strength":0.6,"lift":0.5,"highlights":0.35},"glimmer":{"strength":0.4,"radius":36,"highlights":0.9,"lift":0},"vintage_net":{"strength":0.75,"radius":130,"highlights":0.3,"lift":0.45,"warmth":0.35}}} */
vec4 hi(vec2 uv){vec4 q=texture(tex,uv);vec3 c=unpre(q).rgb;float k=mix(1.,smoothstep(.35,.95,luma(c))*1.5,p_highlights);return vec4(toLin(max(c,0.))*k,1.)*q.a;}
vec4 effect(vec2 uv){
  vec4 q=texture(tex,uv);vec3 c=unpre(q).rgb,l=toLin(c),a=texture(h1,uv).rgb,b=texture(h2,uv).rgb,g=(a*.45+b*.55)*vec3(1.+p_warmth*.18,1.,1.-p_warmth*.25);
  float s=p_strength;vec3 r=l*(1.-s*.2*(1.-p_highlights*.5))+g*s*mix(.42,1.,p_highlights);r+=b*s*p_lift*.12;
  float m=max(r.r,max(r.g,r.b));r*=m>.7?(.7+.5*(1.-exp(-(m-.7)/.5)))/m:1.;return vec4(toSrgb(r)*q.a,q.a);}

/*! {"id":"gate_weave","name":"Gate Weave","desc":"The slight, slow drift of film running through a projector","tags":"film jitter shake projector unsteady","params":{"amount":{"type":"float","default":3,"min":0,"max":60,"unit":"px"},"rotation":{"type":"float","default":0.08,"min":0,"max":2,"desc":"Degrees"},"speed":{"type":"float","default":1,"min":0.1,"max":6},"jumps":{"type":"float","default":0.15,"min":0,"max":1,"desc":"Small sudden hops, as at a bad splice"},"fill_edges":{"type":"bool","default":true,"desc":"Zoom in just enough to hide the edges"}},"presets":{"subtle":{"amount":1.6,"rotation":0.03,"jumps":0},"projector":{"amount":4,"rotation":0.1,"jumps":0.25},"damaged":{"amount":10,"rotation":0.35,"speed":1.8,"jumps":0.7}}} */
float n1(float x,float s){return vnoise(vec2(x,s))*2.-1.;}
vec4 effect(vec2 uv){
  float t=floor(time*24.+1e-3)/24.*p_speed;vec2 o=vec2(n1(t*1.7,3.1+seed)*.6+n1(t*6.3,9.7+seed)*.4,n1(t*2.1,17.3+seed)+n1(t*7.9,23.9+seed)*.5)*p_amount;
  float j=floor(time*2.5);if(hash11(j+seed)<p_jumps*.55){float f=fract(time*2.5);o.y+=p_amount*3.*p_jumps*exp(-f*9.)*(hash11(j+5.)*2.-1.);}
  float a=radians(p_rotation)*n1(t*1.3,31.7+seed),z=p_fill_edges==1?1.+(p_amount*1.7*(1.+p_jumps*1.4)+radians(p_rotation)*res.x*.5)/res.y:1.;
  vec2 p=rot(a)*((uv-.5)*res)/z+o;p=p/res+.5;return p_fill_edges==1?S(p):Sz(p);}

/*! {"id":"film_damage","name":"Film Damage","desc":"Scratches, dust, hairs, stains and flicker, over clean footage","tags":"scratches dust dirt hair old worn projector","params":{"amount":{"type":"float","default":0.5,"min":0,"max":1,"desc":"Everything at once"},"scratches":{"type":"float","default":0.5,"min":0,"max":1},"dust":{"type":"float","default":0.6,"min":0,"max":1},"hairs":{"type":"float","default":0.35,"min":0,"max":1},"stains":{"type":"float","default":0.25,"min":0,"max":1},"flicker":{"type":"float","default":0.3,"min":0,"max":1},"size":{"type":"float","default":1,"min":0.3,"max":4}},"presets":{"light":{"amount":0.28,"stains":0,"hairs":0.15},"worn_reel":{"amount":0.65},"found_footage":{"amount":0.95,"scratches":0.8,"dust":0.9,"hairs":0.6,"stains":0.6,"flicker":0.6},"dust_only":{"scratches":0,"dust":1,"hairs":0.6,"stains":0,"flicker":0,"amount":1,"size":1.8},"scratches_only":{"dust":0,"hairs":0,"stains":0,"flicker":0,"scratches":1,"amount":0.6}}} */
float streak(vec2 p,vec2 a,float ang,float len,float bend,float w){vec2 q=rot(-ang)*(p-a);q.y+=bend*(q.x*q.x-len*len*.3)/max(len,1e-3)+.12*len*sin(q.x/len*5.+bend*20.);return smoothstep(w,w*.25,abs(q.y))*smoothstep(len,len*.8,abs(q.x));}
vec3 damage(vec3 c,vec2 uv,float amt,float scr,float dust,float hairs,float stain,float flick,float size){
  float asp=res.x/res.y,h=1080./size,px=max(1.2/h,.8/res.y),f=floor(time*18.+1e-3);vec2 p=vec2(uv.x*asp,uv.y);float add=0.,mul=1.;
  for(int i=0;i<5;i++){float k=float(i),g=floor(time*(1.1+k*.7)+k*3.),on=step(hash21(vec2(g,k+seed)),scr*amt*.85);if(on<.5)continue; // running vertical scratches
    float x=hash21(vec2(g,k+7.+seed))*asp+(vnoise(vec2(uv.y*2.5+time*9.,k+g))-.5)*.006+(hash21(vec2(f,k))-.5)*.0025,br=smoothstep(.32,.6,vnoise(vec2(uv.y*5.-time*23.,k*9.+g)));
    float s=smoothstep(px*(.7+hash11(k+g)),0.,abs(p.x-x))*br;if(hash11(g+k*3.1)<.6)add+=s*.5;else mul*=1.-s*.6;}
  for(int i=0;i<22;i++){float k=float(i);vec2 r=hash22(vec2(f*1.7+k*13.1,seed+k));if(hash21(vec2(f+k*5.3,k+seed+2.))>dust*amt*.85)continue; // specks, new every film frame
    float s=mix(.9,6.5,pow(hash11(k*7.7+f),3.))*1.7/h;vec2 d=(p-r*vec2(asp,1.));float a=atan(d.y,d.x),R=s*(1.+.24*sin(a+k)+.2*sin(a*2.+k*2.+f)+.1*sin(a*5.+k*3.)+.07*sin(a*9.+f));float m=smoothstep(R+px,R-px*.4,length(d));if(hash11(k+f*3.)<.55)mul*=1.-m*.82;else add+=m*.72;}
  for(int i=0;i<3;i++){float k=float(i),g=floor(time*2.7+k*1.3);if(hash21(vec2(g,k+seed+31.))>hairs*amt*.55)continue;vec2 r=hash22(vec2(g+k,seed+k*3.))*vec2(asp,1.);mul*=1.-.72*streak(p,r+(hash22(vec2(f,k))-.5)*.004,hash11(g+k)*6.28,mix(24.,70.,hash11(g*2.+k))/h,(hash11(g+k*9.)-.5)*.9,px*1.05);}
  if(stain>0.){float g=floor(time*1.3),b=smoothstep(.62,.78,fbm(p*1.4+hash22(vec2(g,seed))*40.))*step(hash21(vec2(g,seed+77.)),stain*amt+.15);mul*=1.-b*.22*stain*amt*2.;add+=b*(1.-b)*.10*stain*amt;}
  c=c*mul*(1.+(hash11(f+seed)-.55)*.22*flick*amt+(vnoise(vec2(time*3.,seed))-.5)*.14*flick*amt);return c+add*(1.-sat(c)*.5);}
vec3 grade(vec3 c,vec2 uv){return damage(c,uv,p_amount,p_scratches,p_dust,p_hairs,p_stains,p_flicker,p_size);}

/*! {"id":"old_film","name":"Old Film","desc":"A complete vintage reel: tone, grain, wear, vignette, flicker and weave","tags":"silent movie antique 1920s vintage retro projector","params":{"age":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Wear: scratches, dust, flicker, weave"},"tone":{"type":"enum","options":["sepia","black_white","faded_color","cyan_tint"],"default":"sepia"},"tone_amount":{"type":"float","default":1,"min":0,"max":1},"grain":{"type":"float","default":0.5,"min":0,"max":1},"vignette":{"type":"float","default":0.55,"min":0,"max":1},"fps":{"type":"float","default":16,"min":0,"max":30,"desc":"Rhythm of the wear, 0 follows every frame"}},"presets":{"silent_1910":{"age":0.85,"tone":"sepia","grain":0.65,"vignette":0.75,"fps":14},"newsreel_1940":{"age":0.5,"tone":"black_white","grain":0.55,"vignette":0.35,"fps":24},"home_movie_1960":{"age":0.4,"tone":"faded_color","grain":0.5,"vignette":0.4,"fps":18},"moonlight_tint":{"age":0.6,"tone":"cyan_tint","grain":0.5,"vignette":0.6}}} */
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec2 gr2(vec2 p,float s,vec2 o){float c=cos(s),n=sin(s);return mat2(c,n,-n,c)*p+o;}
vec3 grain(vec2 uv,float size,float rough,float fps){ // three grain fields; size in buffer px. Finer than a pixel fades out like a real downscale
  vec2 p=uv*res;float f=fps>0.?floor(time*fps+1e-3):0.,z=max(size,.9);vec2 o=(hash22(vec2(f,seed+1.7))*811.);vec3 g;
  for(int i=0;i<3;i++){vec2 q=o+float(i)*vec2(61.7,23.9);
    float a=vnoise(gr2(p/z,.5+float(i),q))-.5,b=vnoise(gr2(p/(z*.61),2.1+float(i),q.yx))-.5,c=vnoise(gr2(p/(z*1.9),3.7+float(i),q+9.))-.5;g[i]=(a*1.+b*.8+c*rough*1.1)/(1.25+rough*.35);}
  g*=1.+rough*1.4*(vnoise(gr2(p/(z*5.),1.1,o))-.5);return g*2.1*min(1.,pow(size/.9,.8));}
vec3 grainOn(vec3 c,vec3 g,float amt,float col,float lo,float hi){ // density-like: strongest in the midtones, clean blacks and whites
  float y=sat(luma(c)),w=mix(lo,1.,smoothstep(.02,.38,y))*mix(1.,hi,smoothstep(.45,.95,y))*smoothstep(-.02,.08,y);vec3 n=mix(vec3(g.x),g*vec3(1.05,.9,1.25),col);
  return c+n*amt*.2*w*(.55+.45*sqrt(max(4.*y*(1.-y),0.)));}
float streak(vec2 p,vec2 a,float ang,float len,float bend,float w){vec2 q=rot(-ang)*(p-a);q.y+=bend*(q.x*q.x-len*len*.3)/max(len,1e-3)+.12*len*sin(q.x/len*5.+bend*20.);return smoothstep(w,w*.25,abs(q.y))*smoothstep(len,len*.8,abs(q.x));}
vec3 damage(vec3 c,vec2 uv,float amt,float scr,float dust,float hairs,float stain,float flick,float size){
  float asp=res.x/res.y,h=1080./size,px=max(1.2/h,.8/res.y),f=floor(time*18.+1e-3);vec2 p=vec2(uv.x*asp,uv.y);float add=0.,mul=1.;
  for(int i=0;i<5;i++){float k=float(i),g=floor(time*(1.1+k*.7)+k*3.),on=step(hash21(vec2(g,k+seed)),scr*amt*.85);if(on<.5)continue; // running vertical scratches
    float x=hash21(vec2(g,k+7.+seed))*asp+(vnoise(vec2(uv.y*2.5+time*9.,k+g))-.5)*.006+(hash21(vec2(f,k))-.5)*.0025,br=smoothstep(.32,.6,vnoise(vec2(uv.y*5.-time*23.,k*9.+g)));
    float s=smoothstep(px*(.7+hash11(k+g)),0.,abs(p.x-x))*br;if(hash11(g+k*3.1)<.6)add+=s*.5;else mul*=1.-s*.6;}
  for(int i=0;i<22;i++){float k=float(i);vec2 r=hash22(vec2(f*1.7+k*13.1,seed+k));if(hash21(vec2(f+k*5.3,k+seed+2.))>dust*amt*.85)continue; // specks, new every film frame
    float s=mix(.9,6.5,pow(hash11(k*7.7+f),3.))*1.7/h;vec2 d=(p-r*vec2(asp,1.));float a=atan(d.y,d.x),R=s*(1.+.24*sin(a+k)+.2*sin(a*2.+k*2.+f)+.1*sin(a*5.+k*3.)+.07*sin(a*9.+f));float m=smoothstep(R+px,R-px*.4,length(d));if(hash11(k+f*3.)<.55)mul*=1.-m*.82;else add+=m*.72;}
  for(int i=0;i<3;i++){float k=float(i),g=floor(time*2.7+k*1.3);if(hash21(vec2(g,k+seed+31.))>hairs*amt*.55)continue;vec2 r=hash22(vec2(g+k,seed+k*3.))*vec2(asp,1.);mul*=1.-.72*streak(p,r+(hash22(vec2(f,k))-.5)*.004,hash11(g+k)*6.28,mix(24.,70.,hash11(g*2.+k))/h,(hash11(g+k*9.)-.5)*.9,px*1.05);}
  if(stain>0.){float g=floor(time*1.3),b=smoothstep(.62,.78,fbm(p*1.4+hash22(vec2(g,seed))*40.))*step(hash21(vec2(g,seed+77.)),stain*amt+.15);mul*=1.-b*.22*stain*amt*2.;add+=b*(1.-b)*.10*stain*amt;}
  c=c*mul*(1.+(hash11(f+seed)-.55)*.22*flick*amt+(vnoise(vec2(time*3.,seed))-.5)*.14*flick*amt);return c+add*(1.-sat(c)*.5);}
vec4 effect(vec2 uv){
  float ft=p_fps>0.?floor(time*p_fps+1e-3)/p_fps:time;vec2 w=(vec2(vnoise(vec2(ft*3.1,seed)),vnoise(vec2(ft*3.7,seed+9.)))-.5)*p_age*7.*uscale/res;vec2 p=(uv-.5)*(1.-p_age*.012)+.5+w;
  vec4 q=unpre(S(p));vec3 c=q.rgb,o=c;vec4 b=S(p+vec2(1.6,0.)*uscale/res)+S(p-vec2(1.6,0.)*uscale/res)+S(p+vec2(0.,1.6)*uscale/res)+S(p-vec2(0.,1.6)*uscale/res);c=mix(c,unpre(b*.25).rgb,.5);
  float y=dot(sat(c),p_tone==1?vec3(.3,.6,.1):vec3(.22,.6,.18));y=sc(vec3(y),.42,.42).r*.93+.045;
  if(p_tone==0)c=mix(vec3(.13,.075,.035),vec3(1.,.93,.77),y)*mix(vec3(1.,.93,.80),vec3(1),y);else if(p_tone==1)c=vec3(y);else if(p_tone==3)c=mix(vec3(.02,.07,.13),vec3(.86,.98,1.),y);
  else{c=sc(sat(c),.12,.45);c=mix(vec3(luma(c)),c,.72)*vec3(1.06,.97,.80)+vec3(.075,.05,.045);}
  c=mix(o,c,p_tone_amount);vec2 v=(uv-.5)*vec2(1.,.92)*2.;float d=length(v);float br=1.+.04*(vnoise(vec2(ft*5.,seed+3.))-.5);c*=1.-p_vignette*.8*smoothstep(.6*br,1.6,d);
  c=grainOn(c,grain(uv,3.*uscale,.6,p_fps),p_grain*.9,p_tone==2?.35:0.,.8,.4);c=damage(c,uv,p_age,.6,.7,.4,.3,.75,1.);return pre(vec4(c,q.a));}

/*! {"id":"super8","name":"Super 8","desc":"Home-movie look: soft, warm, grainy, with rounded gate and light wobble","tags":"8mm home movie retro 1970s kodachrome vintage","params":{"amount":{"type":"float","default":1,"min":0,"max":1,"desc":"Colour and softness"},"grain":{"type":"float","default":0.55,"min":0,"max":1},"gate":{"type":"float","default":1,"min":0,"max":1,"desc":"Rounded frame edge"},"wear":{"type":"float","default":0.35,"min":0,"max":1},"warmth":{"type":"float","default":0.28,"min":-1,"max":1},"fps":{"type":"float","default":18,"min":0,"max":30}},"presets":{"family_1974":{},"sunny_beach":{"warmth":0.5,"grain":0.4,"wear":0.2},"cold_reel":{"warmth":-0.35,"wear":0.5},"no_frame":{"gate":0}}} */
vec3 dayLMS(float m,float g){ // Bradford cone response of daylight at mired m, g = green/magenta
  float t=1e6/clamp(m,40.,250.),x=t<=7000.?.244063+99.11/t+2.9678e6/(t*t)-4.607e9/(t*t*t):.23704+247.48/t+1.9018e6/(t*t)-2.0064e9/(t*t*t),y=-3.*x*x+2.87*x-.275;
  x+=g*.012;y-=g*.034;return mat3(.8951,-.7502,.0389,.2664,1.7135,-.0685,-.1614,.0367,1.0296)*vec3(x/y,1.,(1.-x-y)/y);}
vec3 wb(vec3 l,float t,float g){ // linear RGB; t warm(+)/cool(-), g magenta(+)/green(-), both -1..1
  vec3 k=dayLMS(153.8+t*95.,g)/dayLMS(153.8,0.);
  return mat3(2.538448,-.146,-.042288,-1.293482,1.116622,-.07159,-.040243,-.022328,1.022507)*(k*(mat3(.422658,.055691,.021379,.491357,.961556,.087644,.027364,.023189,.980743)*l));}
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec2 gr2(vec2 p,float s,vec2 o){float c=cos(s),n=sin(s);return mat2(c,n,-n,c)*p+o;}
vec3 grain(vec2 uv,float size,float rough,float fps){ // three grain fields; size in buffer px. Finer than a pixel fades out like a real downscale
  vec2 p=uv*res;float f=fps>0.?floor(time*fps+1e-3):0.,z=max(size,.9);vec2 o=(hash22(vec2(f,seed+1.7))*811.);vec3 g;
  for(int i=0;i<3;i++){vec2 q=o+float(i)*vec2(61.7,23.9);
    float a=vnoise(gr2(p/z,.5+float(i),q))-.5,b=vnoise(gr2(p/(z*.61),2.1+float(i),q.yx))-.5,c=vnoise(gr2(p/(z*1.9),3.7+float(i),q+9.))-.5;g[i]=(a*1.+b*.8+c*rough*1.1)/(1.25+rough*.35);}
  g*=1.+rough*1.4*(vnoise(gr2(p/(z*5.),1.1,o))-.5);return g*2.1*min(1.,pow(size/.9,.8));}
vec3 grainOn(vec3 c,vec3 g,float amt,float col,float lo,float hi){ // density-like: strongest in the midtones, clean blacks and whites
  float y=sat(luma(c)),w=mix(lo,1.,smoothstep(.02,.38,y))*mix(1.,hi,smoothstep(.45,.95,y))*smoothstep(-.02,.08,y);vec3 n=mix(vec3(g.x),g*vec3(1.05,.9,1.25),col);
  return c+n*amt*.2*w*(.55+.45*sqrt(max(4.*y*(1.-y),0.)));}
float streak(vec2 p,vec2 a,float ang,float len,float bend,float w){vec2 q=rot(-ang)*(p-a);q.y+=bend*(q.x*q.x-len*len*.3)/max(len,1e-3)+.12*len*sin(q.x/len*5.+bend*20.);return smoothstep(w,w*.25,abs(q.y))*smoothstep(len,len*.8,abs(q.x));}
vec3 damage(vec3 c,vec2 uv,float amt,float scr,float dust,float hairs,float stain,float flick,float size){
  float asp=res.x/res.y,h=1080./size,px=max(1.2/h,.8/res.y),f=floor(time*18.+1e-3);vec2 p=vec2(uv.x*asp,uv.y);float add=0.,mul=1.;
  for(int i=0;i<5;i++){float k=float(i),g=floor(time*(1.1+k*.7)+k*3.),on=step(hash21(vec2(g,k+seed)),scr*amt*.85);if(on<.5)continue; // running vertical scratches
    float x=hash21(vec2(g,k+7.+seed))*asp+(vnoise(vec2(uv.y*2.5+time*9.,k+g))-.5)*.006+(hash21(vec2(f,k))-.5)*.0025,br=smoothstep(.32,.6,vnoise(vec2(uv.y*5.-time*23.,k*9.+g)));
    float s=smoothstep(px*(.7+hash11(k+g)),0.,abs(p.x-x))*br;if(hash11(g+k*3.1)<.6)add+=s*.5;else mul*=1.-s*.6;}
  for(int i=0;i<22;i++){float k=float(i);vec2 r=hash22(vec2(f*1.7+k*13.1,seed+k));if(hash21(vec2(f+k*5.3,k+seed+2.))>dust*amt*.85)continue; // specks, new every film frame
    float s=mix(.9,6.5,pow(hash11(k*7.7+f),3.))*1.7/h;vec2 d=(p-r*vec2(asp,1.));float a=atan(d.y,d.x),R=s*(1.+.24*sin(a+k)+.2*sin(a*2.+k*2.+f)+.1*sin(a*5.+k*3.)+.07*sin(a*9.+f));float m=smoothstep(R+px,R-px*.4,length(d));if(hash11(k+f*3.)<.55)mul*=1.-m*.82;else add+=m*.72;}
  for(int i=0;i<3;i++){float k=float(i),g=floor(time*2.7+k*1.3);if(hash21(vec2(g,k+seed+31.))>hairs*amt*.55)continue;vec2 r=hash22(vec2(g+k,seed+k*3.))*vec2(asp,1.);mul*=1.-.72*streak(p,r+(hash22(vec2(f,k))-.5)*.004,hash11(g+k)*6.28,mix(24.,70.,hash11(g*2.+k))/h,(hash11(g+k*9.)-.5)*.9,px*1.05);}
  if(stain>0.){float g=floor(time*1.3),b=smoothstep(.62,.78,fbm(p*1.4+hash22(vec2(g,seed))*40.))*step(hash21(vec2(g,seed+77.)),stain*amt+.15);mul*=1.-b*.22*stain*amt*2.;add+=b*(1.-b)*.10*stain*amt;}
  c=c*mul*(1.+(hash11(f+seed)-.55)*.22*flick*amt+(vnoise(vec2(time*3.,seed))-.5)*.14*flick*amt);return c+add*(1.-sat(c)*.5);}
vec4 effect(vec2 uv){
  float ft=p_fps>0.?floor(time*p_fps+1e-3)/p_fps:time;vec2 px=uscale/res;vec2 w=(vec2(vnoise(vec2(ft*2.7,seed)),vnoise(vec2(ft*4.1,seed+9.)))-.5)*vec2(5.,9.)*px*p_wear;vec2 p=(uv-.5)*(1.-.008*p_wear)+.5+w;
  vec4 s=S(p)*2.;for(int i=0;i<8;i++){float a=float(i)*PI/4.+.3;s+=S(p+vec2(cos(a),sin(a))*(mod(float(i),2.)*1.4+1.6)*px*p_amount);}vec4 q=unpre(s/10.);vec3 c=q.rgb;
  vec3 l=wb(toLin(max(c,0.)),p_warmth*.55,.04);vec3 r=toSrgb(l);r=sc(r,.3,.45);r=mix(vec3(luma(r)),r,vec3(1.04,1.02,.94));r=r*vec3(.97,.955,.88)+vec3(.045,.022,.03);r.r=mix(r.r,sc(r,.2,.4).r,.6);
  c=mix(c,r,p_amount);c*=1.+(vnoise(vec2(ft*6.,seed+5.))-.5)*.16*p_wear;
  vec2 e=(uv-.5)*2.;c*=1.-.38*p_amount*smoothstep(.5,1.45,length(e));c+=vec3(.55,.2,.06)*smoothstep(.72,1.25,e.x+.25*vnoise(vec2(uv.y*2.+ft*.6,ft*.9))-.15)*.35*p_amount*vnoise(vec2(ft*.8,seed+2.));
  c=grainOn(c,grain(uv,3.6*uscale,.7,p_fps),p_grain,.22,.85,.4);c=damage(c,uv,p_wear*.75,.35,.7,.4,.1,.2,1.1);
  vec2 g=(uv-.5)*res;float R=min(res.x,res.y),n=(vnoise(uv*res/R*26.)-.5)*.004*R,D=sdBox(g-w*res*.4,res*.5-R*.018,R*.075)+n;float m=smoothstep(R*.004,-R*.006,D);c=mix(c,c*m+vec3(.012,.008,.006)*(1.-m),p_gate);return pre(vec4(c,q.a));}

/*! {"id":"film_16mm","name":"16mm Film","desc":"Documentary-stock look: gentle softness, dense colour, visible grain","tags":"16mm indie documentary bolex analog","params":{"amount":{"type":"float","default":0.8,"min":0,"max":1},"grain":{"type":"float","default":0.5,"min":0,"max":1},"halation":{"type":"float","default":0.35,"min":0,"max":1},"weave":{"type":"float","default":0.35,"min":0,"max":1},"warmth":{"type":"float","default":0.15,"min":-1,"max":1}},"inputs":{"h1":{"op":"blur","radius":"44","pre":"hi"}},"presets":{"documentary":{},"cold_stock":{"warmth":-0.4,"grain":0.6},"summer_roll":{"warmth":0.5,"halation":0.55},"clean_scan":{"grain":0.3,"weave":0.1,"halation":0.2}}} */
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
vec2 gr2(vec2 p,float s,vec2 o){float c=cos(s),n=sin(s);return mat2(c,n,-n,c)*p+o;}
vec3 grain(vec2 uv,float size,float rough,float fps){ // three grain fields; size in buffer px. Finer than a pixel fades out like a real downscale
  vec2 p=uv*res;float f=fps>0.?floor(time*fps+1e-3):0.,z=max(size,.9);vec2 o=(hash22(vec2(f,seed+1.7))*811.);vec3 g;
  for(int i=0;i<3;i++){vec2 q=o+float(i)*vec2(61.7,23.9);
    float a=vnoise(gr2(p/z,.5+float(i),q))-.5,b=vnoise(gr2(p/(z*.61),2.1+float(i),q.yx))-.5,c=vnoise(gr2(p/(z*1.9),3.7+float(i),q+9.))-.5;g[i]=(a*1.+b*.8+c*rough*1.1)/(1.25+rough*.35);}
  g*=1.+rough*1.4*(vnoise(gr2(p/(z*5.),1.1,o))-.5);return g*2.1*min(1.,pow(size/.9,.8));}
vec3 grainOn(vec3 c,vec3 g,float amt,float col,float lo,float hi){ // density-like: strongest in the midtones, clean blacks and whites
  float y=sat(luma(c)),w=mix(lo,1.,smoothstep(.02,.38,y))*mix(1.,hi,smoothstep(.45,.95,y))*smoothstep(-.02,.08,y);vec3 n=mix(vec3(g.x),g*vec3(1.05,.9,1.25),col);
  return c+n*amt*.2*w*(.55+.45*sqrt(max(4.*y*(1.-y),0.)));}
vec4 hi(vec2 uv){vec4 q=texture(tex,uv);vec3 c=unpre(q).rgb;return vec4(toLin(max(c,0.))*smoothstep(.62,.98,luma(c)),1.)*q.a;}
vec4 effect(vec2 uv){
  float ft=floor(time*24.+1e-3)/24.;vec2 px=uscale/res,w=(vec2(vnoise(vec2(ft*2.3,seed)),vnoise(vec2(ft*3.1,seed+9.)))-.5)*vec2(3.,6.)*px*p_weave;vec2 p=(uv-.5)*(1.-.006*p_weave)+.5+w;
  vec4 s=S(p)*2.;for(int i=0;i<6;i++){float a=float(i)*PI/3.;s+=S(p+vec2(cos(a),sin(a))*1.25*px*p_amount);}vec4 q=unpre(s/8.);vec3 c=q.rgb,l=toLin(max(c,0.));
  vec3 h=texture(h1,uv).rgb;l+=vec3(1.,.28,.1)*max(luma(h)-luma(hi(uv).rgb)*.7,0.)*p_halation*.8;l=wb(l,p_warmth*.6,0.);vec3 r=sc(toSrgb(l),.26,.43);r=r*vec3(.955,.96,.93)+vec3(.022,.028,.036);
  vec3 o=toLab(r);float C=length(o.yz);o.yz*=1.08;o.x-=C*.18;r=fromLab(o,1.);c=mix(c,r,p_amount);return pre(vec4(grainOn(c,grain(uv,2.8*uscale,.6,24.),p_grain*.9,.3,.8,.35),q.a));}

/*! {"id":"film_look","name":"Film Look","desc":"One effect for the whole film chain: tone, split tone, halation, bloom, grain, vignette, weave","tags":"film look creator filmconvert dehancer cinematic print","params":{"amount":{"type":"float","default":0.8,"min":0,"max":1,"desc":"Tone and colour"},"contrast":{"type":"float","default":0.3,"min":-1,"max":1},"fade":{"type":"float","default":0.18,"min":0,"max":1,"desc":"Lifted blacks"},"density":{"type":"float","default":0.45,"min":0,"max":1,"desc":"Subtractive colour: rich colours get deeper"},"temperature":{"type":"float","default":0.05,"min":-1,"max":1},"split_tone":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Teal shadows, warm lights"},"halation":{"type":"float","default":0.35,"min":0,"max":1},"bloom":{"type":"float","default":0.2,"min":0,"max":1},"grain":{"type":"float","default":0.28,"min":0,"max":1},"grain_size":{"type":"float","default":2,"min":0.6,"max":8,"unit":"px"},"vignette":{"type":"float","default":0.2,"min":0,"max":1},"weave":{"type":"float","default":0,"min":0,"max":1},"flicker":{"type":"float","default":0,"min":0,"max":1}},"inputs":{"h1":{"op":"blur","radius":"42","pre":"hi"},"h2":{"op":"blur","radius":"150","pre":"hi"}},"presets":{"cinema_print":{},"clean_35":{"fade":0.05,"grain":0.16,"halation":0.2,"split_tone":0.2,"density":0.35},"indie":{"contrast":0.12,"fade":0.4,"grain":0.45,"grain_size":2.6,"split_tone":0.5,"density":0.3},"night_city":{"halation":0.9,"bloom":0.45,"temperature":-0.18,"density":0.6,"split_tone":0.5},"warm_nostalgia":{"temperature":0.35,"fade":0.45,"grain":0.5,"bloom":0.4,"halation":0.5,"weave":0.25},"rough_reel":{"grain":0.65,"grain_size":3.2,"weave":0.6,"flicker":0.5,"fade":0.3,"vignette":0.45}}} */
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
vec2 gr2(vec2 p,float s,vec2 o){float c=cos(s),n=sin(s);return mat2(c,n,-n,c)*p+o;}
vec3 grain(vec2 uv,float size,float rough,float fps){ // three grain fields; size in buffer px. Finer than a pixel fades out like a real downscale
  vec2 p=uv*res;float f=fps>0.?floor(time*fps+1e-3):0.,z=max(size,.9);vec2 o=(hash22(vec2(f,seed+1.7))*811.);vec3 g;
  for(int i=0;i<3;i++){vec2 q=o+float(i)*vec2(61.7,23.9);
    float a=vnoise(gr2(p/z,.5+float(i),q))-.5,b=vnoise(gr2(p/(z*.61),2.1+float(i),q.yx))-.5,c=vnoise(gr2(p/(z*1.9),3.7+float(i),q+9.))-.5;g[i]=(a*1.+b*.8+c*rough*1.1)/(1.25+rough*.35);}
  g*=1.+rough*1.4*(vnoise(gr2(p/(z*5.),1.1,o))-.5);return g*2.1*min(1.,pow(size/.9,.8));}
vec3 grainOn(vec3 c,vec3 g,float amt,float col,float lo,float hi){ // density-like: strongest in the midtones, clean blacks and whites
  float y=sat(luma(c)),w=mix(lo,1.,smoothstep(.02,.38,y))*mix(1.,hi,smoothstep(.45,.95,y))*smoothstep(-.02,.08,y);vec3 n=mix(vec3(g.x),g*vec3(1.05,.9,1.25),col);
  return c+n*amt*.2*w*(.55+.45*sqrt(max(4.*y*(1.-y),0.)));}
vec4 hi(vec2 uv){vec4 q=texture(tex,uv);vec3 c=unpre(q).rgb;return vec4(toLin(max(c,0.))*smoothstep(.6,.98,luma(c)),1.)*q.a;}
vec4 effect(vec2 uv){
  float ft=floor(time*24.+1e-3)/24.;vec2 w=(vec2(vnoise(vec2(ft*2.3,seed)),vnoise(vec2(ft*3.1,seed+9.)))-.5)*vec2(5.,9.)*uscale/res*p_weave;vec4 q=unpre(S((uv-.5)*(1.-.012*p_weave)+.5+w));vec3 c=q.rgb,l=toLin(max(c,0.));
  vec3 a=texture(h1,uv).rgb,b=texture(h2,uv).rgb;l+=vec3(1.,.27,.09)*(max(luma(a)-luma(hi(uv).rgb)*.7,0.)*1.1+luma(b)*.12)*p_halation;l+=(a*.25+b*.6)*p_bloom*.7;l=wb(l,p_temperature,0.);
  vec3 g=toSrgb(l);g=mix(g,.78+.24*(1.-exp(-(max(g,.78)-.78)/.24)),step(.78,g));g=sc(g,p_contrast*.8,.43);vec3 o=toLab(g);float C=length(o.yz),L=sat(o.x),k=1.-.65*skinMask(g);
  o.x-=C*p_density*.5;o.yz*=1.+p_density*.16*k;o.yz+=k*p_split_tone*(vec2(-.035,-.022)*(1.-smoothstep(.1,.65,L))*smoothstep(0.,.2,L)+vec2(.012,.036)*smoothstep(.45,.95,L)*(1.-.5*smoothstep(.93,1.,L)));
  o.x=mix(o.x,.14+o.x*.845,p_fade*.8);g=fromLab(o,1.02);c=mix(c,g,p_amount);
  c*=1.-p_vignette*.7*smoothstep(.45,1.5,length((uv-.5)*2.));c*=1.+(vnoise(vec2(ft*7.,seed+4.))-.5)*.22*p_flicker;return pre(vec4(grainOn(c,grain(uv,p_grain_size,.5,24.),p_grain,.25,.7,.3),q.a));}

/*! {"id":"polaroid","name":"Instant Photo","desc":"Creamy, slightly faded instant-camera colour, with an optional white frame","tags":"polaroid instax instant camera retro frame","params":{"amount":{"type":"float","default":0.85,"min":0,"max":1},"fade":{"type":"float","default":0.4,"min":0,"max":1},"warmth":{"type":"float","default":0.25,"min":-1,"max":1},"frame":{"type":"float","default":0,"min":0,"max":1,"desc":"1 shows the white instant-photo border"},"frame_color":{"type":"color","default":"#F4F1EA"}},"presets":{"sx70":{},"expired":{"fade":0.75,"warmth":0.5},"cold_pack":{"warmth":-0.4,"fade":0.5},"with_border":{"frame":1}}} */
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
vec2 gr2(vec2 p,float s,vec2 o){float c=cos(s),n=sin(s);return mat2(c,n,-n,c)*p+o;}
vec3 grain(vec2 uv,float size,float rough,float fps){ // three grain fields; size in buffer px. Finer than a pixel fades out like a real downscale
  vec2 p=uv*res;float f=fps>0.?floor(time*fps+1e-3):0.,z=max(size,.9);vec2 o=(hash22(vec2(f,seed+1.7))*811.);vec3 g;
  for(int i=0;i<3;i++){vec2 q=o+float(i)*vec2(61.7,23.9);
    float a=vnoise(gr2(p/z,.5+float(i),q))-.5,b=vnoise(gr2(p/(z*.61),2.1+float(i),q.yx))-.5,c=vnoise(gr2(p/(z*1.9),3.7+float(i),q+9.))-.5;g[i]=(a*1.+b*.8+c*rough*1.1)/(1.25+rough*.35);}
  g*=1.+rough*1.4*(vnoise(gr2(p/(z*5.),1.1,o))-.5);return g*2.1*min(1.,pow(size/.9,.8));}
vec3 grainOn(vec3 c,vec3 g,float amt,float col,float lo,float hi){ // density-like: strongest in the midtones, clean blacks and whites
  float y=sat(luma(c)),w=mix(lo,1.,smoothstep(.02,.38,y))*mix(1.,hi,smoothstep(.45,.95,y))*smoothstep(-.02,.08,y);vec3 n=mix(vec3(g.x),g*vec3(1.05,.9,1.25),col);
  return c+n*amt*.2*w*(.55+.45*sqrt(max(4.*y*(1.-y),0.)));}
vec3 look(vec3 c){vec3 l=wb(toLin(max(c,0.)),p_warmth*.5,.05);vec3 r=sc(toSrgb(l),.12,.45);r=vec3(.075,.085,.10)*(.4+p_fade)+r*(vec3(.93,.925,.86)-p_fade*vec3(.04,.05,.09));vec3 o=toLab(r);float L=sat(o.x);o.yz*=1.-.22*p_fade;o.yz+=vec2(-.016,-.008)*(1.-smoothstep(.2,.6,L))+vec2(.004,.02)*smoothstep(.5,1.,L);return fromLab(o,1.);}
vec4 effect(vec2 uv){
  float R=min(res.x,res.y),f=p_frame;vec2 h=res*.5-R*vec2(.05,.05)*f;h.y-=R*.055*f;vec2 c0=vec2(res*.5)-vec2(0.,R*.055*f),q=(uv*res-c0);vec2 p=q/(h*2.)+.5;vec4 s=unpre(S(mix(uv,p,f)));vec3 c=mix(s.rgb,look(s.rgb),p_amount);
  c*=1.-.3*p_amount*smoothstep(.6,1.5,length((mix(uv,p,f)-.5)*2.));c=grainOn(c,grain(uv,2.2*uscale,.4,0.),.12*p_amount,.2,.6,.5);float d=sdBox(q,h,R*.008),m=smoothstep(1.,-1.,d);
  float paper=1.-.03*fbm(uv*res/R*9.);vec3 fr=p_frame_color.rgb*paper*(1.-.22*exp(-max(d,0.)/(R*.006)));return mix(pre(vec4(c,s.a)),vec4(mix(fr,c,m),1.),f);}

/*! {"id":"faded","name":"Faded Film","desc":"Lifted blacks and quiet colour, the everyday matte look","tags":"matte washed out vintage lifted blacks instagram film fade","params":{"amount":{"type":"float","default":0.5,"min":0,"max":1},"shadow_tint":{"type":"color","default":"#2B3A4A","desc":"Colour of the lifted blacks"},"saturation":{"type":"float","default":0.86,"min":0,"max":2},"highlights":{"type":"float","default":0.3,"min":0,"max":1,"desc":"Dulls the whites"}},"presets":{"matte":{"shadow_tint":"#303030"},"cool_matte":{"shadow_tint":"#22384E","amount":0.6},"warm_matte":{"shadow_tint":"#4A3626","amount":0.55,"highlights":0.45},"green_matte":{"shadow_tint":"#26402F"},"washed":{"amount":0.95,"saturation":0.65,"highlights":0.6}}} */
vec3 fit(vec3 l,float top){ // pull out-of-gamut linear colour back towards its own grey instead of clipping a channel
  float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));
  float M=max(l.r,max(l.g,l.b));if(M>top&&M>y)l=mix(vec3(y),l,max(top-y,0.)/(M-y));return l;}
float top_(vec3 l){return max(1.,max(l.r,max(l.g,l.b)));}
vec3 toLab(vec3 c){return lin2oklab(toLin(c));}
vec3 fromLab(vec3 l,float top){return toSrgb(fit(oklab2lin(l),top));}
vec3 grade(vec3 c,vec2 uv){vec3 t=p_shadow_tint.rgb*1.05;vec3 q=sat(c);vec3 r=t*p_amount+q*(1.-t*p_amount*vec3(1.));r=mix(r,r*(1.-.1*p_highlights)-.0,smoothstep(.4,1.,luma(r)));r+=(q-.5)*.06*p_amount;vec3 o=toLab(r);o.yz*=mix(1.,p_saturation,smoothstep(0.,.5,p_amount));return fromLab(o,top_(toLin(c)));}

/*! {"id":"light_leak_film","name":"Film Light Leak","desc":"Orange and red light creeping in from the film edge","tags":"light leak burn edge retro analog","params":{"amount":{"type":"float","default":0.65,"min":0,"max":2},"side":{"type":"enum","options":["right","left","top","bottom","both"],"default":"both"},"reach":{"type":"float","default":0.32,"min":0.05,"max":1,"desc":"How far the light comes in"},"speed":{"type":"float","default":0.5,"min":0,"max":4},"pulse":{"type":"float","default":0.4,"min":0,"max":1,"desc":"How much it comes and goes"},"inner":{"type":"color","default":"#FFB45A"},"outer":{"type":"color","default":"#E2280F"}},"presets":{"roll_end":{"reach":0.55,"amount":0.95,"side":"right"},"soft_edge":{"reach":0.28,"amount":0.55,"pulse":0.2},"magenta_leak":{"inner":"#FF9AC8","outer":"#B0128A"},"sunrise":{"side":"bottom","reach":0.55,"inner":"#FFE0A0","outer":"#F0641E"}}} */
vec4 effect(vec2 uv){
  vec4 q=texture(tex,uv);float t=time*p_speed+seed*.37;vec2 p=p_side==0?vec2(1.-uv.x,uv.y):p_side==1?uv:p_side==2?uv.yx:p_side==3?vec2(1.-uv.y,uv.x):vec2(min(uv.x*1.35,1.-uv.x),uv.y+step(uv.x,.45)*3.7);
  float n=fbm3(vec3(p.y*1.6,p.x*.8,t*.5)),m=vnoise(vec2(p.y*3.1+t*.4,t*.35+7.)),r=p_reach*(.35+1.15*n*mix(1.,m*1.8,p_pulse)),e=exp(-pow(p.x/max(r*.55,.01),1.6))*mix(1.,.35+.9*vnoise(vec2(t*.9,seed)),p_pulse);
  vec3 a=toLin(p_outer.rgb),b=toLin(p_inner.rgb),g=mix(a,b,smoothstep(.25,.85,e))*e*1.6+vec3(1.,.95,.8)*pow(e,6.)*.4;vec3 l=toLin(unpre(q).rgb);l=l+g*p_amount*(1.-.35*sat(l));float M=max(l.r,max(l.g,l.b));l=M>1.?mix(l/M,vec3(1),sat((M-1.)*.35)):l;return vec4(toSrgb(l)*q.a,q.a);}

/*! {"id":"film_burn","name":"Film Burn","desc":"Roll-end burn: hot white, yellow and red light sweeping over the picture","tags":"film burn transition overlay roll out flash","params":{"amount":{"type":"float","default":1,"min":0,"max":2},"coverage":{"type":"float","default":0.5,"min":0,"max":1,"desc":"How much of the frame burns"},"speed":{"type":"float","default":1,"min":0,"max":5},"scale":{"type":"float","default":1,"min":0.3,"max":4},"heat":{"type":"float","default":0.6,"min":0,"max":1,"desc":"White-hot centre"}},"presets":{"flicker_burn":{"speed":2.4,"coverage":0.55},"slow_glow":{"speed":0.35,"coverage":0.46,"heat":0.35},"full_burn":{"coverage":0.85,"amount":1.4,"heat":0.9},"corner_kiss":{"coverage":0.46,"speed":0.7}}} */
vec4 effect(vec2 uv){
  vec4 q=texture(tex,uv);float asp=res.x/res.y,t=time*p_speed;vec2 p=(uv-.5)*vec2(asp,1.)/p_scale;vec2 w=vec2(fbm3(vec3(p*.8,t*.45+seed)),fbm3(vec3(p*.8+7.3,t*.4+seed)))-.5;
  float n=fbm3(vec3(p*.55+w*1.1+vec2(t*.22,0.),t*.3+seed*.1)),edge=pow(abs(uv.x-.5)*2.,2.)*.24+pow(abs(uv.y-.5)*2.,3.)*.08,f=n+edge+.06*sin(t*9.+seed)*vnoise(vec2(t*4.,3.)),th=mix(.8,.16,p_coverage);float e=smoothstep(th-.03,th+.34,f);
  vec3 g=vec3(1.,.10,.015)*smoothstep(0.,.3,e)*.75+vec3(1.,.42,.05)*smoothstep(.2,.6,e)+vec3(1.,.9,.6)*smoothstep(.5,1.,e)*1.7*p_heat;
  vec3 l=toLin(unpre(q).rgb);l=l*(1.-.4*e)+g*p_amount;l=mix(l,l/(1.+max(l-1.,0.)*.7),1.);return vec4(toSrgb(l)*q.a,q.a);}

/*! {"id":"flicker","name":"Flicker","desc":"Uneven brightness from frame to frame: old projector, bad lamp, candle","tags":"brightness flicker lamp projector candle fluorescent","params":{"amount":{"type":"float","default":0.35,"min":0,"max":1},"type":{"type":"enum","options":["projector","candle","fluorescent","failing_lamp"],"default":"projector"},"speed":{"type":"float","default":1,"min":0.1,"max":5},"color":{"type":"float","default":0.2,"min":0,"max":1,"desc":"Colour drift with the flicker"}},"presets":{"projector":{},"candle":{"type":"candle","amount":0.45,"color":0.5},"fluorescent":{"type":"fluorescent","amount":0.3,"color":0.3},"horror_lamp":{"type":"failing_lamp","amount":0.9,"color":0.15}}} */
vec3 grade(vec3 c,vec2 uv){float t=time*p_speed,f;vec3 k=vec3(1);
  if(p_type==0){float h=floor(time*24.*min(p_speed,2.5)+1e-3);f=(hash11(h+seed)-.5)*.7+(vnoise(vec2(t*3.,seed))-.5)*.6-.12;f*=.9;k=vec3(1.03,1.,.94);}
  else if(p_type==1){f=(vnoise(vec2(t*5.,seed))-.55)*.9+(vnoise(vec2(t*13.,seed+4.))-.5)*.45;k=vec3(1.12,.98,.74);}
  else if(p_type==2){f=-.32*step(.5,vnoise(vec2(t*11.,seed)))*step(.35,vnoise(vec2(t*1.7,seed+8.)))+(hash11(floor(time*30.)+seed)-.5)*.12;k=vec3(.94,1.05,.98);}
  else{float g=step(.42,vnoise(vec2(t*2.2,seed)));f=g*(-1.7*step(.4,hash11(floor(t*18.)+seed)))-.3;k=vec3(1.05,1.,.85);}
  return toSrgb(toLin(c)*exp2(f*p_amount*1.8)*mix(vec3(1),k,p_color*p_amount*1.6));}

/*! {"id":"film_gate","name":"Film Gate","desc":"Rounded, slightly rough frame edge with aspect ratio, as scanned from the film","tags":"aspect ratio border sprocket frame scan matte","params":{"format":{"type":"enum","options":["super8","academy_1_37","film_16mm","widescreen_1_85","scope_2_39","full"],"default":"super8"},"corner":{"type":"float","default":0.05,"min":0,"max":0.3,"desc":"Corner rounding"},"margin":{"type":"float","default":0.02,"min":0,"max":0.2,"desc":"Border width"},"roughness":{"type":"float","default":0.4,"min":0,"max":1},"softness":{"type":"float","default":0.35,"min":0,"max":1},"color":{"type":"color","default":"#050403"}},"presets":{"super8":{},"academy":{"format":"academy_1_37","corner":0.03},"scope":{"format":"scope_2_39","corner":0.012,"margin":0,"roughness":0.15},"rough_scan":{"format":"full","corner":0.06,"margin":0.035,"roughness":1,"softness":0.6}}} */
vec4 effect(vec2 uv){
  float A=p_format==0?1.36:p_format==1?1.37:p_format==2?1.66:p_format==3?1.85:p_format==4?2.39:res.x/res.y,R=min(res.x,res.y);vec2 m=res-p_margin*R*2.,h=m.x/m.y>A?vec2(m.y*A,m.y):vec2(m.x,m.x/A);
  vec2 p=(uv-.5)*res;float n=(fbm(uv*res/R*22.+seed)-.5)*p_roughness*.018*R,d=sdBox(p,h*.5,p_corner*R)+n,s=max(p_softness*.012*R,.7);float k=smoothstep(s,-s,d);vec4 c=texture(tex,uv);
  vec3 e=vec3(1.,.45,.15)*exp(-abs(d)/(R*.004))*.10*p_roughness;return vec4(mix(p_color.rgb,c.rgb,k)+e*k,mix(p_color.a,c.a,k));}

/*! {"id":"film_negative","name":"Film Negative","desc":"Orange-mask colour negative, or turns a scanned negative into a positive","tags":"negative scan invert c41 darkroom contact","params":{"mode":{"type":"enum","options":["make_negative","develop_scan"],"default":"make_negative"},"mask":{"type":"color","default":"#E08A4A","desc":"Colour of the clear film base"},"contrast":{"type":"float","default":0.2,"min":-1,"max":1},"amount":{"type":"float","default":1,"min":0,"max":1}},"presets":{"color_negative":{},"bw_negative":{"mask":"#C9CCD0"},"develop_scan":{"mode":"develop_scan"}}} */
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec3 grade(vec3 c,vec2 uv){vec3 m=max(toLin(p_mask.rgb),.02),l=max(toLin(c),1e-4),r;
  if(p_mode==0){float mono=step(length(p_mask.rgb-luma(p_mask.rgb)),.05);vec3 q=mix(l,vec3(dot(l,vec3(.2126,.7152,.0722))),mono);vec3 d=pow(q/.9,vec3(.42));r=toSrgb(m*exp(-d*2.6));r=sc(r,p_contrast*.6,.45);}
  else{vec3 d=max(-log(l/m),0.)/2.6;r=toSrgb(pow(d,vec3(2.38))*.9);r=sc(r,p_contrast,.4);}return mix(c,r,p_amount);}

/*! {"id":"tintype","name":"Tintype","desc":"Wet-plate portrait: dark, silvery, blue-blind, with streaked edges","tags":"wet plate collodion daguerreotype ambrotype 1860s antique portrait","params":{"amount":{"type":"float","default":1,"min":0,"max":1},"edges":{"type":"float","default":0.7,"min":0,"max":1,"desc":"Chemical streaks around the frame"},"contrast":{"type":"float","default":0.45,"min":0,"max":1},"warmth":{"type":"float","default":0.35,"min":0,"max":1},"softness":{"type":"float","default":0.4,"min":0,"max":1,"desc":"Blur towards the edges"}},"inputs":{"b1":{"op":"blur","radius":"26"}},"presets":{"wet_plate":{},"clean_plate":{"edges":0.2,"softness":0.2},"daguerreotype":{"warmth":0,"contrast":0.65,"edges":0.45}}} */
vec3 sc(vec3 x,float k,float p){ // contrast around p that keeps black and white in place; negative values flatten
  if(k<=0.)return p+(x-p)*(1.+k);float g=exp2(k*1.3);
  vec3 a=p*pow(max(x,0.)/p,vec3(g)),b=1.-(1.-p)*pow(max(1.-x,0.)/(1.-p),vec3(g));return mix(mix(a,b,step(p,x)),x,step(1.,x));}
vec4 effect(vec2 uv){
  float asp=res.x/res.y;vec2 v=(uv-.5)*2.;float r=length(v*vec2(1.,.95));vec4 q=unpre(mix(texture(tex,uv),texture(b1,uv),smoothstep(.45,1.35,r)*p_softness));vec3 c=q.rgb;float y=dot(sat(c),vec3(.08,.37,.55));y=pow(y,.82);y=sc(vec3(y),p_contrast*.75,.42).r*.86+.02;
  vec2 p=uv*vec2(asp,1.);float st=fbm(vec2(p.x*7.+seed,p.y*1.3)+fbm(p*3.)*1.2),ed=max(abs(v.x),abs(v.y)),e=smoothstep(.55,.95,ed+(st-.5)*.6);float dust=smoothstep(.985,1.,vnoise(p*170.+seed))*.5+smoothstep(.80,.9,fbm(p*vec2(3.,2.)+4.))*.12;
  y=mix(y,y*.18+.05*st,e*p_edges);y+=smoothstep(.45,.56,ed+(st-.5)*.6)*(1.-smoothstep(.6,.85,ed+(st-.5)*.6))*.2*p_edges*st;y=y*(1.-.45*smoothstep(.5,1.5,r))+dust*p_edges*.5;
  vec3 t=mix(vec3(.96,.99,1.02),vec3(1.05,.97,.84),p_warmth);vec3 o=y*t+vec3(.022,.017,.012)*(1.-y);return pre(vec4(mix(c,o,p_amount),q.a));}
