/*! {"id":"outer_stroke","name":"Stroke","category":"style","desc":"Round, smooth outline in any width, with an optional second ring","tags":"outline border contour layer style sticker text","params":{"width":{"type":"float","default":12,"min":0,"max":400,"unit":"px"},"color":{"type":"color","default":"#FFFFFF"},"fill":{"type":"enum","options":["solid","gradient"],"default":"solid"},"color2":{"type":"color","default":"#FF5DA2","desc":"End colour of the gradient"},"angle":{"type":"angle","default":90},"position":{"type":"enum","options":["outside","center","inside"],"default":"outside"},"second_width":{"type":"float","default":0,"min":0,"max":400,"unit":"px","desc":"Extra ring around the first one"},"second_color":{"type":"color","default":"#111111"},"softness":{"type":"float","default":0,"min":0,"max":200,"unit":"px"},"opacity":{"type":"float","default":1,"min":0,"max":1},"smooth_":{"type":"float","default":3,"min":0,"max":60,"unit":"px","desc":"Rounds off a rough cut-out"},"only_stroke":{"type":"bool","default":false,"desc":"Hide the layer itself"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"width+second_width+softness+2","always_expand":true,"needs_alpha":true,"presets":{"thin":{"width":4},"thick_white":{"width":26},"double":{"width":12,"second_width":10},"gradient":{"fill":"gradient","color":"#FFE259","color2":"#FF4E8B","width":16},"glow_line":{"width":6,"softness":14,"color":"#7DF3FF"},"hollow":{"only_stroke":true,"width":5,"position":"center"}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);float d=jfaDist(uv),lo=p_position==0?-3.:p_position==1?-p_width*.5:-p_width,hi=p_position==0?p_width:p_position==1?p_width*.5:0.,s=p_softness*.5+.5;float a=smoothstep(hi+s,hi-s,d);if(p_position>0||p_only_stroke==1)a*=smoothstep(lo-s,lo+s,p_only_stroke==1&&p_position==0?d+3.:d);
  float an=radians(p_angle);vec2 v=vec2(cos(an),sin(an));vec3 k=p_color.rgb;if(p_fill==1){float t=sat(dot(uv-.5,v)/(abs(v.x)+abs(v.y))*1.15+.5);k=toSrgb(max(oklab2lin(mix(lin2oklab(toLin(p_color.rgb)),lin2oklab(toLin(p_color2.rgb)),t)),0.));}
  vec4 st=vec4(k,1.)*a*p_opacity*p_color.a,r=vec4(0);if(p_second_width>.1){float b=smoothstep(hi+p_second_width+s,hi+p_second_width-s,d);if(p_only_stroke==1)b*=smoothstep(hi-s,hi+s,d);r=vec4(p_second_color.rgb,1.)*b*p_opacity*p_second_color.a;}
  if(p_only_stroke==1)return over(st,r);if(p_position==0)return over(c,over(st,r));return over(st,over(c,r));}
/*! {"id":"outer_glow","name":"Outer Glow","category":"style","desc":"Soft light around the layer","tags":"halo shine layer style aura","params":{"color":{"type":"color","default":"#6FD6FF"},"size":{"type":"float","default":60,"min":0,"max":500,"unit":"px"},"intensity":{"type":"float","default":1.2,"min":0,"max":5},"spread":{"type":"float","default":0.2,"min":0,"max":1,"desc":"Solid part next to the edge"},"pulse":{"type":"float","default":0,"min":0,"max":5,"desc":"Pulses a second"},"opacity":{"type":"float","default":0.95,"min":0,"max":1}},"inputs":{"b1":{"op":"blur","radius":"size*0.3"},"b2":{"op":"blur","radius":"size"},"b3":{"op":"blur","radius":"size*1.7"}},"expand":"size*1.9","always_expand":true,"needs_alpha":true,"presets":{"white":{"color":"#FFFFFF","size":40},"strong_pink":{"color":"#FF3EA5","intensity":2.4,"size":90},"subtle":{"intensity":0.7,"size":30},"breathing":{"pulse":0.6}}} */
vec4 effect(vec2 uv){vec4 c=S(uv);float g=texture(b1,uv).a*.55+texture(b2,uv).a*.75+texture(b3,uv).a*.45;g=mix(g,sat(texture(b1,uv).a*2.6)*1.2,p_spread*.7);g*=p_intensity*(p_pulse>0.?.75+.35*sin(time*p_pulse*TAU):1.);float a=(1.-exp(-g*1.6))*p_opacity*p_color.a;vec3 k=mix(p_color.rgb,vec3(1),.35*sat(g-1.));return c+vec4(k,1.)*a*(1.-c.a);}
/*! {"id":"inner_shadow","name":"Inner Shadow","category":"style","desc":"The layer looks cut out of the surface above it","tags":"inset recessed depth layer style","params":{"color":{"type":"color","default":"#000000"},"opacity":{"type":"float","default":0.6,"min":0,"max":1},"blur":{"type":"float","default":26,"min":0,"max":300,"unit":"px"},"distance":{"type":"float","default":12,"min":0,"max":200,"unit":"px"},"angle":{"type":"angle","default":90,"desc":"Direction the shadow falls"},"choke":{"type":"float","default":0,"min":0,"max":0.95,"desc":"Hardens the shadow"}},"inputs":{"blurred":{"op":"blur","radius":"blur"}},"needs_alpha":true,"presets":{"hole":{"blur":40,"distance":22,"opacity":0.75},"hard":{"blur":2,"distance":10},"all_around":{"distance":0,"blur":60,"opacity":0.7}}} */
vec4 effect(vec2 uv){float a=radians(p_angle);vec4 c=S(uv);vec2 q=uv-vec2(cos(a),sin(a))*p_distance/res,i=step(vec2(0),q)*step(q,vec2(1));float s=1.-texture(blurred,q).a*i.x*i.y;s=smoothstep(p_choke*.5,1.-p_choke*.5,s);return vec4(mix(c.rgb,p_color.rgb*c.a,s*p_opacity*p_color.a),c.a);}
/*! {"id":"bevel","name":"Bevel","category":"style","desc":"Raised, lit edges for a solid look","tags":"emboss 3d chisel layer style button relief","params":{"size":{"type":"float","default":14,"min":1,"max":150,"unit":"px"},"depth":{"type":"float","default":0.9,"min":0,"max":3},"technique":{"type":"enum","options":["smooth","chisel"],"default":"smooth"},"angle":{"type":"angle","default":-120,"desc":"Where the light comes from"},"highlight":{"type":"color","default":"#FFFFFF"},"shadow":{"type":"color","default":"#000000"},"shine":{"type":"float","default":0.4,"min":0,"max":1,"desc":"Sharp glint"},"down":{"type":"bool","default":false,"desc":"Pressed in instead of raised"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"3"},"b1":{"op":"blur","radius":"size"},"b2":{"op":"blur","radius":"size*0.45"}},"needs_alpha":true,"presets":{"chiseled":{"technique":"chisel","size":22,"depth":0.8},"gold_button":{"size":18,"shine":1,"highlight":"#FFF1B8","shadow":"#3A1E00"},"pressed":{"down":true},"soft_pillow":{"size":40,"depth":0.7,"shine":0}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);if(c.a<.002)return c;float a=radians(p_angle);vec2 L=vec2(cos(a),sin(a)),n;
  if(p_technique==1){vec2 o=texelFetch(tex,ivec2(uv*res),0).xy;float d=length(o);n=o/max(d,1e-3)*smoothstep(p_size+1.,p_size-1.,d)*step(.5,texelFetch(tex,ivec2(uv*res),0).a)*.8;}
  else{vec2 e=max(1.,p_size*.16)/res;n=-vec2(texture(b1,uv+vec2(e.x,0)).a-texture(b1,uv-vec2(e.x,0)).a,texture(b1,uv+vec2(0,e.y)).a-texture(b1,uv-vec2(0,e.y)).a)*2.6;vec2 f=max(1.,p_size*.08)/res;n-=vec2(texture(b2,uv+vec2(f.x,0)).a-texture(b2,uv-vec2(f.x,0)).a,texture(b2,uv+vec2(0,f.y)).a-texture(b2,uv-vec2(0,f.y)).a)*1.2;}
  if(p_down==1)n=-n;float l=dot(n,L)*p_depth;vec3 k=unpre(c).rgb;k=mix(k,p_highlight.rgb,sat(l)*.75*p_highlight.a);k=mix(k,p_shadow.rgb,sat(-l)*.68*p_shadow.a);k+=p_highlight.rgb*pow(sat(l*1.15),5.)*p_shine*.9;return vec4(k*c.a,c.a);}
/*! {"id":"satin","name":"Satin","category":"style","desc":"Silky inner sheen that follows the shape","tags":"silk sheen layer style metal","params":{"color":{"type":"color","default":"#FFFFFF"},"opacity":{"type":"float","default":0.38,"min":0,"max":1},"size":{"type":"float","default":50,"min":2,"max":300,"unit":"px"},"distance":{"type":"float","default":34,"min":0,"max":300,"unit":"px"},"angle":{"type":"angle","default":20},"invert":{"type":"bool","default":false},"dark":{"type":"bool","default":false,"desc":"Darken instead of lighten"}},"inputs":{"blurred":{"op":"blur","radius":"size"}},"needs_alpha":true,"presets":{"dark_folds":{"dark":true,"color":"#000000"},"gold":{"color":"#FFD27A","opacity":0.7}}} */
vec4 effect(vec2 uv){float a=radians(p_angle);vec2 d=vec2(cos(a),sin(a))*p_distance/res;vec4 c=S(uv);float s=abs(texture(blurred,uv+d).a-texture(blurred,uv-d).a);s=smoothstep(0.,1.,s*1.4);if(p_invert==1)s=1.-s;vec3 k=unpre(c).rgb;vec3 o=p_dark==1?mix(k,k*p_color.rgb,s):screen_(k,p_color.rgb*s);return vec4(mix(k,o,p_opacity)*c.a,c.a);}
/*! {"id":"long_shadow","name":"Long Shadow","category":"style","desc":"Flat design shadow stretching away from the layer","tags":"flat icon drop retro","params":{"color":{"type":"color","default":"#000000"},"opacity":{"type":"float","default":0.45,"min":0,"max":1},"length":{"type":"float","default":260,"min":0,"max":1500,"unit":"px"},"angle":{"type":"angle","default":45},"fade":{"type":"float","default":0.7,"min":0,"max":1,"desc":"Fades out towards the end"}},"passes":10,"expand":"length","always_expand":true,"needs_alpha":true,"presets":{"solid":{"fade":0,"opacity":1,"color":"#1B1B2F"},"short":{"length":90},"infinite":{"length":1200,"fade":0.2}}} */
vec4 effect(vec2 uv){
  float a=radians(p_angle);vec2 d=vec2(cos(a),sin(a));
  if(pass_<passes-1){float st=p_length/exp2(float(pass_+1));vec4 s=pass_==0?vec4(S(uv).a):S(uv);vec2 q=uv-d*st/res,i=step(vec2(0),q)*step(q,vec2(1));vec4 t=S(q)*i.x*i.y;if(pass_==0)t=vec4(t.a);return vec4(max(s.r,t.r-t.a*st/max(p_length,1e-3)),0.,0.,max(s.a,t.a));} // reach doubles every pass
  vec4 c=texture(tex0,uv),s=S(uv);float k=mix(s.a,s.r,p_fade)*p_opacity*p_color.a;return c+vec4(p_color.rgb,1.)*k*(1.-c.a);}
/*! {"id":"sticker","name":"Sticker","category":"style","desc":"White die-cut border, soft shadow and a little gloss","tags":"die cut cutout outline whatsapp label decal","params":{"border":{"type":"float","default":18,"min":0,"max":200,"unit":"px"},"color":{"type":"color","default":"#FFFFFF"},"shadow":{"type":"float","default":0.45,"min":0,"max":1},"shadow_blur":{"type":"float","default":22,"min":0,"max":200,"unit":"px"},"shadow_distance":{"type":"float","default":10,"min":0,"max":150,"unit":"px"},"gloss":{"type":"float","default":0.35,"min":0,"max":1},"smooth_":{"type":"float","default":8,"min":0,"max":80,"unit":"px","desc":"Rounds off the die-cut line"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"border+shadow_blur+shadow_distance","always_expand":true,"needs_alpha":true,"presets":{"thick":{"border":34},"black_border":{"color":"#111111"},"flat":{"shadow":0,"gloss":0},"lifted":{"shadow_blur":50,"shadow_distance":30,"shadow":0.55}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);float d=jfaDist(uv),ds=jfaDist(uv-vec2(.35,1.)*p_shadow_distance/res);float b=sat(p_border-d+.5),w=p_shadow_blur+1.;float s=smoothstep(p_border+w*.8,p_border-w*.8,ds);s*=s*(3.-2.*s)*.5+.5;
  vec4 st=vec4(p_color.rgb*(1.-.07*smoothstep(p_border*.45,p_border,d)),1.)*b*p_color.a;vec3 k=c.rgb;float g=smoothstep(.12,.0,abs(uv.y*.75+uv.x*.45-.42))*.45+smoothstep(.035,.0,abs(uv.y*.75+uv.x*.45-.58))*.35;k=k+c.a*g*p_gloss*.38;vec4 o=over(vec4(k,c.a),st);return over(o,vec4(0,0,0,s*p_shadow));}
/*! {"id":"neon_outline","name":"Neon Outline","category":"style","desc":"A glowing glass tube bent around the shape","tags":"neon sign glow tube light contour","params":{"color":{"type":"color","default":"#FF2EC4"},"width":{"type":"float","default":6,"min":1,"max":60,"unit":"px","desc":"Thickness of the tube"},"gap":{"type":"float","default":10,"min":-60,"max":200,"unit":"px","desc":"Distance from the shape"},"glow":{"type":"float","default":1,"min":0,"max":3},"glow_size":{"type":"float","default":60,"min":5,"max":400,"unit":"px"},"flicker":{"type":"float","default":0.25,"min":0,"max":1},"layer_dim":{"type":"float","default":0,"min":0,"max":1,"desc":"Darkens the layer inside"},"smooth_":{"type":"float","default":10,"min":0,"max":80,"unit":"px"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"gap+width+glow_size*1.5","always_expand":true,"needs_alpha":true,"presets":{"cyan":{"color":"#19E3FF"},"double_dark":{"color":"#FFB02E","layer_dim":0.6},"tight":{"gap":0,"width":4},"broken_sign":{"flicker":1}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);float d=abs(jfaDist(uv)-p_gap-p_width*.5),w=p_width*.5;float tk=floor(time*18.);float f=1.-p_flicker*(.10*hash11(tk)+.75*step(.93,hash11(floor(time*9.)+3.))*step(.4,hash11(tk+7.)));
  float core=smoothstep(w+.8,max(w-.8,0.),d),hot=smoothstep(w*.75,.0,d);float x=max(d-w,0.)/p_glow_size;float g=(.55*exp(-x*7.)+.42*exp(-x*2.4))*smoothstep(1.7,.6,x)*p_glow;vec3 k=p_color.rgb;vec3 l=k*(g+core*.95)+vec3(1)*hot*.85;l*=f;c.rgb*=1.-p_layer_dim*.85;c.rgb+=c.a*k*g*f*.10;float a=sat(max(core,sat(max(l.r,max(l.g,l.b)))));vec4 t=vec4(l,a);return vec4(c.rgb*(1.-a*.9)+l,max(c.a,a));}
/*! {"id":"animated_outline","name":"Moving Outline","category":"style","desc":"Marching dashes, running colours or a travelling light around the shape","tags":"marching ants dashed rainbow streamer stroke","params":{"style":{"type":"enum","options":["dashes","rainbow","light","two_tone"],"default":"dashes"},"width":{"type":"float","default":8,"min":1,"max":100,"unit":"px"},"gap":{"type":"float","default":6,"min":-60,"max":200,"unit":"px"},"color1":{"type":"color","default":"#FFFFFF"},"color2":{"type":"color","default":"#FF3D81"},"speed":{"type":"float","default":0.6,"min":-5,"max":5},"length":{"type":"float","default":60,"min":6,"max":600,"unit":"px","desc":"Dash length"},"smooth_":{"type":"float","default":6,"min":0,"max":80,"unit":"px"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"gap+width+4","always_expand":true,"needs_alpha":true,"presets":{"rainbow":{"style":"rainbow","width":10},"running_light":{"style":"light","color1":"#8DF6FF","width":6},"candy":{"style":"two_tone","width":14},"thin_dashes":{"width":4,"length":30}}} */
float pw(float x,float e){return pow(max(x,0.),e);} vec2 pw(vec2 x,vec2 e){return pow(max(x,0.),e);} vec3 pw(vec3 x,vec3 e){return pow(max(x,0.),e);} // pow of a negative number is undefined
float at2(float y,float x){return atan(y,abs(x)<1e-7?1e-7:x);} // atan(y,0) is undefined
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec3 pal(float t){return .5+.5*cos(TAU*(t+vec3(0.,.33,.67)));}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);float d=abs(jfaDist(uv)-p_gap-p_width*.5),b=sat(p_width*.5-d+.5);vec2 p=(uv-.5)*res;float a=at2(p.y,p.x)/TAU,t=time*p_speed;vec3 k=p_color1.rgb;
  float R=max(length(p),20.),n=max(1.,round(TAU*.32*res.y/p_length)),z=a*n-t*2.;float w=n/(TAU*R)*1.2;float ds=smoothstep(.30-w,.30+w,abs(fract(z)-.5));
  ds*=smoothstep(.06,.16,R/res.y);if(p_style==0)b*=1.-ds;else if(p_style==1)k=pal(a*2.-t*.5)*.9+.15;else if(p_style==2){float x=fract(a-t*.5),l=pw(x,6.)+pw(fract(x+.5),6.);k=mix(p_color2.rgb*.55,p_color1.rgb*1.15,sat(l*1.3));b*=.30+.9*sat(l*1.5);}else k=mix(p_color1.rgb,p_color2.rgb,ds);
  return over(c,vec4(k,1.)*sat(b));}
/*! {"id":"scribble_outline","name":"Scribble Outline","category":"style","desc":"Wobbly hand-drawn lines around the shape","tags":"hand drawn doodle sketch marker boiling line","params":{"color":{"type":"color","default":"#FFFFFF"},"width":{"type":"float","default":5,"min":1,"max":60,"unit":"px"},"gap":{"type":"float","default":14,"min":-40,"max":200,"unit":"px"},"lines":{"type":"int","default":3,"min":1,"max":6},"wobble":{"type":"float","default":14,"min":0,"max":120,"unit":"px"},"rate":{"type":"float","default":8,"min":0,"max":24,"desc":"Redrawn this many times a second"},"smooth_":{"type":"float","default":14,"min":0,"max":80,"unit":"px"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"gap+width+wobble*1.5","always_expand":true,"needs_alpha":true,"presets":{"marker":{"width":10,"lines":2,"color":"#FFE14D"},"nervous":{"wobble":30,"rate":14,"lines":4,"width":3},"single":{"lines":1,"wobble":6},"chalk":{"width":4,"lines":5,"wobble":10,"color":"#F5F2E8"}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);vec2 px=uv*res/uscale;float tk=floor(time*p_rate),a=0.;for(int i=0;i<p_lines;i++){float fi=float(i),s=tk*2.7+fi*13.1;vec2 o=vec2(fn(px/130.+s,s),fn(px/130.+s+40.,s))*p_wobble+vec2(fn(px/30.+s,s),fn(px/30.+s+9.,s))*p_wobble*.18;float d=jfaDist(uv+o/res)-p_gap*(1.+.35*fi/float(p_lines));float w=p_width*.5*(.55+.8*vnoise(px/55.+s))*(fi>0.?.72:1.);float gp=smoothstep(.16,.30,vnoise(px/95.+s+7.));a=max(a,smoothstep(w+.7,max(w-.7,0.),abs(d))*gp);}return over(c,vec4(p_color.rgb,1.)*a*p_color.a);}
/*! {"id":"electric_outline","name":"Electric Outline","category":"style","desc":"Crackling lightning around the shape","tags":"electro border energy plasma power","params":{"color":{"type":"color","default":"#6FC2FF"},"gap":{"type":"float","default":8,"min":-40,"max":200,"unit":"px"},"strength":{"type":"float","default":26,"min":0,"max":200,"unit":"px","desc":"How far the arcs jump"},"glow":{"type":"float","default":1,"min":0,"max":3},"speed":{"type":"float","default":1,"min":0,"max":4},"smooth_":{"type":"float","default":10,"min":0,"max":80,"unit":"px"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"gap+strength*2+30","always_expand":true,"needs_alpha":true,"presets":{"purple":{"color":"#B56CFF"},"gold":{"color":"#FFC447","strength":40},"calm":{"strength":12,"speed":0.5}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);vec2 px=uv*res/uscale;float d=jfaDist(uv),l=0.,tk=floor(time*20.*p_speed);for(int i=0;i<3;i++){float fi=float(i),t=time*p_speed*6.+fi*30.;float n=ffbm(px/(70.-14.*fi)+fi*11.+tk*.37,t,4);float x=abs(d-p_gap-n*p_strength*(1.2+fi*.6))/uscale;float g=smoothstep(.1,.5,vnoise(px/110.+tk*.9+fi*5.));l+=(1.9/(x+1.2)*.75+exp(-x*x*.30)*1.1+5./(x+26.)*.32*p_glow)*mix(.35,1.,g)*(i==0?1.:.6);}
  l*=smoothstep(p_gap+p_strength*2.+30.*uscale,p_gap+p_strength*.8,d)*smoothstep(-p_strength*1.6-24.*uscale,-2.*uscale,d);vec3 k=p_color.rgb*l+vec3(1)*smoothstep(.85,2.2,l);float a=sat(max(k.r,max(k.g,k.b)));return vec4(c.rgb*(1.-a*.7)+k,max(c.a,a));}
/*! {"id":"echo_outline","name":"Echo Outline","category":"style","desc":"Rings repeat outwards like sound waves","tags":"concentric contour radiate rings pulse aura","params":{"color1":{"type":"color","default":"#FF3D81"},"color2":{"type":"color","default":"#FFC13D"},"count":{"type":"int","default":5,"min":1,"max":14},"spacing":{"type":"float","default":26,"min":4,"max":200,"unit":"px"},"width":{"type":"float","default":7,"min":1,"max":80,"unit":"px"},"speed":{"type":"float","default":0.6,"min":-4,"max":4,"desc":"Rings a second"},"fade":{"type":"float","default":0.8,"min":0,"max":1},"smooth_":{"type":"float","default":10,"min":0,"max":80,"unit":"px"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"spacing*(count+1)","always_expand":true,"needs_alpha":true,"presets":{"filled_bands":{"width":26,"spacing":26,"fade":0.3},"thin":{"width":3,"spacing":16,"count":8},"rainbow_waves":{"color1":"#19E3FF","color2":"#B14DFF","speed":1.2},"still":{"speed":0}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec4 over(vec4 a,vec4 b){return a+b*(1.-a.a);}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);float d=jfaDist(uv),n=float(p_count),x=d/p_spacing-time*p_speed,i=floor(x),f=x-i,k=d/(p_spacing*n);float w=p_width/p_spacing*.5,aa=.75/p_spacing;float a=w>=.49?1.:smoothstep(w+aa,w-aa,abs(f-.5));a*=step(0.,d)*sat((p_spacing*n-d)+.5)*mix(1.,1.-sat(k),p_fade);vec3 col=mix(p_color1.rgb,p_color2.rgb,w>=.49?mod(i,2.):sat(k));return over(c,vec4(col,1.)*a);}
/*! {"id":"aura","name":"Aura","category":"style","desc":"Flickering energy that rises from the shape","tags":"energy flame power halo thermal ghost dragon","params":{"color1":{"type":"color","default":"#FFD84A"},"color2":{"type":"color","default":"#FF4A1C"},"size":{"type":"float","default":110,"min":10,"max":600,"unit":"px"},"turbulence":{"type":"float","default":0.8,"min":0,"max":2},"speed":{"type":"float","default":1,"min":0,"max":5},"opacity":{"type":"float","default":0.95,"min":0,"max":1},"smooth_":{"type":"float","default":16,"min":0,"max":100,"unit":"px"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"smooth_"}},"expand":"size*1.3","always_expand":true,"needs_alpha":true,"presets":{"spirit":{"color1":"#D8FBFF","color2":"#2F8CFF"},"toxic":{"color1":"#E9FF70","color2":"#1FAF4B"},"dark_energy":{"color1":"#C06BFF","color2":"#1B0638","size":160},"calm":{"turbulence":0.35,"speed":0.4}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);vec2 px=uv*res/p_size;float t=time*p_speed;vec2 q=px*vec2(1.5,.95)+vec2(0,t*1.9);float n=ffbm(q+.5*vec2(fn(q*.8,t),0.),t*1.5,4)*p_turbulence;vec2 o=vec2(fn(px*1.2+vec2(3.,t*1.5),t)*.25,.30+.28*n)*p_turbulence;float d=max(jfaDist(uv+o*p_size/res),0.)/p_size;float f=1.-d*1.15+n*.62;f*=smoothstep(1.25,.5,d);float k=smoothstep(.12,.85,f);vec3 l=mix(p_color2.rgb,p_color1.rgb,smoothstep(.35,.9,f));l=mix(l,vec3(1),smoothstep(.88,1.35,f)*.7);float a=k*p_opacity;return vec4(c.rgb+l*a*(1.-c.a),c.a+a*(1.-c.a));}
/*! {"id":"reflection","name":"Reflection","category":"style","desc":"Mirror image on a glossy floor","tags":"floor mirror product shiny water keynote","params":{"opacity":{"type":"float","default":0.45,"min":0,"max":1},"size":{"type":"float","default":160,"min":10,"max":1500,"unit":"px","desc":"Length of the reflection"},"gap":{"type":"float","default":4,"min":-400,"max":400,"unit":"px","desc":"Moves the floor line up or down"},"blur":{"type":"float","default":10,"min":0,"max":100,"unit":"px","desc":"Blur at the far end"},"ripple":{"type":"float","default":0,"min":0,"max":40,"unit":"px","desc":"Water movement"}},"inputs":{"blurred":{"op":"blur","radius":"blur"}},"expand":"size","always_expand":true,"needs_alpha":true,"presets":{"glossy":{"opacity":0.65,"blur":2,"size":200},"water":{"ripple":8,"opacity":0.55,"blur":14},"faint":{"opacity":0.25,"size":150}}} */
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){vec4 c=S(uv);float y0=content.w+p_gap*.5/res.y,y=uv.y-y0-p_gap*.5/res.y;if(y<0.)return c;float k=y*res.y/p_size;vec2 q=vec2(uv.x,y0-p_gap*.5/res.y-y);if(p_ripple>0.){float w=fn(vec2(uv.x*6.,uv.y*70./(1.+k*2.)),time*2.5);q+=vec2(w,w*.5)*p_ripple*(.3+k)/res;}if(q.y<0.)return vec4(0);vec4 r=mix(S(q),texture(blurred,q),sat(k*1.5));return r*p_opacity*pow(sat(1.-k),1.4);}
/*! {"id":"extrude_3d","name":"3D Thickness","category":"style","desc":"Gives a flat layer solid sides","tags":"extrude depth block card 3d text thick","params":{"depth":{"type":"float","default":26,"min":0,"max":200,"unit":"px"},"angle":{"type":"angle","default":60,"desc":"Direction the sides go"},"side":{"type":"color","default":"#000000","desc":"Colour of the sides"},"from_picture":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Sides take the colours of the layer"},"shade":{"type":"float","default":0.5,"min":0,"max":1,"desc":"Darker towards the back"},"sway":{"type":"float","default":0,"min":0,"max":90,"desc":"Swings the direction, degrees"}},"expand":"depth","always_expand":true,"needs_alpha":true,"presets":{"retro_block":{"side":"#E8344E","from_picture":0,"shade":0.15,"depth":36},"paper_stack":{"depth":14,"side":"#D9D4C8","from_picture":0},"swaying":{"sway":30}}} */
vec4 effect(vec2 uv){vec4 c=S(uv);if(c.a>.995)return c;float a=radians(p_angle+p_sway*sin(time*2.));vec2 d=vec2(cos(a),sin(a))*p_depth/res;const float n=56.;vec4 o=vec4(0);for(float i=1.;i<=n&&o.a<.995;i++){vec4 s=Sz(uv-d*i/n);if(s.a<=0.)continue;vec3 k=mix(p_side.rgb,unpre(s).rgb*.62,p_from_picture)*(1.-p_shade*.75*i/n);o+=vec4(k,1.)*s.a*(1.-o.a);}return c+o*(1.-c.a);}
/*! {"id":"color_overlay","name":"Color Overlay","category":"style","desc":"Fills the layer with one colour","tags":"tint solid fill silhouette layer style","params":{"color":{"type":"color","default":"#FF3D6E"},"opacity":{"type":"float","default":1,"min":0,"max":1},"mode":{"type":"enum","options":["normal","multiply","screen","overlay","color"],"default":"normal"}},"needs_alpha":true,"presets":{"silhouette":{"color":"#000000"},"white":{"color":"#FFFFFF"},"tint":{"mode":"color"},"multiply":{"mode":"multiply"}}} */
vec3 bmode(vec3 b,vec3 s,int m){if(m==1)return b*s;if(m==2)return screen_(b,s);if(m==3)return mix(2.*b*s,1.-2.*(1.-b)*(1.-s),step(.5,b));if(m==4){vec3 h=rgb2hsl(sat(s)),l=rgb2hsl(sat(b));return hsl2rgb(vec3(h.xy,l.z));}return s;}
vec4 effect(vec2 uv){vec4 c=S(uv);vec3 k=unpre(c).rgb;return vec4(mix(k,bmode(k,p_color.rgb,p_mode),p_opacity*p_color.a)*c.a,c.a);}
/*! {"id":"gradient_overlay","name":"Gradient Overlay","category":"style","desc":"Fills the layer with a smooth colour gradient","tags":"ramp fill layer style duo color instagram","params":{"color1":{"type":"color","default":"#FF5F6D"},"color2":{"type":"color","default":"#FFC371"},"color3":{"type":"color","default":"#00000000","desc":"Optional third colour; transparent = not used"},"type":{"type":"enum","options":["linear","radial","reflected","angle","diamond"],"default":"linear"},"angle":{"type":"angle","default":90},"scale":{"type":"float","default":1,"min":0.1,"max":5},"shift":{"type":"float","default":0,"min":-2,"max":2},"speed":{"type":"float","default":0,"min":-3,"max":3,"desc":"Lets the colours travel"},"opacity":{"type":"float","default":1,"min":0,"max":1},"mode":{"type":"enum","options":["normal","multiply","screen","overlay","color"],"default":"normal"}},"needs_alpha":true,"presets":{"instagram":{"color1":"#833AB4","color2":"#FD1D1D","color3":"#FCB045","angle":-45},"ocean":{"color1":"#2193B0","color2":"#6DD5ED"},"gold":{"color1":"#7A4A12","color2":"#FFE9A6","color3":"#A8701E","angle":80},"soft_light":{"mode":"overlay","opacity":0.8},"tint_photo":{"mode":"color","opacity":0.7}}} */
float at2(float y,float x){return atan(y,abs(x)<1e-7?1e-7:x);} // atan(y,0) is undefined
vec3 bmode(vec3 b,vec3 s,int m){if(m==1)return b*s;if(m==2)return screen_(b,s);if(m==3)return mix(2.*b*s,1.-2.*(1.-b)*(1.-s),step(.5,b));if(m==4){vec3 h=rgb2hsl(sat(s)),l=rgb2hsl(sat(b));return hsl2rgb(vec3(h.xy,l.z));}return s;}
vec4 effect(vec2 uv){
  float a=radians(p_angle),t;vec2 d=vec2(cos(a),sin(a)),p=(uv-.5)*vec2(res.x/res.y,1.),q=uv-.5;if(p_type==0||p_type==2)t=dot(q,d)/(abs(d.x)+abs(d.y))/p_scale;else if(p_type==1)t=length(p)*1.1/p_scale-.5;else if(p_type==3)t=fract((at2(p.y,p.x)-a)/TAU)-.5;else t=(abs(dot(p,d))+abs(dot(p,vec2(-d.y,d.x))))/p_scale-.5;
  if(p_type==2)t=abs(t)*2.-.5;t+=.5+p_shift;if(p_speed!=0.){t+=time*p_speed;t=1.-abs(fract(t*.5)*2.-1.);}else t=p_type==3?1.-abs(t*2.-1.):sat(t);vec3 A=lin2oklab(toLin(p_color1.rgb)),B=lin2oklab(toLin(p_color2.rgb)),C=lin2oklab(toLin(p_color3.rgb));vec3 g=p_color3.a<.01?mix(A,B,t):t<.5?mix(A,B,t*2.):mix(B,C,t*2.-1.);vec3 k=toSrgb(max(oklab2lin(g),0.));
  vec4 c=S(uv);vec3 u=unpre(c).rgb;return vec4(mix(u,bmode(u,k,p_mode),p_opacity)*c.a,c.a);}
/*! {"id":"pattern_overlay","name":"Pattern Overlay","category":"style","desc":"Fills the layer with a repeating pattern","tags":"fill texture stripes dots leopard camo layer style","params":{"pattern":{"type":"enum","options":["stripes","dots","checker","grid","zigzag","hearts","stars","leopard","camo","tiger"],"default":"stripes"},"color1":{"type":"color","default":"#FFFFFF"},"color2":{"type":"color","default":"#FF4B7D"},"size":{"type":"float","default":46,"min":4,"max":400,"unit":"px"},"angle":{"type":"angle","default":45},"speed":{"type":"float","default":0,"min":-4,"max":4,"desc":"Lets the pattern travel"},"opacity":{"type":"float","default":1,"min":0,"max":1},"mode":{"type":"enum","options":["normal","multiply","screen","overlay","color"],"default":"normal"}},"needs_alpha":true,"presets":{"polka":{"pattern":"dots","angle":0,"color1":"#FFD84D","color2":"#FFFFFF"},"racing":{"pattern":"checker","angle":0,"color1":"#111111","color2":"#FFFFFF"},"leopard":{"pattern":"leopard","color1":"#E3A857","color2":"#2A1608","size":70,"angle":0},"camouflage":{"pattern":"camo","color1":"#6B7A45","color2":"#2E3622","size":160,"angle":0},"love":{"pattern":"hearts","angle":0,"color1":"#FFE3EC","color2":"#FF2D55"},"on_photo":{"mode":"multiply","opacity":0.5}}} */
float at2(float y,float x){return atan(y,abs(x)<1e-7?1e-7:x);} // atan(y,0) is undefined
vec3 bmode(vec3 b,vec3 s,int m){if(m==1)return b*s;if(m==2)return screen_(b,s);if(m==3)return mix(2.*b*s,1.-2.*(1.-b)*(1.-s),step(.5,b));if(m==4){vec3 h=rgb2hsl(sat(s)),l=rgb2hsl(sat(b));return hsl2rgb(vec3(h.xy,l.z));}return s;}
float sdHeart(vec2 p){p.y=-p.y;p*=.62;p.x=abs(p.x);p.y+=.55;if(p.y+p.x>1.)return (sqrt(dot(p-vec2(.25,.75),p-vec2(.25,.75)))-.3535534)/.62;vec2 a=p-vec2(0,1),b=p-.5*max(p.x+p.y,0.);return sqrt(min(dot(a,a),dot(b,b)))*sign(p.x-p.y)/.62;} // about -1..1, point down
float sdStar(vec2 p){const vec2 k1=vec2(.809016994,-.587785252),k2=vec2(-k1.x,k1.y);p.y=-p.y;p.x=abs(p.x);p-=2.*max(dot(k1,p),0.)*k1;p-=2.*max(dot(k2,p),0.)*k2;p.x=abs(p.x);p.y-=1.;vec2 ba=.45*vec2(-k1.y,k1.x)-vec2(0,1);float h=clamp(dot(p,ba)/dot(ba,ba),0.,1.);return length(p-ba*h)*sign(p.y*ba.x-p.x*ba.y);} // five points, radius 1
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 voro(vec2 p,float jit,float t){ // cell centre xy, distance to it, distance to the nearest border
  vec2 n=floor(p),f=fract(p),mg=vec2(0),mr=vec2(0);float md=9.;
  for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){vec2 g=vec2(i,j),o=hash22(n+g);o=.5+(o-.5)*jit*(t==0.?1.:.6+.4*sin(t+TAU*o.x));vec2 r=g+o-f;float d=dot(r,r);if(d<md){md=d;mr=r;mg=g;}}
  float e=9.;for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){vec2 g=mg+vec2(i,j),o=hash22(n+g);o=.5+(o-.5)*jit*(t==0.?1.:.6+.4*sin(t+TAU*o.x));vec2 r=g+o-f;if(dot(mr-r,mr-r)>1e-5)e=min(e,dot(.5*(mr+r),normalize(r-mr)));}
  return vec4(p+mr,sqrt(md),e);}
vec4 effect(vec2 uv){
  float s=max(p_size,2.),w=1.2/s;vec2 q=rot(radians(p_angle))*(uv*res-res*.5)/s;q.x-=time*p_speed;vec2 f=fract(q)-.5,i=floor(q);float m=0.;vec3 a=p_color1.rgb,b=p_color2.rgb,k;
  if(p_pattern==0)m=smoothstep(-w,w,.25-abs(f.x));else if(p_pattern==1){vec2 z=vec2(q.x,q.y+.5*mod(i.x,2.));m=smoothstep(w,-w,length(fract(z)-.5)-.28);}else if(p_pattern==2){vec2 z=(fract(q*.5)-.5)*2.;m=smoothstep(-w,w,z.x*z.y*2./max(abs(z.x)+abs(z.y),.1));}else if(p_pattern==3)m=smoothstep(w,-w,min(abs(f.x),abs(f.y))-.06);else if(p_pattern==4)m=smoothstep(-w,w,.25-abs(fract(q.y+abs(f.x))-.5));
  else if(p_pattern==5){vec2 z=vec2(q.x+.5*mod(i.y,2.),q.y);m=smoothstep(w*3.,-w*3.,sdHeart((fract(z)-.5)*3.));}else if(p_pattern==6){vec2 z=vec2(q.x+.5*mod(i.y,2.),q.y);m=smoothstep(w*3.,-w*3.,sdStar((fract(z)-.5)*2.9));}
  else if(p_pattern==7){vec2 z=q+.22*vec2(fn(q*1.6,1.),fn(q*1.6+7.,1.));vec4 v=voro(z,.85,0.);vec2 d=z-v.xy;float an=at2(d.y,d.x)+hash21(floor(v.xy*7.))*6.;float r=v.z,rr=.30+.05*sin(an*3.);float ring=smoothstep(.07,.045,abs(r-rr))*smoothstep(-.45,-.25,sin(an*1.5+1.)+.35*sin(an*3.));m=ring;a=mix(a,a*vec3(.72,.55,.38),smoothstep(rr,rr-.06,r));}
  else if(p_pattern==8){float n=ffbm(q*1.3,1.,3),z=ffbm(q*1.3+20.,1.,3),y=ffbm(q*1.6+50.,1.,3);k=a;k=mix(k,b,smoothstep(.02-w,.02+w,n));k=mix(k,a*.62+vec3(.05,.03,0),smoothstep(.12-w,.12+w,z));k=mix(k,b*.45,smoothstep(.20-w,.20+w,y));m=-1.;}
  else{float n=fn(vec2(q.x*.7,q.y*2.6)+.6*vec2(fn(q*1.1,1.),fn(q*1.1+5.,1.)),1.);float v=abs(n+.05)-.11*(1.+.6*fn(q*.8,2.));m=smoothstep(w*2.,-w*2.,v);}
  if(m>=0.)k=mix(a,b,m);vec4 c=S(uv);vec3 u=unpre(c).rgb;return vec4(mix(u,bmode(u,k,p_mode),p_opacity)*c.a,c.a);}
/*! {"id":"torn_edge","name":"Torn Edge","category":"style","desc":"Ragged paper edge with white fibres and a shadow","tags":"ripped paper collage tear scrapbook","params":{"depth":{"type":"float","default":26,"min":2,"max":200,"unit":"px","desc":"How deep the tears go"},"fibre":{"type":"float","default":10,"min":0,"max":80,"unit":"px","desc":"Width of the white torn rim"},"paper":{"type":"color","default":"#F8F5EE"},"roughness":{"type":"float","default":0.6,"min":0,"max":1},"shadow":{"type":"float","default":0.4,"min":0,"max":1},"sides":{"type":"enum","options":["all","top","bottom","left","right","top_bottom"],"default":"all","desc":"Sides of a full picture that are torn; cut-outs always tear all round"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"4"}},"presets":{"soft_rip":{"depth":14,"fibre":6},"deep":{"depth":60,"fibre":18},"bottom_only":{"sides":"bottom","depth":40}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
float edged(vec2 u,int sides){float d=jfaDist(u);vec2 a=u*res,b=res-a;float t=a.y,o=b.y,l=a.x,r=b.x;float m=sides==1?t:sides==2?o:sides==3?l:sides==4?r:sides==5?min(t,o):min(min(t,o),min(l,r));return max(d,-m);} // distance to the cut-out or the frame border, negative inside
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);vec2 px=uv*res/uscale;float D=p_depth/uscale;float d=-edged(uv,p_sides)/uscale;float n=ffbm(px/(D*3.2),1.,3)*1.3,f=ffbm(px/9.,2.,4)*p_roughness;float e=d-D*(.42+.5*n)-f*4.5,g=e-p_fibre/uscale*(.55+.7*ffbm(px/(D*1.4)+30.,3.,3)+.25*f)-f*3.;float a=sat(e*uscale+.5),pi_=sat(g*uscale*.8+.5);float tx=vnoise(px*.7)*.5+vnoise(px*.22)*.5;vec3 pp=p_paper.rgb*(.86+.18*tx);pp*=.90+.10*smoothstep(0.,4.,e);vec3 k=mix(pp,unpre(c).rgb,pi_);k*=1.-.22*p_shadow*exp(-max(g,0.)/3.)*pi_;vec4 o=vec4(k,1.)*c.a*a;float s=exp(-max(-e,0.)/(7.))*p_shadow*.55*c.a;return o+vec4(0,0,0,s)*(1.-o.a);}
/*! {"id":"rough_edges","name":"Rough Edges","category":"style","desc":"Eats irregular bites out of the border","tags":"roughen eroded grunge ink worn stamp","params":{"amount":{"type":"float","default":22,"min":0,"max":200,"unit":"px"},"scale":{"type":"float","default":40,"min":4,"max":400,"unit":"px"},"sharp":{"type":"float","default":0.8,"min":0,"max":1},"evolve":{"type":"float","default":0,"min":0,"max":5,"desc":"Edge moves by itself"},"edge_color":{"type":"color","default":"#00000000","desc":"Colour of the worn rim; transparent = none"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"3"}},"presets":{"fine":{"amount":8,"scale":10},"rusty":{"edge_color":"#7A3B12","amount":30},"boiling":{"evolve":2},"cloudy":{"sharp":0.1,"amount":70,"scale":120}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
float edged(vec2 u,int sides){float d=jfaDist(u);vec2 a=u*res,b=res-a;float t=a.y,o=b.y,l=a.x,r=b.x;float m=sides==1?t:sides==2?o:sides==3?l:sides==4?r:sides==5?min(t,o):min(min(t,o),min(l,r));return max(d,-m);} // distance to the cut-out or the frame border, negative inside
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);vec2 px=uv*res/p_scale;float d=-edged(uv,0),n=ffbm(px,time*p_evolve+1.,5)*1.1+.5;float e=d-p_amount*n;float w=mix(p_amount*.6,.7,p_sharp)+.3;float a=smoothstep(-w,w,e);vec3 k=unpre(c).rgb;k=mix(k,p_edge_color.rgb*(.8+.4*n),p_edge_color.a*smoothstep(p_amount*.7+2.,0.,e));return vec4(k,1.)*c.a*a;}
/*! {"id":"feather_edges","name":"Feather Edges","category":"style","desc":"Border fades out softly","tags":"soft mask fade vignette blend edge feather","params":{"size":{"type":"float","default":80,"min":0,"max":600,"unit":"px"},"curve":{"type":"float","default":1,"min":0.3,"max":4,"desc":"Higher keeps the edge solid for longer"},"corner":{"type":"float","default":60,"min":0,"max":600,"unit":"px","desc":"Rounds the corners of a full picture"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"3"}},"presets":{"small":{"size":24},"large":{"size":220},"dreamy":{"size":300,"curve":0.6,"corner":200}}} */
float pw(float x,float e){return pow(max(x,0.),e);} vec2 pw(vec2 x,vec2 e){return pow(max(x,0.),e);} vec3 pw(vec3 x,vec3 e){return pow(max(x,0.),e);} // pow of a negative number is undefined
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
float edged(vec2 u,int sides){float d=jfaDist(u);vec2 a=u*res,b=res-a;float t=a.y,o=b.y,l=a.x,r=b.x;float m=sides==1?t:sides==2?o:sides==3?l:sides==4?r:sides==5?min(t,o):min(min(t,o),min(l,r));return max(d,-m);} // distance to the cut-out or the frame border, negative inside
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);float d=jfaDist(uv);float r=min(p_corner+p_size*.5,min(res.x,res.y)*.5),b=sdBox((uv-.5)*res,res*.5,r);d=-max(d,b);float k=smoothstep(0.,max(p_size,.5),d);return c*pw(k,1./p_curve);}
/*! {"id":"pixel_edge","name":"Pixel Edge","category":"style","desc":"Border dissolves into little squares","tags":"dissolve disintegrate digital blocks 8bit","params":{"amount":{"type":"float","default":90,"min":0,"max":600,"unit":"px","desc":"How far the squares reach in"},"size":{"type":"float","default":16,"min":2,"max":120,"unit":"px"},"animate":{"type":"float","default":0.5,"min":0,"max":4,"desc":"Squares flicker"},"sides":{"type":"enum","options":["all","top","bottom","left","right","top_bottom"],"default":"all"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"3"}},"presets":{"right_side":{"sides":"right","amount":300},"fine":{"size":7},"chunky":{"size":36,"amount":140}}} */
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
float edged(vec2 u,int sides){float d=jfaDist(u);vec2 a=u*res,b=res-a;float t=a.y,o=b.y,l=a.x,r=b.x;float m=sides==1?t:sides==2?o:sides==3?l:sides==4?r:sides==5?min(t,o):min(min(t,o),min(l,r));return max(d,-m);} // distance to the cut-out or the frame border, negative inside
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);vec2 g=floor(uv*res/p_size);float d=-edged((g+.5)*p_size/res,p_sides);float h=hash21(g),t=time*p_animate+h*7.,n=mix(hash21(g+floor(t)*3.),hash21(g+floor(t+1.)*3.),smoothstep(.7,1.,fract(t)));float k=step(n*.92+.04,d/max(p_amount,1.));return c*k;}
/*! {"id":"burned_edge","name":"Burned Edge","category":"style","desc":"Charred paper border with glowing embers","tags":"burnt paper scorched fire old map","params":{"depth":{"type":"float","default":50,"min":4,"max":400,"unit":"px"},"glow":{"type":"float","default":0.8,"min":0,"max":2,"desc":"Glowing line at the edge"},"char_":{"type":"float","default":0.8,"min":0,"max":1,"desc":"Darkness of the scorched area"},"burn":{"type":"float","default":0,"min":0,"max":1,"desc":"Burns further in; animate it to burn the picture away"},"ember":{"type":"color","default":"#FF7A1A"}},"passes":11,"inputs":{"soft":{"op":"blur","radius":"3"}},"presets":{"old_map":{"glow":0,"depth":36},"burning":{"glow":1.5,"depth":70},"half_gone":{"burn":0.45,"glow":1.3}}} */
float pw(float x,float e){return pow(max(x,0.),e);} vec2 pw(vec2 x,vec2 e){return pow(max(x,0.),e);} vec3 pw(vec3 x,vec3 e){return pow(max(x,0.),e);} // pow of a negative number is undefined
vec4 jfaInit(vec2 uv){ // jump flooding on the input `soft`: offset (px) to the nearest alpha edge
  ivec2 p=ivec2(uv*res),m=ivec2(res)-1;float a=texelFetch(soft,p,0).a;bool in_=a>=.5;vec2 t=vec2(9),sg=vec2(0);
  for(int i=0;i<4;i++){ivec2 d=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);float b=texelFetch(soft,clamp(p+d,ivec2(0),m),0).a;
    if((b>=.5)!=in_){float k=(a-.5)/(a-b);if(d.x!=0&&k<t.x){t.x=k;sg.x=float(d.x);}if(d.y!=0&&k<t.y){t.y=k;sg.y=float(d.y);}}}
  if(sg==vec2(0))return vec4(0,0,0,0);
  vec2 o=sg.y==0.?vec2(sg.x*t.x,0):sg.x==0.?vec2(0,sg.y*t.y):vec2(0);
  if(sg.x!=0.&&sg.y!=0.){vec2 n=sg/max(t,1e-3);float l=length(n);o=n/(l*l);}
  return vec4(o,1,1);}
vec4 jfaStep(vec2 uv){ivec2 p=ivec2(uv*res),m=ivec2(res);int j=1<<(passes-2-pass_);vec4 b=vec4(0);float bd=1e9;
  for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ivec2 q=p+ivec2(x,y)*j;if(q.x<0||q.y<0||q.x>=m.x||q.y>=m.y)continue;vec4 s=texelFetch(tex,q,0);if(s.a<.5)continue;vec2 o=s.xy+vec2(x,y)*float(j);float d=dot(o,o);if(d<bd){bd=d;b=vec4(o,1,1);}}
  return b;}
float jfaDist(vec2 uv){vec2 P=clamp(uv*res,vec2(.5),res-.5);ivec2 i=ivec2(P);vec4 s=texelFetch(tex,i,0);float d=s.a<.5?2000.:length(s.xy+vec2(i)+.5-P);return (texture(soft,uv).a>=.5?-d:d)+length(uv*res-P);} // px, negative inside
float edged(vec2 u,int sides){float d=jfaDist(u);vec2 a=u*res,b=res-a;float t=a.y,o=b.y,l=a.x,r=b.x;float m=sides==1?t:sides==2?o:sides==3?l:sides==4?r:sides==5?min(t,o):min(min(t,o),min(l,r));return max(d,-m);} // distance to the cut-out or the frame border, negative inside
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){
  if(pass_==0)return jfaInit(uv);if(pass_<passes-1)return jfaStep(uv);
  vec4 c=texture(tex0,uv);vec2 px=uv*res/uscale;float D=p_depth/uscale,d=-edged(uv,0)/uscale;float n=ffbm(px/(D*2.6),1.,5),m=ffbm(px/12.,2.,3);float e=d-D*(.45+.75*n)-m*3.-p_burn*res.y/uscale*(.5+.35*n);float a=sat(e*uscale+.5);float ch=exp(-max(e,0.)/(D*.38)),cc=exp(-max(e,0.)/(D*.09+2.));vec3 k=unpre(c).rgb;k*=mix(vec3(1),vec3(.42,.24,.12),ch*p_char_);k*=1.-cc*p_char_*.95;float fl=.65+.35*fn(px/26.,time*5.)+.4*fn(px/9.,time*8.);float g=exp(-pw(max(e,0.)/2.6,1.3))*fl*p_glow;k+=p_ember.rgb*g*1.25+vec3(1.,.8,.4)*pow(sat(g),4.)*.5+p_ember.rgb*exp(-max(e,0.)/14.)*.16*p_glow*fl;return vec4(max(k,0.),1.)*c.a*a;}
