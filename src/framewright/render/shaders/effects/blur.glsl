/*! {"id":"directional_blur","name":"Directional Blur","category":"blur","desc":"Motion streaks along any angle","tags":"motion blur linear camera pan speed","params":{"length":{"type":"float","default":90,"min":0,"max":1200,"unit":"px","desc":"Streak length"},"angle":{"type":"angle","default":0},"side":{"type":"enum","options":["both","forward","backward"],"default":"both","desc":"Which way the streaks run"},"highlights":{"type":"float","default":0.25,"min":0,"max":1,"desc":"Bright areas leave stronger streaks"}},"passes":2,"expand":"length*0.6","presets":{"subtle":{"length":30},"vertical":{"length":160,"angle":90},"speed":{"length":320,"highlights":0.6},"light_trails":{"length":600,"highlights":1}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
vec4 effect(vec2 uv){
  float a=radians(p_angle),n=pass_==0?32.:20.,len=pass_==0?p_length:p_length/32.;vec2 d=vec2(cos(a),sin(a))*len/res;float o=p_side==0?-.5:p_side==1?-1.:0.;if(pass_==1)o=-.5;
  vec4 s=vec4(0);
  for(float i=0.;i<n;i++){vec4 c=S(uv+d*(o+(i+.5)/n));if(pass_==0){c=L(c);c.rgb*=1.+p_highlights*5.*smoothstep(.45,1.,luma(c.rgb));}s+=c;}
  s/=n;return pass_==1?G(s):s;}
/*! {"id":"radial_blur","name":"Radial Blur","category":"blur","desc":"Spins the picture around a point","tags":"spin rotate wheel rotary","params":{"angle":{"type":"float","default":14,"min":0,"max":180,"desc":"Arc of the blur in degrees"},"center":{"type":"vec2","default":[0.5,0.5],"min":0,"max":1},"sharp":{"type":"float","default":0.12,"min":0,"max":1.5,"desc":"Radius that stays sharp (1 = frame height)"},"soft":{"type":"float","default":0.5,"min":0.01,"max":1.5,"desc":"How gradually the blur sets in"},"highlights":{"type":"float","default":0.2,"min":0,"max":1}},"passes":2,"presets":{"gentle":{"angle":6,"sharp":0.2},"wheel":{"angle":45,"sharp":0},"vertigo":{"angle":90,"sharp":0.05,"highlights":0.6}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
vec2 toP(vec2 u,vec2 c){return (u-c)*vec2(res.x/res.y,1.);} // centred, 1 = frame height
vec2 toU(vec2 p,vec2 c){return p*vec2(res.y/res.x,1.)+c;}
vec4 effect(vec2 uv){
  vec2 p=toP(uv,p_center);float r=length(p),k=smoothstep(p_sharp,p_sharp+p_soft,r),arc=radians(p_angle)*k,n=pass_==0?32.:16.;if(pass_==1)arc/=32.;
  vec4 s=vec4(0);
  for(float i=0.;i<n;i++){vec4 c=Sm(toU(rot(arc*((i+.5)/n-.5))*p,p_center));if(pass_==0){c=L(c);c.rgb*=1.+p_highlights*4.*smoothstep(.45,1.,luma(c.rgb));}s+=c;}
  s/=n;return pass_==1?G(s):s;}
/*! {"id":"zoom_blur","name":"Zoom Blur","category":"blur","desc":"Streaks rush towards or away from a point","tags":"radial speed burst chromo zoom warp","params":{"amount":{"type":"float","default":0.22,"min":0,"max":1},"center":{"type":"vec2","default":[0.5,0.5],"min":0,"max":1},"sharp":{"type":"float","default":0.08,"min":0,"max":1.5,"desc":"Radius that stays sharp (1 = frame height)"},"soft":{"type":"float","default":0.4,"min":0.01,"max":1.5},"chroma":{"type":"float","default":0,"min":0,"max":1,"desc":"Splits the streaks into colours"},"highlights":{"type":"float","default":0.3,"min":0,"max":1}},"passes":2,"presets":{"gentle":{"amount":0.1,"sharp":0.2},"burst":{"amount":0.5,"sharp":0},"chromo_zoom":{"amount":0.3,"chroma":0.7},"light_speed":{"amount":0.9,"sharp":0,"highlights":1}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
vec2 toP(vec2 u,vec2 c){return (u-c)*vec2(res.x/res.y,1.);} // centred, 1 = frame height
vec2 toU(vec2 p,vec2 c){return p*vec2(res.y/res.x,1.)+c;}
vec4 effect(vec2 uv){
  vec2 p=uv-p_center;float k=smoothstep(p_sharp,p_sharp+p_soft,length(toP(uv,p_center))),a=p_amount*k,n=pass_==0?28.:16.;if(pass_==1)a/=28.;
  vec4 s=vec4(0);
  for(float i=0.;i<n;i++){float z=exp(-a*(i+.5)/n);vec4 c;
    if(pass_==0&&p_chroma>0.){float q=p_chroma*k*.09;c=vec4(0);vec4 r=L(Sm(p_center+p*z*(1.-q))),g=L(Sm(p_center+p*z)),b=L(Sm(p_center+p*z*(1.+q)));c=vec4(r.r,g.g,b.b,(r.a+g.a+b.a)/3.);}
    else{c=Sm(p_center+p*z);if(pass_==0)c=L(c);}
    if(pass_==0)c.rgb*=1.+p_highlights*4.*k*smoothstep(.45,1.,luma(c.rgb));s+=c;}
  s/=n;return pass_==1?G(s):s;}
/*! {"id":"camera_shake_blur","name":"Camera Shake Blur","category":"blur","desc":"Long exposure held by an unsteady hand","tags":"handheld path motion long exposure","params":{"size":{"type":"float","default":60,"min":0,"max":400,"unit":"px","desc":"Length of the shaken path"},"complexity":{"type":"float","default":1.4,"min":0.2,"max":5,"desc":"Number of bends in the path"},"speed":{"type":"float","default":0,"min":0,"max":24,"desc":"New path this many times a second (0 = one fixed path)"},"highlights":{"type":"float","default":0.8,"min":0,"max":1,"desc":"Lights draw the path"}},"mips":true,"expand":"size*0.7","presets":{"slight":{"size":20,"highlights":0.4},"night_lights":{"size":140,"complexity":2.4,"highlights":1},"nervous":{"size":50,"speed":12}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
float n1(float x,float s){return vnoise(vec2(x,s*17.31+3.7))*2.-1.;} // smooth 1D noise, -1..1
vec4 effect(vec2 uv){
  float sd=seed+floor(time*p_speed)*7.;vec4 s=vec4(0);float lod=max(0.,log2(p_size/26.));const float n=56.;
  vec2 m=vec2(0);for(float i=0.;i<8.;i++)m+=vec2(n1(i/8.*p_complexity*2.,sd),n1(i/8.*p_complexity*2.,sd+5.))/8.;
  for(float i=0.;i<n;i++){float t=i/n*p_complexity*2.;vec2 o=vec2(n1(t,sd),n1(t,sd+5.))-m;o+=.18*vec2(n1(t*3.1,sd+9.),n1(t*3.1,sd+11.));
    vec4 c=L(textureLod(tex,uv+o*p_size/res,lod));c.rgb*=1.+p_highlights*6.*smoothstep(.5,1.,luma(c.rgb));s+=c;}
  return G(s/n);}
/*! {"id":"progressive_blur","name":"Progressive Blur","category":"blur","desc":"Blur that grows along a direction, for text areas and soft edges","tags":"gradient variable ios fade header","params":{"radius":{"type":"float","default":90,"min":0,"max":500,"unit":"px","desc":"Strength at the far end"},"angle":{"type":"angle","default":90,"desc":"Direction in which the blur grows (90 = down)"},"start":{"type":"float","default":0.45,"min":0,"max":1,"desc":"Where the blur begins"},"end":{"type":"float","default":1,"min":0,"max":1,"desc":"Where it reaches full strength"},"shape":{"type":"enum","options":["linear","both_sides","radial"],"default":"linear"},"tint":{"type":"color","default":"#00000000","desc":"Colour laid over the blurred end; its alpha is the strength"}},"inputs":{"b1":{"op":"blur","radius":"(radius)*0.07"},"b2":{"op":"blur","radius":"(radius)*0.2"},"b3":{"op":"blur","radius":"(radius)*0.5"},"b4":{"op":"blur","radius":"(radius)*1"}},"expand":"radius","presets":{"top":{"angle":-90},"bottom_dark":{"tint":"#000000A0","start":0.4},"sides":{"angle":0,"shape":"both_sides","start":0.35},"vignette":{"shape":"radial","start":0.3}}} */
vec4 bl(vec2 u,float k){k=sat(k);return k<.07?mix(S(u),texture(b1,u),k/.07):k<.2?mix(texture(b1,u),texture(b2,u),(k-.07)/.13):k<.5?mix(texture(b2,u),texture(b3,u),(k-.2)/.3):mix(texture(b3,u),texture(b4,u),(k-.5)/.5);} // blur of varying strength
vec4 effect(vec2 uv){
  float a=radians(p_angle);vec2 d=vec2(cos(a),sin(a)),q=uv-.5;float t=dot(q,d)/(abs(d.x)+abs(d.y))+.5;
  if(p_shape==1)t=abs(t-.5)*2.;if(p_shape==2)t=length(q)*1.414;
  float k=sat((t-p_start)/max(p_end-p_start,1e-3));k=k*k*(3.-2.*k);
  vec4 c=bl(uv,k*k*.6+k*.4);return vec4(mix(c.rgb,p_tint.rgb*c.a,p_tint.a*k),c.a);}
/*! {"id":"mosaic_blur","name":"Mosaic Blur","category":"blur","desc":"Soft pixelation, from hard tiles to melted blocks","tags":"pixelate censor privacy square","params":{"size":{"type":"float","default":48,"min":2,"max":400,"unit":"px","desc":"Tile size"},"softness":{"type":"float","default":0.45,"min":0,"max":1,"desc":"0 = hard tiles, 1 = smooth blend between them"},"shape":{"type":"enum","options":["square","diamond","hexagon"],"default":"square"}},"mips":true,"presets":{"censor":{"size":70,"softness":0},"melted":{"size":90,"softness":1},"hex":{"size":50,"shape":"hexagon","softness":0},"diamond":{"size":60,"shape":"diamond","softness":0.3}}} */
vec4 effect(vec2 uv){
  float s=max(p_size,1.);vec2 p=uv*res-res*.5;
  if(p_shape==2){vec2 r=vec2(1.,1.7320508),h=r*.5,q=p/s;vec2 a=mod(q,r)-h,b=mod(q-h,r)-h,g=dot(a,a)<dot(b,b)?a:b;return textureLod(tex,((q-g)*s+res*.5)/res,max(0.,log2(s)-.6));}
  mat2 m=p_shape==1?mat2(.7071,.7071,-.7071,.7071):mat2(1);vec2 q=m*p/s,i=floor(q),f=fract(q);
  if(p_softness<.01)return textureLod(tex,(transpose(m)*((i+.5)*s)+res*.5)/res,max(0.,log2(s)-.5));
  vec2 w=smoothstep(.5-p_softness*.5,.5+p_softness*.5,f);vec4 c=vec4(0);for(int y=0;y<2;y++)for(int x=0;x<2;x++){vec2 g=vec2(x,y),e=mix(1.-w,w,g);c+=textureLod(tex,clamp((transpose(m)*((i+g)*s)+res*.5)/res,0.,1.),max(0.,log2(s)-.5))*e.x*e.y;}
  return c;}
/*! {"id":"frosted_glass","name":"Frosted Glass","category":"blur","desc":"Milky glass with a fine grain","tags":"acrylic satin bathroom window privacy glassmorphism","params":{"blur":{"type":"float","default":50,"min":0,"max":300,"unit":"px"},"roughness":{"type":"float","default":14,"min":0,"max":80,"unit":"px","desc":"How far the grain scatters the picture"},"grain":{"type":"float","default":3,"min":1,"max":30,"unit":"px","desc":"Size of the grain"},"tint":{"type":"color","default":"#FFFFFF"},"tint_amount":{"type":"float","default":0.12,"min":0,"max":1},"shine":{"type":"float","default":0.35,"min":0,"max":1,"desc":"Sparkle of the grain"}},"inputs":{"blurred":{"op":"blur","radius":"blur"}},"expand":"blur","presets":{"light":{"blur":20,"roughness":8,"tint_amount":0.05},"heavy":{"blur":120,"roughness":20,"tint_amount":0.2},"icy":{"blur":40,"roughness":30,"grain":8,"tint":"#CFE6FF","shine":0.8},"dark":{"blur":70,"tint":"#0A0C12","tint_amount":0.45,"shine":0.2}}} */
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){
  vec2 p=uv*res/max(p_grain,.7);float e=.35;vec2 g=vec2(fn(p+vec2(e,0),1.)-fn(p-vec2(e,0),1.),fn(p+vec2(0,e),1.)-fn(p-vec2(0,e),1.))+.6*(hash22(floor(uv*res))-.5);
  vec4 c=vec4(0);for(int i=0;i<4;i++){vec2 j=hash22(floor(uv*res)+float(i)*19.7)-.5;c+=texture(blurred,uv+(g*1.6+j*.8)*p_roughness/res);}c*=.25;
  float a=c.a;c.rgb=mix(c.rgb,p_tint.rgb*a,p_tint_amount);c.rgb+=a*p_shine*(.05*g.y-.03*g.x+.05*(hash21(floor(uv*res)+3.)-.5));return c;}
/*! {"id":"bokeh_blur","name":"Bokeh Blur","category":"blur","desc":"Lens defocus with shaped highlights","tags":"lens blur defocus camera iris aperture out of focus","params":{"radius":{"type":"float","default":36,"min":0,"max":200,"unit":"px"},"shape":{"type":"enum","options":["disc","hexagon","octagon","triangle","heart","star"],"default":"disc"},"highlights":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Bright points open up into bokeh shapes"},"threshold":{"type":"float","default":0.6,"min":0,"max":1,"desc":"Where highlights begin"},"rotation":{"type":"angle","default":0},"squeeze":{"type":"float","default":1,"min":0.4,"max":1,"desc":"Below 1 gives tall anamorphic ovals"}},"passes":2,"expand":"radius","inputs":{"hi":{"op":"blur","radius":"radius*0.16","pre":true}},"presets":{"soft":{"radius":16,"highlights":0.3},"hexagon":{"radius":44,"shape":"hexagon","highlights":0.9,"rotation":12},"anamorphic":{"radius":48,"squeeze":0.55,"highlights":0.8},"hearts":{"radius":56,"shape":"heart","highlights":1},"stars":{"radius":60,"shape":"star","highlights":1}}} */
float sq(float x){return x*x;}
vec2 sq(vec2 x){return x*x;}
vec3 sq(vec3 x){return x*x;}
float pw(float x,float e){return pow(max(x,0.),e);} vec2 pw(vec2 x,vec2 e){return pow(max(x,0.),e);} vec3 pw(vec3 x,vec3 e){return pow(max(x,0.),e);} // pow of a negative number is undefined
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
vec4 prefilter(vec2 uv){vec4 c=L(texture(tex,uv));float y=max(c.r,max(c.g,c.b));c.rgb*=1.+p_highlights*14.*pw(smoothstep(toLin(vec3(p_threshold)).r,1.05,y),1.5);return c;}
float shp(float a){
  if(p_shape==0)return 1.;
  if(p_shape<4){float n=p_shape==1?6.:p_shape==2?8.:3.,k=PI/n;a+=p_shape==3?PI*.5:0.;return cos(k)/cos(mod(a+k*2.*4.,2.*k)-k);}
  if(p_shape==5){float k=PI/5.,f=abs(mod(a+PI*.5,2.*k)-k)/k;return mix(.4,1.,pw(f,1.5));}
  return 1.;}
vec4 effect(vec2 uv){
  if(p_radius<.5)return S(uv);
  mat2 m=rot(radians(p_rotation));vec4 s=vec4(0);float w=0.;
  if(pass_==1){for(float i=0.;i<16.;i++){float a=i*2.39996323,r=sqrt((i+.5)/16.);vec2 o=vec2(cos(a),sin(a))*r*p_radius*.1;o.x*=p_squeeze;s+=S(uv+o/res);}return G(s/16.);}
  if(p_shape==4){ // heart: scaled copies of the outline
    for(int j=0;j<=4;j++){int cnt=max(1,j*7);for(int i=0;i<cnt;i++){float t=TAU*float(i)/float(cnt);vec2 o=vec2(sin(t)*sin(t)*sin(t),-(13.*cos(t)-5.*cos(2.*t)-2.*cos(3.*t)-cos(4.*t))/16.-.12)*float(j)/4.;o=m*o*p_radius*.95;o.x*=p_squeeze;float k=length(vec2(3.*sq(sin(t))*cos(t),(13.*sin(t)-10.*sin(2.*t)-6.*sin(3.*t)-4.*sin(4.*t))/16.))+.03;s+=texture(hi,uv-o/res)*k;w+=k;}}return s/w;}
  int rings=p_shape==5?3:4,q=p_shape==2?8:p_shape==5?10:6;
  for(int j=0;j<=rings;j++){int cnt=max(1,j*q);for(int i=0;i<cnt;i++){float a=TAU*float(i)/float(cnt)-PI*.5,k=shp(a);vec2 o=m*(vec2(cos(a),sin(a))*float(j)/float(rings)*k)*p_radius*.93;o.x*=p_squeeze;k=j==0?.7:k*k;s+=texture(hi,uv-o/res)*k;w+=k;}}
  return s/w;}
/*! {"id":"swirl_blur","name":"Swirl Blur","category":"blur","desc":"Blur that follows a spiral into the centre","tags":"twist vortex spin zoom","params":{"amount":{"type":"float","default":24,"min":0,"max":120,"desc":"Arc of the blur in degrees"},"pull":{"type":"float","default":0.25,"min":-1,"max":1,"desc":"How much the spiral pulls inwards"},"twist":{"type":"float","default":0.6,"min":-4,"max":4,"desc":"Bends the picture itself"},"center":{"type":"vec2","default":[0.5,0.5],"min":0,"max":1},"sharp":{"type":"float","default":0.05,"min":0,"max":1}},"passes":2,"presets":{"gentle":{"amount":10,"twist":0.2,"pull":0.1},"whirlpool":{"amount":60,"twist":2.5,"pull":0.4},"hypnotic":{"amount":100,"pull":0.8,"twist":0}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
vec2 toP(vec2 u,vec2 c){return (u-c)*vec2(res.x/res.y,1.);} // centred, 1 = frame height
vec2 toU(vec2 p,vec2 c){return p*vec2(res.y/res.x,1.)+c;}
vec4 effect(vec2 uv){
  vec2 p=toP(uv,p_center);float r=length(p),k=smoothstep(p_sharp,p_sharp+.5,r),n=pass_==0?32.:12.,arc=radians(p_amount)*k,z=p_pull*k*.6;
  if(pass_==1){arc/=32.;z/=32.;}else p=rot(p_twist*exp(-r*2.2))*p;
  vec4 s=vec4(0);for(float i=0.;i<n;i++){float t=(i+.5)/n-(pass_==0?0.:.5);vec4 c=Sm(toU(rot(arc*t)*p*exp(-z*t),p_center));s+=pass_==0?L(c):c;}
  s/=n;return pass_==1?G(s):s;}
/*! {"id":"edge_blur","name":"Edge Blur","category":"blur","desc":"Sharp centre, blurred surroundings","tags":"iris focus lensbaby subject vignette","params":{"radius":{"type":"float","default":70,"min":0,"max":400,"unit":"px"},"size":{"type":"float","default":0.32,"min":0,"max":1.5,"desc":"Size of the sharp area (1 = frame height)"},"softness":{"type":"float","default":0.45,"min":0.01,"max":1.5},"center":{"type":"vec2","default":[0.5,0.5],"min":0,"max":1},"stretch":{"type":"float","default":1.3,"min":0.3,"max":4,"desc":"Width of the sharp area compared with its height"},"darken":{"type":"float","default":0,"min":0,"max":1}},"inputs":{"b1":{"op":"blur","radius":"(radius)*0.07"},"b2":{"op":"blur","radius":"(radius)*0.2"},"b3":{"op":"blur","radius":"(radius)*0.5"},"b4":{"op":"blur","radius":"(radius)*1"}},"presets":{"portrait":{"size":0.4,"stretch":0.8,"center":[0.5,0.4]},"dreamy":{"radius":140,"size":0.2,"softness":0.8},"tunnel":{"radius":100,"size":0.25,"stretch":1,"darken":0.6}}} */
vec4 bl(vec2 u,float k){k=sat(k);return k<.07?mix(S(u),texture(b1,u),k/.07):k<.2?mix(texture(b1,u),texture(b2,u),(k-.07)/.13):k<.5?mix(texture(b2,u),texture(b3,u),(k-.2)/.3):mix(texture(b3,u),texture(b4,u),(k-.5)/.5);} // blur of varying strength
vec2 toP(vec2 u,vec2 c){return (u-c)*vec2(res.x/res.y,1.);} // centred, 1 = frame height
vec2 toU(vec2 p,vec2 c){return p*vec2(res.y/res.x,1.)+c;}
vec4 effect(vec2 uv){vec2 p=toP(uv,p_center);p.x/=p_stretch;float k=smoothstep(p_size,p_size+p_softness,length(p));vec4 c=bl(uv,k);c.rgb*=1.-p_darken*k*.85;return c;}
/*! {"id":"prism_blur","name":"Prism Blur","category":"blur","desc":"Rainbow-edged blur towards the frame border","tags":"chromatic aberration spectral lens dispersion","params":{"strength":{"type":"float","default":0.12,"min":0,"max":0.6},"aberration":{"type":"float","default":1,"min":0,"max":1,"desc":"Colour separation"},"center":{"type":"vec2","default":[0.5,0.5],"min":0,"max":1},"sharp":{"type":"float","default":0.1,"min":0,"max":1},"twist":{"type":"float","default":0,"min":-1,"max":1,"desc":"Turns the streaks into a swirl"},"vignette":{"type":"float","default":0.2,"min":0,"max":1}},"presets":{"subtle":{"strength":0.05},"crystal":{"strength":0.25,"vignette":0},"trippy":{"strength":0.35,"twist":0.5}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
vec2 toP(vec2 u,vec2 c){return (u-c)*vec2(res.x/res.y,1.);} // centred, 1 = frame height
vec2 toU(vec2 p,vec2 c){return p*vec2(res.y/res.x,1.)+c;}
vec4 effect(vec2 uv){
  vec2 p=toP(uv,p_center);float r=length(p),k=smoothstep(p_sharp,p_sharp+.8,r)*p_strength;vec4 s=vec4(0);vec3 w=vec3(0);float j=hash21(uv*res)-.5;const float n=40.;
  for(float i=0.;i<n;i++){float t=(i+.5+j)/n;vec3 q=mix(vec3(1),max(vec3(0),1.-abs(t*4.-vec3(3.2,2.,.8))/1.4)*1.9,p_aberration);
    vec4 c=L(Sm(toU(rot(p_twist*k*(t-.5)*2.)*p*(1.-k*(t-.35)*1.6),p_center)));s+=vec4(c.rgb*q,c.a);w+=q;}
  s=G(vec4(s.rgb/w,s.a/n));s.rgb*=1.-p_vignette*smoothstep(.45,1.15,r);return s;}
/*! {"id":"ghost_blur","name":"Ghost Blur","category":"blur","desc":"Several faint copies drift apart","tags":"double vision drunk echo offset exposure","params":{"distance":{"type":"float","default":60,"min":0,"max":600,"unit":"px","desc":"Spread of the copies"},"copies":{"type":"int","default":4,"min":1,"max":12},"angle":{"type":"angle","default":0},"fade":{"type":"float","default":0.7,"min":0.1,"max":1,"desc":"Strength of each further copy"},"drift":{"type":"float","default":0.4,"min":0,"max":4,"desc":"Slow wandering speed"}},"expand":"distance","presets":{"double_vision":{"copies":1,"distance":80,"fade":0.9},"dizzy":{"copies":6,"distance":130,"drift":1.2},"vertical":{"angle":90,"copies":5}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
float n1(float x,float s){return vnoise(vec2(x,s*17.31+3.7))*2.-1.;} // smooth 1D noise, -1..1
vec4 effect(vec2 uv){
  vec4 s=L(S(uv));float w=1.,k=1.;float a=radians(p_angle)+n1(time*p_drift*.7,2.)*.5*step(.001,p_drift);vec2 d=vec2(cos(a),sin(a))*p_distance/res*(1.+.35*n1(time*p_drift,1.)*step(.001,p_drift));
  for(int i=1;i<=p_copies;i++){float t=float((i+1)/2)/float((p_copies+1)/2)*(i%2==0?-1.:1.);k*=p_fade;s+=L(S(uv+d*t))*k;w+=k;}
  return G(s/w);}
/*! {"id":"wave_blur","name":"Wave Blur","category":"blur","desc":"Blur that flows along curved lines","tags":"curvy flow silk painterly","params":{"length":{"type":"float","default":120,"min":0,"max":600,"unit":"px"},"scale":{"type":"float","default":420,"min":60,"max":3000,"unit":"px","desc":"Size of the curves"},"speed":{"type":"float","default":0.3,"min":0,"max":3},"wander":{"type":"float","default":0.7,"min":0,"max":2,"desc":"How much the flow bends"},"angle":{"type":"angle","default":0}},"presets":{"silky":{"length":260,"scale":700},"tight":{"length":80,"scale":160,"wander":1.2},"falling":{"angle":90,"length":300,"wander":0.4}}} */
vec4 L(vec4 c){return c.a>1e-5?vec4(toLin(c.rgb/c.a)*c.a,c.a):vec4(0);} // premultiplied, to linear light and back
vec4 G(vec4 c){return c.a>1e-5?vec4(toSrgb(max(c.rgb,0.)/c.a)*c.a,c.a):vec4(0);}
vec2 gvec(vec2 i,float t){float a=hash21(i)*TAU+t;return vec2(cos(a),sin(a));}
float fn(vec2 p,float t){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);return 1.5*mix(mix(dot(gvec(i,t),f),dot(gvec(i+vec2(1,0),t),f-vec2(1,0)),u.x),mix(dot(gvec(i+vec2(0,1),t),f-vec2(0,1)),dot(gvec(i+1.,t),f-1.),u.x),u.y);} // flow noise, about -1..1, evolves with t
float ffbm(vec2 p,float t,int oct){float a=.5,s=0.;for(int i=0;i<oct;i++){s+=a*fn(p,t*(1.+float(i)*.35));p=mat2(1.6,1.2,-1.2,1.6)*p+7.3;a*=.5;}return s;}
vec4 effect(vec2 uv){
  vec4 s=vec4(0);float w=0.;const int n=22;float st=p_length/float(n)*.5,j=hash21(uv*res);
  for(int d=-1;d<=1;d+=2){vec2 p=uv*res;for(int i=0;i<n;i++){float a=radians(p_angle)+p_wander*2.4*fn(p/p_scale,time*p_speed*2.);p+=vec2(cos(a),sin(a))*st*float(d)*(i==0?j:1.);float k=1.-float(i)/float(n);s+=L(Sm(p/res))*k;w+=k;}}
  return G(s/w);}
/*! {"id":"box_blur","name":"Box Blur","category":"blur","desc":"Classic even blur with optional repeats","tags":"average fast","params":{"radius":{"type":"float","default":30,"min":0,"max":300,"unit":"px"},"iterations":{"type":"int","default":2,"min":1,"max":6,"desc":"1 = blocky, 3 or more = close to gaussian"},"direction":{"type":"enum","options":["both","horizontal","vertical"],"default":"both"}},"passes":"iterations*2","expand":"radius*iterations","presets":{"blocky":{"iterations":1},"smooth":{"iterations":4},"horizontal":{"direction":"horizontal","radius":80}}} */
vec4 effect(vec2 uv){
  bool h=pass_%2==0;if((h&&p_direction==2)||(!h&&p_direction==1)||p_radius<.5)return S(uv);
  float n=min(ceil(p_radius),30.),st=p_radius/n;vec2 d=(h?vec2(1,0):vec2(0,1))*st/res;vec4 s=S(uv);for(float i=.5;i<n;i++)s+=S(uv+d*(i+.5))+S(uv-d*(i+.5));return s/(2.*floor(n)+1.);}
/*! {"id":"compound_blur","name":"Compound Blur","category":"blur","desc":"Blur strength read from a map picture or from the image itself","tags":"variable map depth matte","params":{"radius":{"type":"float","default":80,"min":0,"max":400,"unit":"px"},"map":{"type":"asset","default":null,"desc":"Bright areas of this picture blur more; empty = the clip's own brightness"},"low":{"type":"float","default":0,"min":0,"max":1,"desc":"Map value with no blur"},"high":{"type":"float","default":1,"min":0,"max":1,"desc":"Map value with full blur"},"invert":{"type":"bool","default":false}},"inputs":{"b1":{"op":"blur","radius":"(radius)*0.07"},"b2":{"op":"blur","radius":"(radius)*0.2"},"b3":{"op":"blur","radius":"(radius)*0.5"},"b4":{"op":"blur","radius":"(radius)*1"}},"presets":{"glow_haze":{"low":0.4,"high":0.9},"shadows_melt":{"invert":true,"low":0.5}}} */
vec4 bl(vec2 u,float k){k=sat(k);return k<.07?mix(S(u),texture(b1,u),k/.07):k<.2?mix(texture(b1,u),texture(b2,u),(k-.07)/.13):k<.5?mix(texture(b2,u),texture(b3,u),(k-.2)/.3):mix(texture(b3,u),texture(b4,u),(k-.5)/.5);} // blur of varying strength
vec4 effect(vec2 uv){vec3 m=has_map==1?texture(p_map,uv).rgb:unpre(texture(b2,uv)).rgb;float k=sat((luma(m)-p_low)/max(p_high-p_low,1e-3));if(p_invert==1)k=1.-k;return bl(uv,k);}
/*! {"id":"channel_blur","name":"Channel Blur","category":"blur","desc":"Blurs red, green and blue by different amounts","tags":"rgb chroma bleed colour","params":{"red":{"type":"float","default":18,"min":0,"max":300,"unit":"px"},"green":{"type":"float","default":0,"min":0,"max":300,"unit":"px"},"blue":{"type":"float","default":40,"min":0,"max":300,"unit":"px"}},"inputs":{"br":{"op":"blur","radius":"red"},"bg_":{"op":"blur","radius":"green"},"bb":{"op":"blur","radius":"blue"}},"expand":"max(red,max(green,blue))","presets":{"blue_haze":{"red":0,"blue":120},"warm_halo":{"red":140,"blue":0},"chroma_soft":{"red":30,"blue":30}}} */
vec4 effect(vec2 uv){vec4 r=texture(br,uv),g=texture(bg_,uv),b=texture(bb,uv);return vec4(r.r,g.g,b.b,max(r.a,max(g.a,b.a)));}
/*! {"id":"cross_blur","name":"Cross Blur","category":"blur","desc":"Horizontal and vertical streaks at once","tags":"star woven","params":{"radius_x":{"type":"float","default":160,"min":0,"max":600,"unit":"px"},"radius_y":{"type":"float","default":160,"min":0,"max":600,"unit":"px"},"mode":{"type":"enum","options":["blend","lighten","screen"],"default":"lighten"},"mix_original":{"type":"float","default":0.5,"min":0,"max":1,"desc":"How much of the sharp picture stays"}},"inputs":{"bx":{"op":"blur","radius":"radius_x","radius_y":"0"},"by":{"op":"blur","radius":"0","radius_y":"radius_y"}},"expand":"max(radius_x,radius_y)*0.5","presets":{"star":{"mode":"screen","radius_x":260,"radius_y":260,"mix_original":0.6},"woven":{"mode":"blend","mix_original":0}}} */
vec4 effect(vec2 uv){vec4 a=texture(bx,uv),b=texture(by,uv),o=S(uv),c=p_mode==0?(a+b)*.5:p_mode==1?max(a,b):vec4(screen_(a.rgb*.75,b.rgb*.75),max(a.a,b.a));return mix(c,p_mode==0?o:max(c,o),p_mix_original);}
/*! {"id":"focus_hunt","name":"Focus Hunt","category":"blur","desc":"Lens searching for focus, or a slow pull into sharpness","tags":"autofocus breathing back to focus camera","params":{"radius":{"type":"float","default":70,"min":0,"max":400,"unit":"px"},"mode":{"type":"enum","options":["hunt","pull_in","pull_out","pulse"],"default":"hunt"},"speed":{"type":"float","default":0.8,"min":0.05,"max":6,"desc":"Searches or pulses a second; a pull lasts 1/speed seconds"},"breathing":{"type":"float","default":0.04,"min":0,"max":0.3,"desc":"Zoom that goes with the focus change"}},"neutral":true,"inputs":{"b1":{"op":"blur","radius":"(radius)*0.07"},"b2":{"op":"blur","radius":"(radius)*0.2"},"b3":{"op":"blur","radius":"(radius)*0.5"},"b4":{"op":"blur","radius":"(radius)*1"}},"presets":{"intro":{"mode":"pull_in","speed":1.2},"outro":{"mode":"pull_out","speed":1},"heartbeat":{"mode":"pulse","speed":1.6,"radius":40}}} */
float sq(float x){return x*x;}
vec2 sq(vec2 x){return x*x;}
vec3 sq(vec3 x){return x*x;}
float pw(float x,float e){return pow(max(x,0.),e);} vec2 pw(vec2 x,vec2 e){return pow(max(x,0.),e);} vec3 pw(vec3 x,vec3 e){return pow(max(x,0.),e);} // pow of a negative number is undefined
vec4 bl(vec2 u,float k){k=sat(k);return k<.07?mix(S(u),texture(b1,u),k/.07):k<.2?mix(texture(b1,u),texture(b2,u),(k-.07)/.13):k<.5?mix(texture(b2,u),texture(b3,u),(k-.2)/.3):mix(texture(b3,u),texture(b4,u),(k-.5)/.5);} // blur of varying strength
float n1(float x,float s){return vnoise(vec2(x,s*17.31+3.7))*2.-1.;} // smooth 1D noise, -1..1
vec4 effect(vec2 uv){
  float x=time*p_speed,k;
  if(p_mode==0){k=abs(n1(x*2.,seed))*1.5;k=smoothstep(.12,.9,k)+.18*abs(sin(x*9.))*smoothstep(.2,.6,k);}
  else if(p_mode==1){k=sq(1.-sat(x));k+=.12*sin(x*9.)*step(x,1.3)*sat(1.3-x);k=abs(k);}
  else if(p_mode==2)k=sq(sat(1.-(dur-time)*p_speed));
  else k=pw(.5+.5*cos(x*TAU),4.);
  k=sat(k);vec2 q=.5+(uv-.5)*(1.-p_breathing*k);return bl(q,k);}
