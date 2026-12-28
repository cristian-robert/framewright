/*! {"id":"copy"} */
vec4 effect(vec2 uv){return texture(tex,uv);}
/*! {"id":"blur1d"} */
uniform vec2 dir; uniform float sigma; uniform int zero;
vec4 effect(vec2 uv){
  vec4 s=texture(tex,uv);float w=1.;int n=int(ceil(sigma*2.6));
  for(int i=1;i<=n;i+=2){ // two texels per fetch
    float a=float(i),b=a+1.,ga=exp(-a*a/(2.*sigma*sigma)),gb=exp(-b*b/(2.*sigma*sigma)),g=ga+gb,o=(a*ga+b*gb)/g;
    vec2 d=dir*o/res;s+=(texture(tex,uv+d)+texture(tex,uv-d))*g;w+=2.*g;}
  return s/w;}
/*! {"id":"upcubic"} */
vec4 effect(vec2 uv){ // smooth upsample for low-res blurs
  vec2 sz=vec2(textureSize(tex,0)),q=uv*sz-.5,f=fract(q);q-=f;
  vec2 w0=(1.-f)*(1.-f)*(1.-f)/6.,w1=(4.-6.*f*f+3.*f*f*f)/6.,w2=(1.+3.*f+3.*f*f-3.*f*f*f)/6.,w3=f*f*f/6.;
  vec2 g0=w0+w1,g1=w2+w3,a=(q-.5+w1/g0)/sz,b=(q+1.5+w3/g1)/sz;
  return (texture(tex,a)*g0.x+texture(tex,vec2(b.x,a.y))*g1.x)*g0.y+(texture(tex,vec2(a.x,b.y))*g0.x+texture(tex,b)*g1.x)*g1.y;}
/*! {"id":"shape_stage"} */
uniform vec4 crop; uniform float radius; uniform float bw; uniform vec4 bcolor; uniform vec4 inner; // inner: content rect in uv (x0,y0,x1,y1)
uniform sampler2D maskTex; uniform int hasMask; uniform vec4 wipe; uniform float wipeSoft;
vec4 effect(vec2 uv){
  vec4 c=texture(tex,uv);vec2 a=mix(inner.xy,inner.zw,crop.xy),b=mix(inner.xy,inner.zw,1.-crop.zw);
  vec2 ctr=(a+b)*.5*res,h=max((b-a)*.5*res,vec2(0));float d=sdBox(uv*res-ctr,h,min(radius,min(h.x,h.y)));
  float hard=(crop==vec4(0)&&radius<=0.&&bw<=0.)?1.:sat(.5-d);
  if(bw>0.){float k=sat(.5-(d+bw));vec4 bc=pre(bcolor);c=mix(bc+c*(1.-bc.a),c,k);}
  c*=hard;
  if(hasMask==1)c*=texture(maskTex,uv).r;
  if(wipe!=vec4(0)){vec2 q=(uv-inner.xy)/(inner.zw-inner.xy);vec2 s=vec2(max(wipeSoft,1.5/res.x),max(wipeSoft,1.5/res.y));
    vec2 lo=smoothstep(wipe.xy-s,wipe.xy+s,q+s*(2.*step(wipe.xy,vec2(0)))),hi=smoothstep(wipe.zw-s,wipe.zw+s,1.-q+s*(2.*step(wipe.zw,vec2(0))));c*=lo.x*lo.y*hi.x*hi.y;}
  return c;}
/*! {"id":"mixmask"} */
uniform sampler2D maskTex; uniform int hasMask; uniform float amount;
vec4 effect(vec2 uv){float k=amount;if(hasMask==1)k*=texture(maskTex,uv).r;return mix(texture(tex0,uv),texture(tex,uv),k);}
/*! {"id":"maskcomb"} */
uniform sampler2D b; uniform int op; uniform float opacity; uniform int inv; uniform int first;
vec4 effect(vec2 uv){float m=texture(b,uv).r;if(inv==1)m=1.-m;m*=opacity;float a=texture(tex,uv).r;
  if(first==1)return vec4(op==1?1.-m:m);
  if(op==0)a=max(a,m);else if(op==1)a=a*(1.-m);else if(op==2)a=a*m;else a=abs(a-m);return vec4(a);}
/*! {"id":"maskgen"} */
uniform int mtype; uniform vec2 low_high; uniform float softness; uniform vec4 key; uniform float tol; uniform int channel;
vec4 effect(vec2 uv){ // masks computed from the picture itself
  vec4 c=unpre(texture(tex,uv));float m;
  if(mtype==0){float y=luma(c.rgb);m=smoothstep(low_high.x-softness,low_high.x+1e-4,y)*(1.-smoothstep(low_high.y-1e-4,low_high.y+softness,y));}
  else if(mtype==1){vec3 a=lin2oklab(toLin(c.rgb)),k=lin2oklab(toLin(key.rgb));float d=length((a-k)*vec3(.6,1.6,1.6));m=1.-smoothstep(tol,tol+softness+1e-4,d);}
  else{vec4 q=texture(tex,uv);m=channel==2?q.a:(channel==1?luma(q.rgb):(q.a<.999?q.a:luma(q.rgb)));}
  return vec4(m*(mtype==2?1.:c.a));}
/*! {"id":"gradient"} */
uniform vec4 colors[8]; uniform float stops[8]; uniform int n; uniform int gtype; uniform float angle; uniform vec2 center; uniform float radius;
vec4 effect(vec2 uv){vec2 p=uv-center;float t;float a=radians(angle);vec2 d=vec2(cos(a),sin(a));float asp=res.x/res.y;
  if(gtype==0)t=dot(uv-.5,d)/(abs(d.x)+abs(d.y))+.5;else if(gtype==1)t=length(p*vec2(asp,1.))/(radius*max(asp,1.));else t=fract((atan(p.y,p.x*asp)-a)/TAU);
  vec4 c=pre(colors[0]);vec3 la=lin2oklab(toLin(colors[0].rgb));float al=colors[0].a;
  for(int i=1;i<n;i++){float k=sat((t-stops[i-1])/max(stops[i]-stops[i-1],1e-5));la=mix(la,lin2oklab(toLin(colors[i].rgb)),k);al=mix(al,colors[i].a,k);}
  return pre(vec4(toSrgb(max(oklab2lin(la),0.)),al));}
/*! {"id":"flowwarp"} */
uniform sampler2D B; uniform sampler2D F01; uniform sampler2D F10; uniform float k;
vec4 effect(vec2 uv){ // both frames warped to time k along dense optical flow (flow in uv units)
  vec2 f0=texture(F01,uv).rg,f1=texture(F10,uv).rg;
  vec2 a=uv-f0*k,b=uv-f1*(1.-k);
  vec2 fa=texture(F01,a).rg,fb=texture(F10,b).rg;a=uv-fa*k;b=uv-fb*(1.-k);
  vec4 ca=texture(tex,a),cb=texture(B,b);
  float ea=length(fa+texture(F10,a+fa).rg),eb=length(fb+texture(F01,b+fb).rg);
  float wa=(1.-k)*exp(-ea*160.),wb=k*exp(-eb*160.);
  return (ca*(wa+1e-4)+cb*(wb+1e-4))/(wa+wb+2e-4);}
/*! {"id":"pack_nv12"} */
uniform vec2 outSize; uniform float dither;
vec3 at(vec2 px){vec4 c=texelFetch(tex,ivec2(clamp(px,vec2(0),outSize-1.)),0);return c.rgb;}
float Y(vec2 px){vec3 c=at(px);float d=(hash21(px+float(frame%64)*17.)-.5)*dither;return (16.+219.*luma(sat(c))+d)/255.;}
vec2 UV(vec2 cxy){vec3 c=sat((at(cxy*2.)+at(cxy*2.+vec2(1,0))+at(cxy*2.+vec2(0,1))+at(cxy*2.+vec2(1,1)))*.25);float y=luma(c);float d=(hash21(cxy+99.+float(frame%64)*13.)-.5)*dither;return (vec2(128.)+224.*vec2((c.b-y)/1.8556,(c.r-y)/1.5748)+d)/255.;}
vec4 effect(vec2 uv){vec2 p=floor(uv*res);float x=p.x*4.;
  if(p.y<outSize.y)return vec4(Y(vec2(x,p.y)),Y(vec2(x+1.,p.y)),Y(vec2(x+2.,p.y)),Y(vec2(x+3.,p.y)));
  float cy=p.y-outSize.y,cx=x*.5;vec2 a=UV(vec2(cx,cy)),b=UV(vec2(cx+1.,cy));return vec4(a,b);}
/*! {"id":"final"} */
uniform vec4 bg; uniform float dither; uniform int straight; uniform int hdr;
vec3 lin2pq(vec3 l){l=pow(max(l,0.)/10000.,vec3(.1593017578));return pow((.8359375+18.8515625*l)/(1.+18.6875*l),vec3(78.84375));}
vec3 lin2hlg(vec3 l){l/=1000.;float y=dot(l,vec3(.2627,.678,.0593));l*=pow(max(y,1e-6),1./1.2-1.);return mix(sqrt(3.*max(l,0.)),.17883277*log(max(12.*l-.28466892,1e-6))+.55991073,step(1./12.,l));}
const mat3 M709_2020=mat3(.6274,.0691,.0164,.3293,.9195,.0880,.0433,.0114,.8956);
vec4 effect(vec2 uv){vec4 c=texture(tex,uv);if(bg.a>0.){vec4 b=pre(bg);c=c+b*(1.-c.a);}
  if(straight==1)c=unpre(c);
  if(hdr>0){vec3 l=M709_2020*toLin(max(c.rgb,0.))*203.;c.rgb=hdr==1?lin2pq(l):lin2hlg(l);}
  if(dither>0.){vec3 h=hash33(vec3(uv*res,float(frame%64)));c.rgb+=(h-.5)*dither/255.;}
  return c;}
