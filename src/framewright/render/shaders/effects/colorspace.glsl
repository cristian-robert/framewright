/*! {"id":"color_space_transform","name":"Colour Space Transform","category":"color","desc":"Converts the picture from one camera, display or working space to another: log to Rec.709, Rec.709 to log for a LUT that expects it, P3, Rec.2020, ACES, HDR","tags":"cst log slog3 vlog logc arri sony panasonic canon apple log aces acescct acescg p3 rec2020 rec709 gamma gamut convert input output transform colour management pq hlg hdr","params":{"from":{"type":"enum","options":["rec709","srgb","rec709_gamma22","rec709_gamma24","p3","adobe_rgb","rec2020","linear","acescg","acescct","slog3","slog3_sgamut3","vlog","logc3","logc4","clog3","applelog","flog2","dlog","pq","hlg"],"default":"slog3","desc":"What the numbers of the picture mean now. rec709 is what every clip has after import, with the sRGB curve; footage whose colour space is already set on the asset needs no conversion here"},"to":{"type":"enum","options":["rec709","srgb","rec709_gamma22","rec709_gamma24","p3","adobe_rgb","rec2020","linear","acescg","acescct","slog3","slog3_sgamut3","vlog","logc3","logc4","clog3","applelog","flog2","dlog","pq","hlg"],"default":"rec709","desc":"What they mean afterwards. The editor shows and exports numbers as rec709, so end a chain there"},"exposure":{"type":"float","default":0,"min":-8,"max":8,"desc":"Stops, in linear light between the two"},"highlights":{"type":"enum","options":["auto","roll_off","keep"],"default":"auto","desc":"auto rolls light above white off when log or HDR goes to a display space; keep leaves it above white"},"gamut":{"type":"enum","options":["fit","clip","keep"],"default":"fit","desc":"Colours the new space cannot hold: fit pulls them towards grey, clip cuts channels, keep leaves negative numbers for a way back"}},"presets":{"slog3_to_rec709":{"from":"slog3","to":"rec709"},"vlog_to_rec709":{"from":"vlog","to":"rec709"},"logc3_to_rec709":{"from":"logc3","to":"rec709"},"rec709_to_logc3":{"from":"rec709","to":"logc3"},"rec709_to_slog3":{"from":"rec709","to":"slog3"},"rec709_to_acescct":{"from":"rec709","to":"acescct"},"acescct_to_rec709":{"from":"acescct","to":"rec709"},"p3_to_rec709":{"from":"p3","to":"rec709"},"rec2020_to_rec709":{"from":"rec2020","to":"rec709"}}} */
// Numbers -> linear light in Rec.709 primaries (1 = diffuse white, 203 nits in HDR), and back. Curves are the published ones of each maker.
const mat3 P3_IN=mat3(1.2249402,-0.042057,-0.0196376,-0.2249402,1.042057,-0.078636,0.,0.,1.0982736);
const mat3 P3_OUT=mat3(0.822462,0.0331942,0.0170826,0.177538,0.9668058,0.0723974,0.,0.,0.9105199);
const mat3 ADOBE_IN=mat3(1.3983557,0.,0.,-0.3983557,1.,-0.042929,0.,0.,1.042929);
const mat3 ADOBE_OUT=mat3(0.7151256,0.,0.,0.2848744,1.,0.0411619,0.,0.,0.9588381);
const mat3 R2020_IN=mat3(1.660491,-0.1245505,-0.0181508,-0.5876411,1.1328999,-0.1005789,-0.0728499,-0.0083494,1.1187297);
const mat3 R2020_OUT=mat3(0.6274039,0.0690973,0.0163914,0.329283,0.9195404,0.0880133,0.0433131,0.0113623,0.8955953);
const mat3 AP1_IN=mat3(1.705051,-0.1302564,-0.0240034,-0.6217921,1.1408047,-0.128969,-0.0832589,-0.0105483,1.1529723);
const mat3 AP1_OUT=mat3(0.6130974,0.0701937,0.0206156,0.3395231,0.9163539,0.1095698,0.0473795,0.0134524,0.8698146);
const mat3 SG3C_IN=mat3(1.6269474,-0.1785155,-0.0444361,-0.5401385,1.4179409,-0.19592,-0.0868089,-0.2394254,1.2403561);
const mat3 SG3C_OUT=mat3(0.6456795,0.08753,0.0369574,0.2591145,0.7596996,0.1292809,0.095206,0.1527704,0.8337617);
const mat3 SG3_IN=mat3(1.8779151,-0.176807,-0.0262011,-0.7941688,1.3509996,-0.1484223,-0.0837464,-0.1741926,1.1746234);
const mat3 SG3_OUT=mat3(0.5660491,0.0769614,0.0223509,0.3427631,0.7990545,0.1086121,0.0911878,0.1239841,0.869037);
const mat3 VG_IN=mat3(1.8065759,-0.1700903,-0.0252058,-0.6956973,1.3059552,-0.1544683,-0.1108786,-0.1358649,1.1796741);
const mat3 VG_OUT=mat3(0.5851961,0.0785886,0.0227942,0.3226416,0.8196271,0.114217,0.0921622,0.1017843,0.8629887);
const mat3 AWG3_IN=mat3(1.6175234,-0.0705727,-0.0211017,-0.5372866,1.3346131,-0.2269539,-0.0802368,-0.2640403,1.2480556);
const mat3 AWG3_OUT=mat3(0.631321,0.0368199,0.0173697,0.2708007,0.793037,0.1487892,0.0978783,0.1701431,0.8338411);
const mat3 AWG4_IN=mat3(1.8931234,-0.2057004,-0.0127057,-0.7808815,1.3402575,-0.1521849,-0.1122419,-0.1345571,1.1648906);
const mat3 AWG4_OUT=mat3(0.5658365,0.0886256,0.01775,0.340331,0.8093468,0.1094476,0.0938325,0.1020275,0.8728023);
const mat3 CG_IN=mat3(1.9238613,-0.2043108,-0.023685,-0.7987607,1.4958985,-0.420127,-0.1251006,-0.2915877,1.443812);
const mat3 CG_OUT=mat3(0.5561575,0.0824133,0.0331045,0.3291746,0.7574698,0.225812,0.1146679,0.160117,0.7410836);
const mat3 DG_IN=mat3(1.6747231,-0.0980877,-0.0409671,-0.579789,1.3339837,-0.2429838,-0.0949341,-0.235896,1.2839509);
const mat3 DG_OUT=mat3(0.6162455,0.0504789,0.0292156,0.2856993,0.7989926,0.1603227,0.0980552,0.1505286,0.8104617);
vec3 L10(vec3 x){return log(max(x,1e-10))*.4342944819;} vec3 L2(vec3 x){return log(max(x,1e-10))*1.4426950409;} vec3 P10(vec3 x){return exp(x*2.302585093);}
vec3 sg(vec3 c,float g){return sign(c)*pow(abs(c),vec3(g));}
const float C4a=2231.8263090676883,C4b=.9071358748778103,C4c=.09286412512218964,C4s=.1135972086105891,C4t=-.01805699611991131;
vec3 csPq(vec3 e){e=pow(clamp(e,0.,1.),vec3(1./78.84375));return pow(max(e-.8359375,0.)/(18.8515625-18.6875*e),vec3(1./.1593017578))*10000./203.;}
vec3 csToPq(vec3 l){l=pow(max(l*203.,0.)/10000.,vec3(.1593017578));return pow((.8359375+18.8515625*l)/(1.+18.6875*l),vec3(78.84375));}
vec3 csHlg(vec3 e){vec3 s=mix(e*e/3.,(exp((e-.55991073)/.17883277)+.28466892)/12.,step(.5,e));float y=dot(s,vec3(.2627,.678,.0593));return s*pow(max(y,1e-6),.2)*1000./203.;}
vec3 csToHlg(vec3 l){l=max(l,0.)*.203;float y=dot(l,vec3(.2627,.678,.0593));l*=pow(max(y,1e-6),1./1.2-1.);return mix(sqrt(3.*l),.17883277*log(max(12.*l-.28466892,1e-6))+.55991073,step(1./12.,l));}
vec3 csIn(vec3 c,int s){
  if(s>7)c=min(c,4.); // powers of larger numbers would overflow
  if(s<=1)return toLin(c); if(s==2)return sg(c,2.2); if(s==3)return sg(c,2.4);
  if(s==4)return P3_IN*toLin(c); if(s==5)return ADOBE_IN*sg(c,2.19921875); if(s==6)return R2020_IN*toLin(c); if(s==7)return c; if(s==8)return AP1_IN*c;
  if(s==9)return AP1_IN*mix((c-.0729055341958355)/10.5402377416545,exp2(c*17.52-9.72),step(.155251141552511,c));
  if(s==10||s==11){vec3 l=mix((c*1023.-95.)*.01125/76.2102946929,P10((c*1023.-420.)/261.5)*.19-.01,step(171.2102946929/1023.,c));return s==10?SG3C_IN*l:SG3_IN*l;}
  if(s==12)return VG_IN*mix((c-.125)/5.6,P10((c-.598206)/.241514)-.00873,step(.181,c));
  if(s==13)return AWG3_IN*mix((c-.092809)/5.367655,(P10((c-.385537)/.24719)-.052272)/5.555556,step(.1496582,c));
  if(s==14)return AWG4_IN*mix(c*C4s+C4t,(exp2(14.*(c-C4c)/C4b+6.)-64.)/C4a,step(0.,c));
  if(s==15)return CG_IN*.9*mix(mix(-(P10((.12783901-c)/.36726845)-1.)/14.98325,(c-.12512219)/1.9754798,step(.097465473,c)),(P10((c-.12240537)/.36726845)-1.)/14.98325,step(.15277891,c));
  if(s==16)return R2020_IN*mix(sqrt(max(c,0.)/47.28711236)-.05641088,exp2((c-.69336945)/.08550479)-.00964052,step(.20856412,c));
  if(s==17)return R2020_IN*mix((c-.092864)/8.799461,(P10((c-.384316)/.245281)-.064829)/5.555556,step(.100686685370811,c));
  if(s==18)return DG_IN*mix((c-.0929)/6.025,(P10(3.89616*c-2.27752)-.0108)/.9892,step(.14,c));
  if(s==19)return R2020_IN*csPq(c); return R2020_IN*csHlg(c);}
vec3 csOut(vec3 l,int s){
  if(s<=1)return toSrgb(l); if(s==2)return sg(l,1./2.2); if(s==3)return sg(l,1./2.4);
  if(s==4)return toSrgb(P3_OUT*l); if(s==5)return sg(ADOBE_OUT*l,1./2.19921875); if(s==6)return toSrgb(R2020_OUT*l); if(s==7)return l; if(s==8)return AP1_OUT*l;
  if(s==9){l=AP1_OUT*l;return mix(10.5402377416545*l+.0729055341958355,(L2(l)+9.72)/17.52,step(.0078125,l));}
  if(s==10||s==11){l=s==10?SG3C_OUT*l:SG3_OUT*l;return mix((l*76.2102946929/.01125+95.)/1023.,(420.+L10((l+.01)/.19)*261.5)/1023.,step(.01125,l));}
  if(s==12){l=VG_OUT*l;return mix(5.6*l+.125,.241514*L10(l+.00873)+.598206,step(.01,l));}
  if(s==13){l=AWG3_OUT*l;return mix(5.367655*l+.092809,.24719*L10(5.555556*l+.052272)+.385537,step(.010591,l));}
  if(s==14){l=AWG4_OUT*l;return mix((l-C4t)/C4s,(L2(C4a*l+64.)-6.)/14.*C4b+C4c,step(C4t,l));}
  if(s==15){l=CG_OUT*l/.9;return mix(mix(-.36726845*L10(1.-14.98325*l)+.12783901,1.9754798*l+.12512219,step(-.014,l)),.36726845*L10(14.98325*l+1.)+.12240537,step(.014,l));}
  if(s==16){l=R2020_OUT*l;vec3 q=max(l+.05641088,0.);return mix(47.28711236*q*q,.08550479*L2(l+.00964052)+.69336945,step(.01,l));}
  if(s==17){l=R2020_OUT*l;return mix(8.799461*l+.092864,.245281*L10(5.555556*l+.064829)+.384316,step(.000889,l));}
  if(s==18){l=DG_OUT*l;return mix(6.025*l+.0929,.256663*L10(.9892*l+.0108)+.584555,step(.0078,l));}
  if(s==19)return csToPq(R2020_OUT*l); return csToHlg(R2020_OUT*l);}
vec3 csShoulder(vec3 c,float peak){ // the roll-off that footage gets on import: linear below the knee, smooth to 1 above
  float m=max(c.r,max(c.g,c.b)),k=.62;if(m<=k)return c;
  float o=k+(1.-k)*(1.-exp(-(m-k)/(1.-k)))/(1.-exp(-(peak-k)/(1.-k)));
  vec3 r=c*(o/m);return mix(r,vec3(max(r.r,max(r.g,r.b))),sat((m-1.)/peak)*.35);}
bool csDisplay(int s){return s<=6;} // spaces that end at white
vec3 csGamut(vec3 l,int s){return s==4?P3_OUT*l:s==5?ADOBE_OUT*l:s==6?R2020_OUT*l:l;}
vec3 csBack(vec3 l,int s){return s==4?P3_IN*l:s==5?ADOBE_IN*l:s==6?R2020_IN*l:l;}
vec3 grade(vec3 c,vec2 at){
  vec3 l=csIn(c,p_from)*exp2(p_exposure);
  if(csDisplay(p_to)){
    l=csGamut(l,p_to);
    if(p_gamut==0){float y=max(dot(l,vec3(.2126,.7152,.0722)),0.),m=min(l.r,min(l.g,l.b));if(m<0.)l=mix(vec3(y),l,y/(y-m+1e-6));}
    else if(p_gamut==1)l=max(l,0.);
    if(p_highlights==1||(p_highlights==0&&!csDisplay(p_from)&&p_from!=7))l=csShoulder(l,p_from>=19?4.9:6.);
    l=csBack(l,p_to);
  }
  return csOut(l,p_to);}
