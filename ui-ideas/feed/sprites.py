"""Draws every Trenches pixel asset. Everything is painted in tone numbers, then colored by a palette."""
import numpy as np
from PIL import Image
# tones: 0 clear, 1 ink, 2 deep, 3 strong, 4 mid, 5 soft, 6 pale, 7 white
CALM=['','#0d1440','#1f2fa0','#3450ea','#6f8bff','#a9bcff','#dbe4ff','#ffffff']
SCAM=['','#3a0c05','#a3260c','#f2501d','#ff8a52','#ffb68d','#ffe2cf','#ffffff']
B4=np.array([[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]])/16
def rgba(a,pal):
    o=np.zeros(a.shape+(4,),np.uint8)
    for i in range(1,8):
        h=pal[i];o[a==i]=[int(h[1:3],16),int(h[3:5],16),int(h[5:7],16),255]
    return Image.fromarray(o)
class C:
    def __init__(s,w,h):s.w,s.h=w,h;s.a=np.zeros((h,w),np.uint8);s.y,s.x=np.mgrid[0:h,0:w]
    def put(s,m,c):s.a[m]=c;return m
    def el(s,cx,cy,rx,ry,c):return s.put(((s.x-cx)/rx)**2+((s.y-cy)/ry)**2<=1,c)
    def r(s,x,y,w,h,c):return s.put((s.x>=x)&(s.x<x+w)&(s.y>=y)&(s.y<y+h),c)
    def p(s,pts,c):
        m=np.zeros(s.a.shape,bool);n=len(pts);X,Y=s.x+.01,s.y+.01
        for i in range(n):
            (x0,y0),(x1,y1)=pts[i],pts[(i+1)%n]
            if y0!=y1:m^=((y0>Y)!=(y1>Y))&(X<(x1-x0)*(Y-y0)/(y1-y0)+x0)
        return s.put(m,c)
    def px(s,l,c):
        for x,y in l:
            if 0<=x<s.w and 0<=y<s.h:s.a[int(y),int(x)]=c
    def line(s,x0,y0,x1,y1,c,t=1):
        n=int(max(abs(x1-x0),abs(y1-y0)))+1
        for i in range(n+1):s.r(round(x0+(x1-x0)*i/n),round(y0+(y1-y0)*i/n),t,t,c)
    def grad(s,y0,y1,t0,t1,mask=None):
        """dithered vertical gradient"""
        v=np.clip((s.y-y0)/max(1,y1-y0),0,1)*(t1-t0)+t0;f=np.floor(v);g=(f+((v-f)>B4[s.y%4,s.x%4])).astype(np.uint8)
        m=(s.y>=y0)&(s.y<y1) if mask is None else mask;s.a[m]=g[m]
    def outline(s,c=1):
        o=s.a>0;p=np.pad(o,1);n=p[:-2,1:-1]|p[2:,1:-1]|p[1:-1,:-2]|p[1:-1,2:];s.a[n&~o]=c
    def art(s,x,y,rows,key):
        for j,r in enumerate(rows.strip().split()):
            for i,ch in enumerate(r):
                if ch!='.':s.px([(x+i,y+j)],key[ch])
# ---------- agents: 24 x 24, facing front, light from the top left ----------
NAMES=['Vix','Digby','Clover','Bramble','Pip','Marlow','Quill','Sorrel','Dot','Roly']
KIND=['fox','mole','rabbit','badger','mouse','meerkat','hedgehog','marmot','owl','armadillo']
def both(f):
    f(lambda x:x);f(lambda x:23-x)
def body(c,t,belly=None):
    c.el(11.5,26,9.5,6.5,t)
    if belly:c.el(11.5,27,5,6,belly)
def shade(c,tone,dark,cx,cy,rx,ry):
    """darken the lower right of an area painted in one tone"""
    c.put((c.a==tone)&(((c.x-cx)/rx)**2+((c.y-cy)/ry)**2>1)&(c.x+c.y>cx+cy),dark)
def agent(k,mood):
    c=C(24,24);eye=(7,12);mo=17;ring=None
    if k==0: # fox
        body(c,4,7)
        both(lambda m:c.p([(m(2),1),(m(9),7),(m(3),13)],4));both(lambda m:c.p([(m(4),4),(m(7),7),(m(4),10)],2))
        c.p([(1,10),(6,6),(17,6),(22,10),(20,16),(12,22),(11,22),(3,16)],4);shade(c,4,3,9,10,10,9)
        both(lambda m:c.p([(m(1.5),12),(m(8),15),(m(11.9),22),(m(3),17)],7));c.r(10,20,4,2,1);eye=(6,12);mo=18
    if k==1: # mole
        body(c,2);c.el(11.5,12,9,8.5,3);shade(c,3,2,9.5,10,9,8.5);c.px([(6,6),(7,5),(8,5),(5,8)],4)
        c.p([(5,14),(18,14),(15,21),(8,21)],6);c.r(9,13,6,4,5);c.r(10,12,4,4,7);c.r(10,12,4,1,6);c.px([(10,14),(13,14)],1);both(lambda m:c.px([(m(5),17),(m(4),18),(m(6),19)],1));both(lambda m:c.el(m(3),21,3,2.5,6));eye=(6,9);ring=6;mo=18
    if k==2: # rabbit
        body(c,6);both(lambda m:c.el(m(7),5,2.6,5.6,6));both(lambda m:c.el(m(7),5.5,1.1,4,4))
        c.el(11.5,14.5,8.5,6.8,6);shade(c,6,5,10,12.5,9,7);both(lambda m:c.el(m(7),17.5,2,1.2,4));c.r(11,15,2,1,3);eye=(6,12);mo=17
    if k==3: # badger
        body(c,2);both(lambda m:c.el(m(4),6,2.6,2.6,2));both(lambda m:c.px([(m(4),6),(m(4),5)],5));c.el(11.5,13,9.3,8.3,7);shade(c,7,6,10,11,9.5,8.5)
        both(lambda m:c.p([(m(5),4),(m(9.6),4),(m(9),16),(m(5),18),(m(3),13)],2));c.el(11.5,18,4,3,7);c.r(10,15,4,2,1);eye=(6,11);ring=7;mo=19
    if k==4: # mouse
        body(c,5);both(lambda m:c.el(m(4),7,4,4,5));both(lambda m:c.el(m(4),7,2.3,2.3,3));c.el(11.5,14,7.6,7,5);shade(c,5,4,10,12,8,7)
        c.el(11.5,17,4,3,7);c.r(11,15,2,1,1);both(lambda m:c.px([(m(3),17),(m(2),18),(m(2),16)],1));eye=(6,12);mo=18
    if k==5: # meerkat
        body(c,5,6);both(lambda m:c.el(m(3.5),10,2,2,2));c.el(11.5,12,8,9,6);shade(c,6,5,10,10,8.5,9.5);both(lambda m:c.el(m(7),11.5,3,3.2,2))
        c.el(11.5,17,3.4,3.2,7);c.r(10,15,4,2,1);both(lambda m:c.px([(m(9),4),(m(8),5)],4));eye=(6,11);ring=7;mo=19
    if k==6: # hedgehog
        c.el(11.5,12.5,10.6,10.4,2)
        for i in range(15):
            t=np.pi*(.86+i*.092);x,y=11.5+11*np.cos(t),13+11.4*np.sin(t);c.line(11.5+7*np.cos(t),13+7*np.sin(t),x,y,3 if i%2 else 2)
        for x,y in((7,4),(11,3),(15,4),(4,7),(18,7),(9,6),(14,6)):c.px([(x,y),(x+1,y+1)],4)
        c.p([(4,12),(8,9),(11.5,11),(15,9),(19,12),(19.5,18),(12,23),(4,18)],6);shade(c,6,5,9,14,9,7);c.r(10,16,4,2,1);eye=(6,12);mo=19
    if k==7: # marmot
        body(c,4,5);both(lambda m:c.el(m(5),5,2.3,2.3,4));both(lambda m:c.px([(m(5),5)],2));c.el(11.5,13,9.6,8.5,4);shade(c,4,3,9.5,11,10,8.5)
        both(lambda m:c.el(m(8),17,4,3,6));c.r(10,14,4,2,1);c.r(10,19,4,3,7);c.r(11,19,1,3,5);eye=(6,10);mo=18
    if k==8: # burrowing owl
        body(c,3);c.el(11.5,12,9.4,9.5,3);shade(c,3,2,9.5,10,9.5,9.5);both(lambda m:c.el(m(7),11,4.7,4.7,7));both(lambda m:c.line(m(3),5,m(10),7,1))
        c.p([(10,13),(14,13),(12,18)],5);c.px([(6,3),(9,2),(12,2),(15,3),(18,5)],6)
        for y in(19,21):c.px([(x,y) for x in range(6+(y//2)%2,18,3)],6)
        eye=(6,10);mo=19
    if k==9: # armadillo
        body(c,3);both(lambda m:c.el(m(6),4.5,2.2,4,5));both(lambda m:c.px([(m(6),4),(m(6),5),(m(6),3)],3))
        c.el(11.5,12.5,8.6,8,4);shade(c,4,3,10,10.5,9,8.5)
        for y in(6,9):c.put((c.a==4)&(c.y==y),2);c.put((c.a==3)&(c.y==y),2)
        c.p([(5,14),(18,14),(15.5,22),(8,22)],6);c.px([(10,19),(13,19)],1);eye=(6,12);ring=6;mo=20
    x,y=eye
    def E(m,i):
        l=min(m(x),m(x+2))
        if mood=='calm':
            if ring:c.r(l-1,y-1,4,4,ring)
            c.r(l,y,2,3,1);c.px([(l,y)],7)
        if mood=='saw':
            c.r(l-1,y-2,4,5,1);c.r(l-1,y-1,4,3,7);c.r(l-2+0,y-1,1,3,1);c.r(l+3,y-1,1,3,1);c.r(l+1,y-1,2,2,1)
        if mood=='shared':
            if ring:c.r(l-1,y-1,4,4,ring)
            c.px([(l-1,y+1),(l,y),(l+1,y),(l+2,y+1)],1)
        if mood=='clicked':
            c.r(l-1,y-1,5,5,7);c.px([(l-1,y-1),(l+3,y-1),(l-1,y+3),(l+3,y+3),(l,y),(l+2,y),(l+1,y+1),(l,y+2),(l+2,y+2)],1)
        if mood=='villain':
            c.r(l-1,y,4,3,7);c.r(l+(1 if i==0 else 0),y,2,3,1);b=[(l-2,y-2),(l-1,y-2),(l,y-1),(l+1,y-1),(l+2,y),(l+3,y)]
            c.px(b if i==0 else [(23-(a-l+x),q) for a,q in b],1)
    E(lambda v:v,0)
    E(lambda v:23-v,1)
    if mood=='shared':c.r(9,mo-1,6,4,1);c.r(10,mo+1,4,2,3)
    if mood=='clicked':c.px([(8,mo+1),(9,mo),(10,mo),(11,mo+1),(12,mo+1),(13,mo),(14,mo),(15,mo+1)],1)
    if mood=='villain':c.px([(6,mo-1),(7,mo),(8,mo+1),(9,mo+1),(14,mo+1),(15,mo+1),(16,mo),(17,mo-1)],1)
    if mood=='calm' and k not in(7,8,9):c.px([(10,mo+1),(13,mo+1),(11,mo+2),(12,mo+2)],1)
    c.outline();return c.a
MOODS=['calm','saw','shared','clicked','villain']

# ---------- post pictures: 144 x 60 ----------
W,H=144,60
def stars(c,seed,n,ymax,tone=6):
    g=np.random.default_rng(seed)
    for _ in range(n):c.px([(int(g.integers(0,c.w)),int(g.integers(0,ymax)))],tone)
def hill(c,base,amp,f,ph,tone):
    y=base+amp*np.sin(c.x/f+ph)+amp*.4*np.sin(c.x/(f*.37)+ph*2);return c.put(c.y>=np.round(y),tone)
def moon(c,x,y,r):
    c.el(x,y,r,r,7);c.el(x+r*.35,y+r*.3,r*.22,r*.2,6);c.el(x-r*.4,y-r*.1,r*.16,r*.16,6);c.px([(x-1,y+r*.55)],6)
def cloud(c,x,y,t):
    c.el(x,y,9,3,t);c.el(x-3,y-3,5,3.5,t);c.el(x+4,y-2,4,3,t);c.r(x-9,y+1,19,2,t)
def travel():
    c=C(W,H);c.grad(0,38,2,5.4);stars(c,4,26,18);moon(c,60,11,8);cloud(c,24,15,5);cloud(c,84,16,4)
    hill(c,31,4,13,1,4);hill(c,35,3,9,3,3);c.r(0,43,W,2,1);c.r(0,45,W,15,2)
    for x in range(0,W,12):
        c.r(x+1,45,3,15,1);c.p([(x+4,45),(x+13,45),(x+13,49),(x+8.5,47),(x+4,49)],1)
    for i,x in enumerate((8,40,72)):
        c.r(x,29,30,12,1);c.r(x+1,30,28,10,6 if i%2 else 7);c.r(x+1,37,28,3,3);c.r(x+30,38,3,1,1)
        for w in range(3):c.r(x+4+w*8,32,6,4,2);c.px([(x+4+w*8,32),(x+5+w*8,32)],5)
        for w in(5,21):c.el(x+w+1,41,2.4,2.4,1);c.px([(x+w+1,41)],5)
    c.r(104,27,12,14,1);c.r(105,28,10,12,3);c.r(107,30,6,5,7);c.r(115,33,16,8,1);c.r(116,34,14,6,4);c.r(125,28,4,6,1);c.r(124,27,6,2,1);c.p([(130,40),(136,43),(130,43)],1)
    for w in(107,113,120,127):c.el(w,41,2.4,2.4,1);c.px([(w,41)],6)
    for x,y,q in((123,23,3),(117,19,4),(108,17,5),(97,17,6)):c.el(x,y,q,q*.7,7);c.el(x+1,y+1,q*.7,q*.4,6)
    return c.a
def sports():
    c=C(W,H);c.grad(0,34,1,4.2);stars(c,8,22,16)
    for x in(16,127):
        c.p([(x-3,8),(x+3,8),(72+(x-72)*.1+30,44),(72+(x-72)*.1-30,44)],3)
    for x in(16,127):
        c.r(x-1,12,3,32,1);c.r(x-8,3,17,10,1)
        for a in range(4):
            for b in range(2):c.r(x-7+a*4,4+b*4,3,3,7)
    c.r(0,30,W,8,1)
    g=np.random.default_rng(2)
    for x in range(1,W,3):
        y=30+int(g.integers(0,2));c.r(x,y,2,2,int(g.choice([4,5,6])));c.r(x,y+3,2,2,int(g.choice([3,4,5])))
    c.r(0,38,W,22,4)
    for i in range(0,W+30,24):c.p([(i,38),(i+12,38),(i+4,60),(i-10,60)],5)
    c.r(0,38,W,1,1);c.r(48,24,48,1,1);c.r(47,23,50,2,7);c.r(47,23,2,22,7);c.r(95,23,2,22,7);c.r(46,23,1,23,1);c.r(97,23,1,23,1);c.r(49,25,1,20,1);c.r(94,25,1,20,1)
    for x in range(52,94,4):c.r(x,25,1,19,5)
    for y in range(28,44,4):c.r(50,y,44,1,5)
    c.el(72,51,6.2,6.2,1);c.el(72,51,5.2,5.2,7);c.p([(70,49),(74,49),(75,52),(72,54),(69,52)],1);c.px([(67,50),(77,50),(72,46),(69,55),(75,55)],1);c.put((c.a==7)&((c.x-70.5)**2+(c.y-49.5)**2>26)&(abs(c.x-72)<6)&(abs(c.y-51)<6),5)
    return c.a
def cooking():
    c=C(W,H);c.r(0,0,W,H,3)
    for y in range(0,44,7):
        c.r(0,y,W,1,2)
        for x in range((y//7%2)*7,W,14):c.r(x,y,1,7,2)
    c.r(8,18,46,2,1);c.r(92,18,46,2,1)
    for x,h,t in((11,9,6),(20,7,4),(29,10,5),(39,8,7),(95,8,5),(105,10,7),(116,7,4),(126,9,6)):
        c.r(x,18-h,8,h,1);c.r(x+1,18-h+2,6,h-2,t);c.r(x+1,18-h,6,1,2);c.r(x+2,18-h+3,1,h-4,7)
    c.r(0,44,W,2,1);c.r(0,46,W,14,6);c.r(0,46,W,2,7)
    c.r(44,42,56,3,1);c.r(46,41,52,1,5)
    for x in range(50,96,7):c.p([(x,41),(x+2,36),(x+4,41)],7);c.px([(x+2,39),(x+2,40)],5)
    c.r(50,21,44,18,1);c.r(51,22,42,16,4);c.r(51,22,42,3,5);c.r(86,25,7,13,3);c.r(54,26,2,9,7);c.r(45,25,5,3,1);c.r(94,25,5,3,1);c.r(48,19,48,3,1);c.r(49,20,46,1,6);c.r(69,15,6,4,1);c.r(70,16,4,2,7)
    for x,p in((58,0),(72,2),(85,4)):
        for y in range(14):c.r(x+round(2*np.sin(y/2.2+p)),y,2,1,7 if y>4 else 6)
    c.el(20,50,7,5,1);c.el(20,50,6,4,5);c.el(18,49,2,1.5,7);c.r(19,43,2,3,1);c.r(112,52,22,4,1);c.r(113,53,20,2,5);c.p([(116,52),(130,52),(127,46),(119,46)],1);c.p([(118,51),(128,51),(126,47),(120,47)],7)
    return c.a
def music():
    c=C(W,H);c.grad(0,60,1.6,3.6)
    for i in range(24):
        h=int(8+7*np.sin(i*.9)+6*np.sin(i*2.1+1)+5);c.r(i*6,H-h-6,4,h,3 if i%3 else 4)
    c.r(0,52,W,8,1);c.r(0,53,W,1,4);c.r(44,38,44,14,1);c.r(45,39,42,12,5);c.r(45,47,42,4,4);c.r(48,42,8,3,1);c.el(80,43,2.4,2.4,1);c.px([(80,42)],7);c.r(41,35,50,4,1);c.r(42,36,48,2,6);c.el(62,34,17,3.4,1);c.el(62,33,16,2.6,2);c.el(62,33,5,1,6)
    c.line(82,34,84,24,1,3);c.line(84,24,78,18,1,3)
    c.p([(78,22),(75,14),(94,1),(114,4),(117,22),(104,30),(88,26)],1);c.p([(79,20),(77,15),(94,3),(112,6),(115,21),(103,28),(89,24)],6);shade(c,6,5,88,8,18,13);[c.line(80,18,x,y,4) for x,y in((95,5),(104,6),(96,25),(105,26))];c.el(109,14,7.5,12.5,1);c.el(109,14,6,11,4);c.el(108,14,4,8.5,3);c.el(107,14,2.4,5.5,2);c.el(106.5,14,1.2,3,1)
    for x,y in((16,12),(30,24),(128,34),(14,34),(126,9)):
        c.el(x,y+9,3.4,2.6,1);c.el(x,y+9,2.4,1.6,7);c.r(x+2,y,2,9,1);c.r(x+2,y,1,8,7);c.r(x+3,y,5,2,1);c.r(x+3,y,4,1,7)
    return c.a
def science():
    c=C(W,H);c.grad(0,50,1,3.6);stars(c,11,70,44,6);stars(c,3,18,40,7)
    c.el(34,20,12,12,1);c.el(34,20,11,11,5);shade(c,5,4,31,17,11,11);
    for y in(14,20,21,26):c.put((c.y==y)&((c.x-34)**2+(c.y-20)**2<118),6)
    for t in np.linspace(0,2*np.pi,150):
        x,y=34+20*np.cos(t),20+4.6*np.sin(t)-.22*20*np.cos(t)
        if not(np.sin(t)<0 and (x-34)**2+(y-20)**2<140):c.px([(round(x),round(y))],7)
    c.el(72,9,3.5,3.5,6);c.px([(73,10),(74,10),(73,11)],4);c.line(120,4,108,11,7);c.line(119,4,111,8,6)
    hill(c,48,4,17,2.4,2);hill(c,53,3,22,.5,1)
    c.line(104,38,95,55,1,2);c.line(104,38,113,55,1,2);c.line(104,38,104,55,1,2)
    c.p([(87,40),(84,34),(121,14),(126,23)],1);c.p([(88,38),(86,35),(120,17),(124,23)],6);c.p([(88,38),(87,36.5),(122,20),(124,23)],4);c.p([(117,17),(121,14),(127,24),(122,26)],1);c.p([(119,18),(121,16.5),(125,23),(122.5,24)],3);c.el(104,36,3,3,1);c.px([(104,35)],7)
    a=C(24,24);a.a=agent(7,'calm');q=a.a[:,::1];m=q>0;s=c.a[30:54,60:84];s[m]=q[m];hill(c,54,2,30,1.5,1);return c.a
def gardening():
    c=C(W,H);c.grad(0,28,6.6,4.6);cloud(c,28,9,7);cloud(c,96,7,7);c.el(126,9,5,5,7)
    for x in range(-2,W,9):c.r(x,15,6,13,1);c.r(x+1,16,4,12,6);c.p([(x,16),(x+3,12),(x+6,16)],1);c.p([(x+1,16),(x+3,13.6),(x+5,16)],6)
    c.r(0,20,W,1,1);c.r(0,28,W,1,1);c.r(0,29,W,31,2);c.r(0,29,W,2,3)
    g=np.random.default_rng(5)
    for _ in range(46):
        x,y=int(g.integers(0,W)),int(g.integers(34,59));c.r(x,y,2,1,3)
    for i,x in enumerate((14,38,62,86)):
        for d in(-1,1):c.p([(x,29),(x+d*3,17+i%2*2),(x+d*7,19+i%2*2),(x+d*2,29)],1);c.p([(x+d*.6,28),(x+d*3.4,19+i%2*2),(x+d*5.6,20+i%2*2),(x+d*1.6,28)],3)
        c.r(x-1,17+i%2*2,2,12,1);c.r(x-1,19+i%2*2,1,9,4)
        if i%2:c.el(x,37,7,7,1);c.el(x,37,6,6,5);c.el(x-2,35,2.4,2.4,7);c.r(x-1,44,2,5,1)
        else:c.p([(x-6,30),(x+6,30),(x+1,53),(x-1,53)],1);c.p([(x-5,31),(x+5,31),(x+.5,50),(x-.5,50)],6);c.r(x-4,35,4,1,4);c.r(x,40,3,1,4);c.r(x-2,44,2,1,4)
    c.el(114,48,13,8,1);c.el(114,48,12,7,1);q=agent(1,'saw');m=q>0;s=c.a[34:58,102:126];s[m]=q[m];c.r(0,59,W,1,1);return c.a
def finance():
    c=C(W,H);c.r(0,0,W,H,2);g=np.random.default_rng(9)
    for _ in range(60):x,y=int(g.integers(0,W)),int(g.integers(0,46));c.r(x,y,3,1,3)
    c.el(72,28,50,26,1);c.el(72,29,48,24,3);c.put((c.a==3)&(c.y<14),2);c.r(0,48,W,12,1);c.r(0,49,W,1,4)
    c.r(83,16,30,33,1);c.r(85,18,26,27,5);c.r(85,18,26,2,7);c.r(107,20,4,25,4);c.r(88,22,18,19,1);c.r(89,23,16,17,6);c.el(97,31,5.4,5.4,1);c.el(97,31,4,4,7);c.r(96,26,2,11,1);c.r(92,30,11,2,1);c.r(86,45,5,4,1);c.r(105,45,5,4,1)
    for x,n in((32,5),(43,8),(54,4),(65,6)):
        for i in range(n):
            y=46-i*4;c.r(x,y-1,10,5,1);c.r(x+1,y,8,3,6 if i%2 else 7);c.r(x+7,y,2,3,4)
        c.el(x+4.5,45-n*4,5,2.2,1);c.el(x+4.5,45-n*4,4,1.2,7)
    c.r(71,0,1,7,1);c.p([(66,11),(77,11),(74,6),(69,6)],1);c.r(68,11,7,2,7);return c.a
def gift():
    c=C(W,H);c.r(0,0,W,H,3)
    an=np.arctan2(c.y-32,c.x-72);c.put(((an+np.pi)/(2*np.pi)*20).astype(int)%2==0,4);m=((c.x-72)**2+(c.y-32)**2);c.put((m<900)&(B4[c.y%4,c.x%4]>m/900*.9),5)
    c.r(52,30,40,24,1);c.r(53,31,38,22,7);c.r(83,31,8,22,6);c.r(49,22,46,10,1);c.r(50,23,44,8,7);c.r(86,23,8,8,6);c.r(67,23,10,30,1);c.r(68,23,8,30,3);c.r(68,23,3,30,4);c.r(50,31,44,1,1)
    for d in(-1,1):c.p([(72,22),(72+d*6,12),(72+d*16,12),(72+d*17,18),(72+d*9,23)],1);c.p([(72+d*2,21),(72+d*7,14),(72+d*14.5,14),(72+d*15,17.5),(72+d*9,21)],3);c.p([(72+d*5,20),(72+d*8.5,16),(72+d*12.5,16),(72+d*8,20)],2)
    c.el(72,20,4,4,1);c.el(72,20,2.8,2.8,4)
    c.r(100,0,1,16,7);c.el(100.5,18,3,3,1);c.el(100.5,18,1.2,1.2,5);[c.r(x,y,2,2,1) for x,y in [(100,y) for y in range(20,46)]+[(99,46),(98,47),(97,48),(95,49),(93,49),(91,49),(89,48),(88,47),(87,46),(86,44),(86,42),(86,40)]];c.p([(86,36),(86,43),(91,43)],1)
    for x,y in((24,14),(122,14),(34,44),(124,42),(14,32)):c.r(x-3,y,7,1,7);c.r(x,y-3,1,7,7);c.r(x-1,y-1,3,3,7)
    return c.a
SCENES=dict(travel=travel,sports=sports,cooking=cooking,music=music,science=science,gardening=gardening,finance=finance)
# ---------- the town: 180 x 156, a cut through the trenches ----------
TW,TH=180,166
ROOMS=[(3,56),(38,63),(73,54),(108,62),(143,56),(6,112),(41,119),(76,111),(110,120),(144,112)]
RW,RH=33,32
def town():
    c=C(TW,TH);c.grad(0,40,2,5.6);stars(c,21,40,24,7);moon(c,146,14,8);cloud(c,40,13,6);cloud(c,98,8,5)
    hill(c,33,3,15,.4,4);hill(c,38,2,21,2,3)
    # signpost, lamp, periscope, hatches
    top=44+np.round(1.4*np.sin(c.x/11)+.8*np.sin(c.x/4.3));c.put(c.y>=top,2);c.put((c.y>=top)&(c.y<top+3),3);c.put(c.y==top,1);g=np.random.default_rng(7)
    for x in range(1,TW,3):
        y=int(top[0,x]);c.r(x,y-int(g.integers(1,4)),1,3,1 if x%2 else 3)
    c.put((c.y>104+np.round(2*np.sin(c.x/19))),1)
    for _ in range(170):
        x,y=int(g.integers(0,TW)),int(g.integers(52,TH));t=c.a[y,x];c.r(x,y,int(g.integers(1,4)),1,3 if t==2 else 2)
    for x,y in((34,102),(104,103),(139,108),(70,150),(2,104)):c.el(x,y,3,2,1);c.el(x,y-.4,2,1.2,4)
    c.art(52,103,"##...## ####### ##...##",{'#':6});c.art(168,104,"###. #.## ###. .#..",{'#':5})
    def tun(pts):
        for t,k in((8,1),(6,3)):
            for (x0,y0),(x1,y1) in zip(pts,pts[1:]):c.line(x0-t//2,y0-t//2,x1-t//2,y1-t//2,k,t)
    ce=[(x+RW//2,y+RH-8) for x,y in ROOMS]
    for i in(0,1,2,3,5,6,7,8):tun([ce[i],ce[i+1]])
    for a,b in((0,5),(2,7),(4,9)):tun([ce[a],((ce[a][0]+ce[b][0])//2,(ce[a][1]+ce[b][1])//2),ce[b]])
    for i in(1,3):tun([(ce[i][0],44),ce[i]])
    for i,(x,y) in enumerate(ROOMS):
        m=lambda q:c.r(x+q,y+2+q,RW-2*q,RH-2-2*q,1 if q==0 else 5)|c.r(x+3+q,y+q,RW-6-2*q,RH-2*q,1 if q==0 else 5)
        m(0);m(1);c.put((c.x>x)&(c.x<x+RW-1)&(c.y>y+RH-5)&(c.y<y+RH-1),4);c.r(x+1,y+RH-5,RW-2,1,1)
        c.put((c.a==5)&(c.x>x)&(c.x<x+RW-1)&(c.y>y)&(c.y<y+RH-5)&(((c.x-x-6)/15)**2+((c.y-y-5)/13)**2<1),6)
        c.r(x+5,y+1,1,3,1);c.r(x+4,y+4,3,2,1);c.r(x+4,y+6,3,2,7);k=i%5;fx,fy=x+24,y+RH-5
        if k==0:c.r(fx,fy-9,7,9,1);c.r(fx+1,fy-8,5,3,7);c.r(fx+1,fy-4,5,3,7);c.r(fx+1,fy-8,1,3,3);c.r(fx+3,fy-8,1,3,4);c.r(fx+4,fy-4,1,3,3)
        if k==1:c.r(fx+1,fy-3,4,3,1);c.r(fx+2,fy-7,2,4,1);c.px([(fx,fy-8),(fx+1,fy-7),(fx+5,fy-9),(fx+4,fy-8),(fx+3,fy-10),(fx+3,fy-9)],3)
        if k==2:c.r(fx,fy-8,8,6,1);c.r(fx+1,fy-7,6,4,7);c.px([(fx+2,fy-6),(fx+3,fy-5),(fx+4,fy-6),(fx+5,fy-4)],3);c.r(fx+3,fy-2,2,2,1)
        if k==3:c.r(fx-1,y+7,8,7,1);c.r(fx,y+8,6,5,7);c.p([(fx,y+13),(fx+3,y+9),(fx+6,y+13)],4)
        if k==4:c.r(fx,fy-5,7,5,1);c.r(fx+1,fy-4,5,3,4);c.r(fx+1,fy-3,5,1,7)
    c.r(12,30,2,15,1);c.r(6,30,16,7,1);c.r(7,31,14,5,7);c.r(9,33,10,1,3)
    c.r(86,34,14,11,1);c.r(87,35,12,9,5);c.p([(83,35),(93,26),(103,35)],1);c.p([(86,34),(93,28),(100,34)],3);c.r(91,38,4,7,1);c.r(96,26,3,5,1);c.r(97,19,2,2,7);c.r(98,22,2,2,6)
    c.r(172,34,2,11,1);c.r(169,29,8,6,1);c.r(170,30,6,4,7);return c.a
def planks():
    c=C(72,20)
    for j in range(2):
        y=j*10;o=j*31;c.r(0,y,72,10,4);c.r(0,y,72,1,5);c.r(0,y+8,72,2,1)
        for x,l in((5,14),(26,9),(44,17),(64,6)):c.r((x+o)%72,y+3,l,1,3);c.r((x+o+8)%72,y+5,l//2,1,3)
        e=(20+o)%72;c.r(e,y,1,9,1);c.px([(e-3,y+2),(e-3,y+6),((e+4)%72,y+2),((e+4)%72,y+6)],1)
    return c.a
# ---------- icons: 12 x 12, one color ----------
ICONS=dict(
reply="............ .##########. ############ ############ ############ ############ ############ .##########. ..####...... ..###....... ..##........ ............",
repost="............ ..#......... .########... #########.## .########.## ..#......### ###......#.. ##.########. ##.######### ...########. .........#.. ............",
heart="............ ..##....##.. .####..####. ############ ############ ############ .##########. ..########.. ...######... ....####.... .....##..... ............",
seen="............ ............ ...######... .##########. ####....#### ###..##..### ###..##..### ####....#### .##########. ...######... ............ ............",
click="..#......... ..##........ ..###....... ..####...... ..#####..... ..######.... ..#######... ..########.. ..#####..... ..##.##..... ..#...##.... ......##....",
shield="............ .##########. .##########. .##.####.##. .###.##.###. .####..####. .####..####. .###.##.###. ..########.. ...######... ....####.... .....##.....",
play="............ ..##........ ..####...... ..######.... ..########.. ..#########. ..#########. ..########.. ..######.... ..####...... ..##........ ............",
pause="............ .####..####. .####..####. .####..####. .####..####. .####..####. .####..####. .####..####. .####..####. .####..####. .####..####. ............",
again="............ ...######.#. ..########.. .###...####. .##...#####. .##......... .##......... .##......##. .###....###. ..########.. ...######... ............",
close="............ .##......##. .###....###. ..###..###.. ...######... ....####.... ....####.... ...######... ..###..###.. .###....###. .##......##. ............",
feed="............ ###.######## ###.######## ###......... ............ ###.######## ###.######## ###......... ............ ###.######## ###.######## ###.........",
town="............ .....##..... ....####.... ...######... ..########.. .##########. ############ .####..####. .###....###. .###....###. .###....###. ............",
path="............ .####....... .####....... .####....... ..##........ ..########.. ..########.. ........##.. .......####. .......####. .......####. ............",
next="............ .##.....###. .####...###. .######.###. .##########. .##########. .##########. .######.###. .####...###. .##.....###. ............ ............")
# ---------- Digby the mascot: 64 x 64 layers that shift apart, so his head seems to turn ----------
MW=64
def mascot():
    L={};X=31.5;new=lambda:C(MW,MW);sym=lambda f:(f(lambda v:v),f(lambda v:63-v))
    c=new();c.el(X,50,14,12,3);shade(c,3,2,28,46,14,12);c.el(X,52,8.5,9,6);shade(c,6,5,29,49,9,10);sym(lambda m:c.el(m(23),60.5,6,2.6,6));c.outline();L['body']=c.a
    c=new();c.el(X,29,18,15.5,3);shade(c,3,2,27,25,18,16);c.px([(18,24),(17,25),(17,26),(16,27),(19,23)],4);c.outline();L['head']=c.a
    c=new();sym(lambda m:c.el(m(23),27,5,5.6,1));sym(lambda m:c.el(m(23),27,4,4.6,7));L['eyes']=c.a
    c=new();c.el(X,38,11.5,7,6);shade(c,6,5,28,35.5,12,7.5);c.outline();sym(lambda m:c.px([(m(23),38),(m(22),40),(m(25),40)],1));c.px([(28,42),(29,43),(30,43),(31,43),(32,43),(33,43),(34,43),(35,42)],1);L['muzzle']=c.a
    c=new();c.el(X,34,5.6,4.4,5);c.el(X-.5,33,4.4,3,7);c.outline();c.px([(29,35),(29,36),(34,35),(34,36)],1);L['nose']=c.a
    c=new();m=((c.x-X)/17.5)**2+((c.y-19)/13)**2<=1;c.put(m&(c.y<19),6);c.put(m&(c.y<19)&(c.x>39),5);c.r(29,6,6,13,7);c.r(11,18,42,3,7);c.r(11,20,42,1,5);c.outline()
    c.el(X,13,5,5,1);c.el(X,13,3.8,3.8,7);c.px([(30,12),(31,11)],5);L['helmet']=c.a
    def hand(c,x,y,up):
        c.el(x,y,5,4.6,6);c.outline()
        for d in(-3,0,3):c.r(round(x)+d,round(y)+(-7 if up else 4),1,3,1)
    def arm(p):
        c=new()
        for x0,x,y,up in p:
            a=new();a.line(x0,42,round(x),round(y),3,5);a.outline();hand(a,x+2,y+2,up);c.a[a.a>0]=a.a[a.a>0]
        return c
    L['arms-rest']=arm([(17,11,49,0),(42,48,49,0)]).a;L['arms-wave']=arm([(17,11,49,0),(42,53,27,1)]).a
    L['arms-digA']=arm([(17,8,36,1),(42,49,53,0)]).a;L['arms-digB']=arm([(17,10,53,0),(42,51,36,1)]).a
    for n,y in(('arms-hitA',25),('arms-hitB',37)):
        c=arm([(17,11,49,0),(42,52,y,1)]);h=new();h.r(53,y-14,3,17,5);h.r(47,y-19,15,7,7);h.r(47,y-14,15,2,5)
        h.outline();c.a[h.a>0]=h.a[h.a>0];L[n]=c.a
    return L
# ---------- landing page scenery ----------
def sky(w=480,h=230,g=200):
    """night above the trenches; the ground starts at row g"""
    c=C(w,h);c.grad(0,g,1,3.7);cloud(c,18,96,3);cloud(c,352,74,3);cloud(c,440,104,3)
    hill(c,162,10,40,.4,3);hill(c,178,7,31,2.2,2);hill(c,190,3,47,1,2)
    def house(x,y,s):
        c.r(x,y-13*s,18*s,13*s,1);c.r(x+1,y-13*s+1,18*s-2,13*s-1,4);c.p([(x-3,y-13*s),(x+9*s,y-13*s-10*s),(x+18*s+3,y-13*s)],1);c.p([(x,y-13*s-1),(x+9*s,y-13*s-10*s+2),(x+18*s,y-13*s-1)],3);c.r(x+3*s,y-8*s,4*s,4*s,1);c.r(x+3*s+1,y-8*s+1,4*s-2,4*s-2,7);c.r(x+11*s,y-9*s,5*s,9*s,1)
    for x,y in((92,192),(384,193)):house(x,y,1)
    for x,y in((40,196),(70,193),(132,195),(352,195),(420,196),(462,193)):
        c.r(x,y-9,2,10,1);c.p([(x-6,y-7),(x+1,y-24),(x+8,y-7)],1);c.p([(x-3,y-9),(x+1,y-19),(x+5,y-9)],2)
    top=g+np.round(1.6*np.sin(c.x/13)+np.sin(c.x/5));c.put(c.y>=top,2);c.put((c.y>=top)&(c.y<top+4),3);c.put(c.y==top,1);r=np.random.default_rng(4)
    for x in range(1,w,3):y=int(top[0,x]);n=int(r.integers(1,5));c.r(x,y-n,1,n,1 if x%2 else 3)
    return c.a
def ground(base,seed):
    """96 x 96 repeating earth"""
    c=C(96,96);c.r(0,0,96,96,base);r=np.random.default_rng(seed);k=3 if base==2 else 2
    for _ in range(26):c.r(int(r.integers(0,92)),int(r.integers(0,96)),int(r.integers(1,5)),1,k)
    for x,y in((18,22),(70,62)):c.el(x,y,4,2.6,1 if base==2 else 2);c.el(x,y-.5,2.6,1.4,4 if base==2 else 3)
    return c.a
