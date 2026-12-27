"""Draws the Trenches pixel typeface and writes it as TrueType, standard library only."""
import struct
U=100  # font units per pixel; 10 pixels per em, so use sizes that are multiples of 10px
G={}
def add(chars,rows):
    """rows: glyphs side by side separated by spaces, 9 rows (7 above the baseline, 2 below)."""
    cols=[r.split() for r in rows.strip().splitlines()]
    for i,c in enumerate(chars):
        g=[r[i] for r in cols]; assert len({len(x) for x in g})==1,(c,g)
        G[c]=g+['.'*len(g[0])]*(9-len(g))
add('ABCDEFGHI','''
.###. ####. .###. ####. #### #### .###. #...# ###
#...# #...# #...# #...# #... #... #...# #...# .#.
#...# #...# #.... #...# #... #... #.... #...# .#.
##### ####. #.... #...# ###. ###. #.### ##### .#.
#...# #...# #.... #...# #... #... #...# #...# .#.
#...# #...# #...# #...# #... #... #...# #...# .#.
#...# ####. .###. ####. #### #... .###. #...# ###''')
add('JKLMNOPQR','''
...# #...# #... #...# #...# .###. ####. .###. ####.
...# #..#. #... ##.## ##..# #...# #...# #...# #...#
...# #.#.. #... #.#.# #.#.# #...# #...# #...# #...#
...# ##... #... #.#.# #..## #...# ####. #...# ####.
...# #.#.. #... #...# #...# #...# #.... #.#.# #.#..
#..# #..#. #... #...# #...# #...# #.... #..#. #..#.
.##. #...# #### #...# #...# .###. #.... .##.# #...#''')
add('STUVWXYZ','''
.#### ##### #...# #...# #...# #...# #...# #####
#.... ..#.. #...# #...# #...# #...# #...# ....#
#.... ..#.. #...# #...# #...# .#.#. .#.#. ...#.
.###. ..#.. #...# #...# #.#.# ..#.. ..#.. ..#..
....# ..#.. #...# #...# #.#.# .#.#. ..#.. .#...
....# ..#.. #...# .#.#. ##.## #...# ..#.. #....
####. ..#.. .###. ..#.. #...# #...# ..#.. #####''')
add('abcdefghijklm','''
.... #... .... ...# .... .## .... #... # .# #... #. .....
.... #... .... ...# .... #.. .... #... . .. #... #. .....
.##. ###. .### .### .##. ### .### ###. # .# #..# #. ####.
...# #..# #... #..# #..# #.. #..# #..# # .# #.#. #. #.#.#
.### #..# #... #..# #### #.. #..# #..# # .# ##.. #. #.#.#
#..# #..# #... #..# #... #.. #..# #..# # .# #.#. #. #.#.#
.### ###. .### .### .### #.. .### #..# # .# #..# .# #.#.#
.... .... .... .... .... ... ...# .... . .# .... .. .....
.... .... .... .... .... ... .##. .... . #. .... .. .....''')
add('nopqrstuvwxyz','''
.... .... .... .... ... .... .#. .... ..... ..... ..... .... ....
.... .... .... .... ... .... .#. .... ..... ..... ..... .... ....
###. .##. ###. .### #.# .### ### #..# #...# #...# #...# #..# ####
#..# #..# #..# #..# ##. #... .#. #..# #...# #.#.# .#.#. #..# ..#.
#..# #..# #..# #..# #.. .##. .#. #..# #...# #.#.# ..#.. #..# .#..
#..# #..# #..# #..# #.. ...# .#. #..# .#.#. #.#.# .#.#. #..# #...
#..# .##. ###. .### #.. ###. .## .### ..#.. .#.#. #...# .### ####
.... .... #... ...# ... .... ... .... ..... ..... ..... ...# ....
.... .... #... ...# ... .... ... .... ..... ..... ..... .##. ....''')
add('0123456789','''
.##. .# .##. .##. #..# #### .##. #### .##. .##.
#..# ## #..# #..# #..# #... #..# ...# #..# #..#
#..# .# ...# ...# #..# ###. #... ...# #..# #..#
#..# .# ..#. .##. #### ...# ###. ..#. .##. .###
#..# .# .#.. ...# ...# ...# #..# ..#. #..# ...#
#..# .# #... #..# ...# #..# #..# .#.. #..# #..#
.##. .# #### .##. ...# .##. .##. .#.. .##. .##.''')
add(".,:;!?'’-/@()+%&#·_",'''
. .. . .. # .##. # # ... ..# .###. .# #. ... #..# .#... .#.#. . ....
. .. . .. # #..# # # ... ..# #...# #. .# ... ...# #.#.. .#.#. . ....
. .. # .# # ...# . . ... .#. #.### #. .# .#. ..#. .#... ##### . ....
. .. . .. # ..#. . . ### .#. #.#.# #. .# ### ..#. #.#.# .#.#. # ....
. .. . .. # .#.. . . ... .#. #.### #. .# .#. .#.. #..#. ##### . ....
. .# # .# . .... . . ... #.. #.... #. .# ... #... #..#. .#.#. . ....
# .# . .# # .#.. . . ... #.. .###. .# #. ... #..# .##.# .#.#. . ####
. #. . #. . .... . . ... ... ..... .. .. ... .... ..... ..... . ....
. .. . .. . .... . . ... ... ..... .. .. ... .... ..... ..... . ....''')
G[' ']=['...']*9
BOLD={'m':['........']*2+['#######.']+['##.##.##']*4+['........']*2,'w':['........']*2+['##.##.##']*4+['.######.']+['........']*2,
 'M':['##...##','###.###','#######','##.#.##','##...##','##...##','##...##','.......','.......'],'W':['##...##','##...##','##...##','##.#.##','#######','###.###','##...##','.......','.......'],
 'N':['##..##','###.##','###.##','######','##.###','##.###','##..##','......','......'],'x':['......']*2+['##..##','.####.','..##..','.####.','##..##']+['......']*2}
def bold(g):
    w=len(g[0]); return [''.join('#' if (x<w and r[x]=='#') or (x>0 and r[x-1]=='#') else '.' for x in range(w+1)) for r in g]
def rects(g):
    h,w=len(g),len(g[0]);o=set()
    for y in range(h):
        x=0
        while x<w:
            if g[y][x]=='#':
                x0=x
                while x<w and g[y][x]=='#':x+=1
                o.add((x0,y,x,y+1))
            x+=1
    for x in range(w):
        y=0
        while y<h:
            if g[y][x]=='#':
                y0=y
                while y<h and g[y][x]=='#':y+=1
                if y-y0>1:o.add((x,y0,x+1,y))
            y+=1
    return sorted(o)
def build(path,weight):
    b=weight>=700; names=['.notdef']+sorted(G,key=ord); gl=[];adv=[]
    for n in names:
        g=['####','#..#','#..#','#..#','#..#','#..#','####','....','....'] if n=='.notdef' else G[n]
        if b and n not in(' ','.notdef'):g=BOLD.get(n) or bold(g)
        rs=rects(g);adv.append((len(g[0])+1)*U)
        if not rs: gl.append((b'',0,(0,0,0,0),0,0));continue
        pts=[]
        for x0,y0,x1,y1 in rs:
            t,d=(7-y0)*U,(7-y1)*U; pts+=[(x0*U,d),(x0*U,t),(x1*U,t),(x1*U,d)]
        xs=[p[0] for p in pts];ys=[p[1] for p in pts];bb=(min(xs),min(ys),max(xs),max(ys))
        s=struct.pack('>hhhhh',len(rs),*bb)+b''.join(struct.pack('>H',4*i+3) for i in range(len(rs)))+struct.pack('>H',0)
        s+=bytes([1|(0x40 if i==0 else 0) for i in range(len(pts))])
        px=py=0;dx=b'';dy=b''
        for x,y in pts: dx+=struct.pack('>h',x-px);dy+=struct.pack('>h',y-py);px,py=x,y
        s+=dx+dy; s+=b'\0'*(-len(s)%4); gl.append((s,bb[0],bb,len(pts),len(rs)))
    n=len(names);loca=[0]
    for g in gl:loca.append(loca[-1]+len(g[0]))
    full=[g for g in gl if g[0]];bb=(min(g[2][0] for g in full),min(g[2][1] for g in full),max(g[2][2] for g in full),max(g[2][3] for g in full))
    codes=[ord(c) for c in names[1:]];segs=[]
    for i,c in enumerate(codes):
        if segs and segs[-1][1]==c-1:segs[-1][1]=c
        else:segs.append([c,c,i+1-c])
    segs.append([0xffff,0xffff,1]);k=len(segs);e=0
    while 2**(e+1)<=k:e+=1
    sub=struct.pack('>HHHH',k*2,2*2**e,e,2*k-2*2**e)+b''.join(struct.pack('>H',s[1]) for s in segs)+b'\0\0'+b''.join(struct.pack('>H',s[0]) for s in segs)+b''.join(struct.pack('>H',s[2]&0xffff) for s in segs)+b'\0\0'*k
    cmap=struct.pack('>HHHHI',0,1,3,1,12)+struct.pack('>HHH',4,len(sub)+6,0)+sub
    fam,sty='Trenches Pixel','Bold' if b else 'Regular'
    rec=[(1,fam),(2,sty),(3,f'{fam} {sty} 1.0'),(4,f'{fam} {sty}'),(5,'Version 1.000'),(6,f'TrenchesPixel-{sty}')];st=b'';nr=b''
    for i,v in rec:
        v=v.encode('utf-16-be');nr+=struct.pack('>HHHHHH',3,1,0x409,i,len(v),len(st));st+=v
    name=struct.pack('>HHH',0,len(rec),6+12*len(rec))+nr+st
    avg=sum(adv)//n
    os2=struct.pack('>HhHHHhhhhhhhhhhh',4,avg,weight,5,0,500,500,0,100,500,500,0,350,50,300,0)+bytes(10)+struct.pack('>IIII',1,0,0,0)+b'TRCH'+struct.pack('>HHHhhhHH',0x20 if b else 0x40,min(codes),max(codes),800,-200,100,800,200)+struct.pack('>II',1,0)+struct.pack('>hhHHH',500,700,0,32,1)
    t={b'OS/2':os2,b'cmap':cmap,b'glyf':b''.join(g[0] for g in gl),b'head':struct.pack('>IIIIHHqqhhhhHHhhh',0x10000,0x10000,0,0x5F0F3CF5,3,1000,0,0,*bb,1 if b else 0,10,2,1,0),
     b'hhea':struct.pack('>IhhhHhhhhhhhhhhhH',0x10000,800,-200,100,max(adv),min(g[1] for g in full),min(a-g[2][2] for a,g in zip(adv,gl) if g[0]),bb[2],1,0,0,0,0,0,0,0,n),
     b'hmtx':b''.join(struct.pack('>Hh',a,g[1]) for a,g in zip(adv,gl)),b'loca':b''.join(struct.pack('>I',x) for x in loca),
     b'maxp':struct.pack('>IHHHHHHHHHHHHHH',0x10000,n,max(g[3] for g in gl),max(g[4] for g in gl),0,0,1,0,0,0,0,0,0,0,0),b'name':name,b'post':struct.pack('>IIhhIIIII',0x30000,0,-150,50,0,0,0,0,0)}
    ck=lambda d:sum(struct.unpack('>%dI'%(len(d+b'\0'*(-len(d)%4))//4),d+b'\0'*(-len(d)%4)))&0xffffffff
    m=len(t);e=3 if m<16 else 4;hd=struct.pack('>IHHHH',0x10000,m,16*2**e,e,16*m-16*2**e);off=12+16*m;body=b''
    for tag in sorted(t):
        d=t[tag];hd+=tag+struct.pack('>III',ck(d),off+len(body),len(d));body+=d+b'\0'*(-len(d)%4)
    f=bytearray(hd+body);i=f.index(b'head',12);ho=struct.unpack('>I',f[i+8:i+12])[0]
    f[ho+8:ho+12]=struct.pack('>I',(0xB1B0AFBA-ck(bytes(f)))&0xffffffff);open(path,'wb').write(f)
