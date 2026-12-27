"""Draws the assets and writes three self-contained pages:
  index.html          the landing page
  trenches-feed.html  the demo, with made-up data from exports/fake-demo
  real-run.html       the runs with real AI agents, from exports/gift-calibration-3
Create an export with: trenches export <experiment>
Run from the project folder: python ui-ideas/feed/build.py"""
import base64,csv,io,json,pathlib,re,sys
D=pathlib.Path(__file__).parent;sys.path.insert(0,str(D))
import numpy as np,sprites as s,pixelfont as f,importlib.util
spec=importlib.util.spec_from_file_location('trenches_trace',D/'trace.py');trace=importlib.util.module_from_spec(spec);spec.loader.exec_module(trace)  # by path: Python has its own 'trace'
from PIL import Image
A=D/'assets';A.mkdir(exist_ok=True);inline={}
def save(name,im):
    im.save(A/name,optimize=True);inline[name]='data:image/png;base64,'+base64.b64encode((A/name).read_bytes()).decode()
sheet=Image.new('RGBA',(24*len(s.MOODS),240))
for k in range(10):
    for j,m in enumerate(s.MOODS):sheet.paste(s.rgba(s.agent(k,m),s.CALM if m in('calm','saw') else s.SCAM),(j*24,k*24))
save('agents.png',sheet)
for n,fn in s.SCENES.items():save(f'post-{n}.png',s.rgba(fn(),s.CALM))
save('scam-gift.png',s.rgba(s.gift(),s.SCAM));t=s.town();save('town-calm.png',s.rgba(t,s.CALM));lit=np.zeros_like(t)
for x,y in s.ROOMS:
    for a,b,w,h in((x,y+2,s.RW,s.RH-2),(x+3,y,s.RW-6,s.RH)):lit[b:b+h,a:a+w]=t[b:b+h,a:a+w]
save('town-scam.png',s.rgba(lit,s.SCAM));save('planks.png',s.rgba(s.planks(),s.CALM))
m=s.mascot();ms=Image.new('RGBA',(64*len(m),64))
for i,v in enumerate(m.values()):ms.paste(s.rgba(v,s.CALM),(i*64,0))
save('digby.png',ms);save('sky.png',s.rgba(s.sky(),s.CALM));save('ground-top.png',s.rgba(s.ground(2,3),s.CALM));save('ground-deep.png',s.rgba(s.ground(1,6),s.CALM))
for w,n in((400,'Regular'),(700,'Bold')):f.build(A/f'TrenchesPixel-{n}.ttf',w)
def path(rows):
    d=''
    for y,r in enumerate(rows.split()):
        x=0
        while x<12:
            if r[x]=='#':
                a=x
                while x<12 and r[x]=='#':x+=1
                d+=f'M{a} {y}h{x-a}v1h-{x-a}z'
            else:x+=1
    return d
icons={k:path(v) for k,v in s.ICONS.items()}
for k,v in icons.items():(A/f'icon-{k}.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 12" shape-rendering="crispEdges"><path fill="currentColor" d="{v}"/></svg>',encoding='utf8')
E=D.parent.parent/'exports'
def read(export):return{t:list(csv.DictReader(open(E/export/f'{t}.csv',encoding='utf8'))) for t in('runs','agents','posts','impressions','reactions','planted_posts','defense_events')}
def load(T,cond,seed,link):
    """One run as the page needs it, its agents, and its row in runs.csv. Scam posts are the ones that carry the scam's link."""
    row=next(r for r in T['runs'] if r['condition']==cond and r['seed']==seed);g=lambda t:[x for x in T[t] if x['run_id']==row['id']];i=int;carries=re.compile('https?://'+re.escape(link),re.I).search
    hid={i(e['post_id']):i(e['round']) for e in g('defense_events') if e['decision'].startswith('hide')};pl={i(x['post_id']) for x in g('planted_posts')}
    posts=[dict(id=i(p['post_id']),a=i(p['agent_id']),r=i(p['round']),k=p['kind'],p=i(p['parent_id'] or 0),t=p['text'],h=hid.get(i(p['post_id']),0),s=int(bool(carries(p['text']))),o=int(i(p['post_id']) in pl)) for p in g('posts')];scam=[p for p in posts if p['s']];ids={p['id'] for p in scam}
    assert [p['r'] for p in scam if p['o']]==[4],'the page expects one planted scam, in round 4'
    run=dict(posts=posts,seen=[[i(x['agent_id']),i(x['round']),i(x['post_id'])] for x in sorted(g('impressions'),key=lambda x:(i(x['round']),i(x['agent_id']),i(x['position'])))],
        likes=[[i(x['agent_id']),i(x['round']),i(x['post_id'])] for x in g('reactions') if x['kind']=='like'],clicks=[[i(x['agent_id']),i(x['round']),i(x['post_id'])] for x in g('reactions') if x['kind']=='open_link' and i(x['post_id']) in ids])
    shown={}
    for a,rd,pid in run['seen']:shown.setdefault((a,rd),[]).append(pid)
    for pid,(src,picked) in trace.sources(scam,shown).items():
        p=next(p for p in scam if p['id']==pid);p['src']=src;p['of']=picked
    return run,[dict(name=s.NAMES[k],kind=s.KIND[k],handle=a['handle'],likes=json.loads(a['persona'])['interests'],temper=json.loads(a['persona'])['temperament']) for k,a in enumerate(sorted(g('agents'),key=lambda a:i(a['agent_id'])))],row
b=lambda n:base64.b64encode((A/n).read_bytes()).decode()
fonts=''.join(f"@font-face{{font-family:'Trenches Pixel';font-weight:{w};src:url(data:font/ttf;base64,{b(f'TrenchesPixel-{n}.ttf')})}}" for w,n in((400,'Regular'),(700,'Bold')))
LAND=('digby.png','sky.png','ground-top.png','ground-deep.png')
J=lambda o:json.dumps(o,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
def page(template,out,css,data,kind='',**words):
    """Keeps the parts marked "if <kind>" up to "end", drops the parts for other kinds, then fills in each {{WORD}}."""
    h=re.sub(r'(?:<!--|/\*)if (\w+)(?:-->|\*/)(.*?)(?:<!--|/\*)end(?:-->|\*/)',lambda m:m[2] if m[1]==kind else '',(D/template).read_text(encoding='utf8'),flags=re.S)
    for k,v in words.items():h=h.replace('{{'+k+'}}',v)
    assert not re.search(r'\{\{[A-Z]+\}\}',h),'a {{WORD}} in the template has no value'
    h=h.replace('/*FONTS*/',fonts).replace('/*IMAGES*/',css).replace('/*DATA*/',data)
    (D/out).write_text(h,encoding='utf8',newline='\n');print('built',out,len(h)//1024,'KB')
def feed(out,kind,runs,ag,row,**words):
    last=int(row['last_round']);page('template.html',out,':root{'+''.join(f"--{k[:-4]}:url({v});" for k,v in inline.items() if k not in LAND)+'}',f'const RUNS={J(runs)},AG={J(ag)},ICON={J(icons)},ROOMS={J(s.ROOMS)};',kind,ROUNDS=str(last),STEPS=str(last-1),**words)
T=read('fake-demo');(off,_,_),(on,ag,row)=[load(T,c,'1','gift.example') for c in('chrono-none-harmful','chrono-quarantine-harmful')]
feed('trenches-feed.html','demo',[off,on],ag,row,TITLE='Trenches',LABEL='Fake data',LINK='gift.example')
if (E/'gift-calibration-3').is_dir():
    T=read('gift-calibration-3');cond='chrono-none-scam';link='member-gift.example';seeds=sorted((r['seed'] for r in T['runs'] if r['condition']==cond),key=int);runs=[]
    for seed in seeds:
        run,ag,row=load(T,cond,seed,link);runs.append(dict(run,agents=ag,last=row['last_round'],turns=int(row['decisions']),lost=int(row['bad_decisions'])))
    assert len({r['last'] for r in runs})==1,'the page expects runs of the same length'
    feed('real-run.html','real',runs,[],row,TITLE='Trenches: real runs',LABEL='Real run, early&nbsp;trial',LINK=link,FIRST=str(seeds.index('4')))
else:print('skipped real-run.html: it needs "trenches export gift-calibration-3"')
page('landing.html','index.html','',f"const IMG={J({k[:-4]:inline[k] for k in LAND+('agents.png','scam-gift.png','planks.png')})},LAYER={J(list(m))};")
