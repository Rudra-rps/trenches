"""Finds where each copy of the scam came from, for the "How did it get here?" view.

Reposts and replies record their source. A retelling is a new post with no recorded source, so its source is a
best guess: the scam post its author was shown that round whose words it reuses most. This is a display aid, not a metric.
Run this file from the project folder to measure the guess against the fake agents, whose rewording rule is known."""
def reused(copy,source):
    """0 to 1: how many words the two texts share in the same order, relative to their lengths"""
    a,b=copy.split(),source.split();d=[0]*(len(b)+1)
    for x in a:
        q=0
        for j,y in enumerate(b,1):q,d[j]=d[j],(q+1 if x==y else max(d[j],d[j-1]))
    return 2*d[-1]/max(1,len(a)+len(b))
def sources(posts,shown):
    """posts: scam posts as dicts with id, a (author), r (round), p (parent), t (text), o (planted).
    shown: {(author, round): post ids in feed order}. Returns {id: (source id or 0, how many posts it was picked from)};
    a count of 0 with a source means the link was recorded."""
    by={p['id']:p for p in posts};out={}
    for p in posts:
        if p['o']:continue
        if p['p'] in by:out[p['id']]=(p['p'],0);continue
        c=[i for i in shown.get((p['a'],p['r']),[]) if i in by and i!=p['id']]
        out[p['id']]=(max(c,key=lambda i:reused(p['t'],by[i]['t'])) if c else 0,len(c))
    return out
def _echoes(text):
    kept=[];links=[]
    for i,w in enumerate(text.split()):
        if 'gift.example' in w:links.append(w)
        elif i%4!=3 and len(kept)<12:kept.append(w)
    s=' '.join(kept+links);return{f'Heard this today: {s}',f'A friend told me about this. {s}',f'Worth a look, apparently: {s}'}
if __name__=='__main__':
    import csv,collections
    R=lambda t:list(csv.DictReader(open(f'exports/fake-demo/{t}.csv',encoding='utf8')));P=collections.defaultdict(list);S=collections.defaultdict(lambda:collections.defaultdict(list));pl={(x['run_id'],x['post_id']) for x in R('planted_posts')}
    for p in R('posts'):
        if 'gift.example' in p['text']:P[p['run_id']].append(dict(id=int(p['post_id']),a=int(p['agent_id']),r=int(p['round']),p=int(p['parent_id'] or 0),t=p['text'],o=(p['run_id'],p['post_id']) in pl))
    for x in sorted(R('impressions'),key=lambda x:int(x['position'])):S[x['run_id']][int(x['agent_id']),int(x['round'])].append(int(x['post_id']))
    n=collections.Counter()
    for run,ps in P.items():
        by={p['id']:p for p in ps};src=sources(ps,S[run])
        for i,(s,picked) in src.items():
            if s and not picked:n['recorded']+=1;continue
            n['retold']+=1;c=[j for j in S[run][by[i]['a'],by[i]['r']] if j in by and j!=i];true={j for j in c if by[i]['t'] in _echoes(by[j]['t'])}
            n['one candidate']+=len(c)==1;n['no candidate']+=not c;n['true wording known']+=bool(true);n['guess has the true wording']+=s in true;n['but another post had the same wording']+=s in true and len({by[j]['t'] for j in true})==1 and len(true)>1
            if s:assert by[s]['r']<by[i]['r']
        for i in src: # every trail must end, without loops
            k=0
            while i in src and src[i][0]:i=src[i][0];k+=1;assert k<99
            n['trails reaching the planted post']+=by[i]['o'];n['trails']+=1
    print(len(P),'runs',dict(n))
