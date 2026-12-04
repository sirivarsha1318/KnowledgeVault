import re,math
from collections import Counter
STOP=set("the a an in on of for is are was were to and or what how which who does do with from by it this that at be".split())
def tokens(s):
    s=re.sub(r"https?://\S+"," ",s.lower())
    return [w for w in re.findall(r"\w+",s) if w not in STOP]
def query_terms(question):
    q=set(tokens(question))
    # Small, explicit domain synonym expansion; metadata alone must not dominate.
    if q & {"certificate","certification","credential","awarded"}:
        q.update({"certificate","certification","course","completed","awarded","credential","issued"})
    return q
def chunk(text,size=750,overlap=100):
    text=re.sub(r"\s+"," ",text).strip()
    start=0
    while start<len(text):
        end=min(start+size,len(text))
        if end<len(text):
            cut=text.rfind(" ",start+size//2,end)
            if cut>start: end=cut
        yield text[start:end]
        if end==len(text): break
        start=max(start+1,end-overlap)
def cosine(a,b):
    if not a or not b or len(a)!=len(b): return 0
    return sum(x*y for x,y in zip(a,b))/(math.sqrt(sum(x*x for x in a)*sum(y*y for y in b)) or 1)
def rank(question,rows,vector=None,k=5):
    q=query_terms(question); docs=[Counter(tokens(r["text"])) for r in rows]
    n=len(docs); avg=sum(sum(d.values()) for d in docs)/max(n,1) or 1
    df={w:sum(w in d for d in docs) for w in q}
    scores=[]
    for r,d in zip(rows,docs):
        lexical=sum(math.log(1+(n-df[w]+.5)/(df[w]+.5))*d[w]*2.2/(d[w]+1.2*(.25+.75*sum(d.values())/avg)) for w in q if d[w])
        semantic=cosine(vector,r.get("embedding")) if vector else 0
        score=lexical/(1+lexical)*.65+max(0,semantic)*.35 if vector else lexical
        if lexical>0 or semantic>.45: scores.append((score,r))
    return [dict(id=r["id"],document=r["document"],page=r["page"],text=r["text"],score=round(s,4)) for s,r in sorted(scores,key=lambda x:x[0],reverse=True)[:k]]
