import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from retrieval import rank
rows=[dict(id=i,document=n,page=1,text=t,embedding=None) for i,(n,t) in enumerate([("db","PostgreSQL stores durable transactional relational records."),("queue","Redis message broker queues jobs for Celery workers."),("review","AST detects static Python findings without code execution."),("rag","Document retrieval uses embeddings and citations.")],1)]
cases=[("PostgreSQL transactions",1),("Redis Celery workers",2),("Python AST",3),("document citations",4)]
start=time.perf_counter();matches=[rank(q,rows,k=1)[0]["id"]==expected for q,expected in cases]
print(json.dumps({"queries":len(cases),"top1_matches":sum(matches),"recall_at_1":sum(matches)/len(cases),"elapsed_ms":round((time.perf_counter()-start)*1000,3),"scope":"small synthetic keyword retrieval fixtures; not model quality"},indent=2))
