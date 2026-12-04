import os,io,json,sqlite3,re
from pathlib import Path
from contextlib import closing
from fastapi import FastAPI,HTTPException,UploadFile,File,Form
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from retrieval import chunk,rank
import model
from pypdf import PdfReader
ROOT=Path(__file__).parent
app=FastAPI(title="KnowledgeVault",version="1.0")
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")
def db():
    path=Path(os.getenv("VAULT_DB",str(ROOT/"data/vault.db")));path.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(path,timeout=15);c.row_factory=sqlite3.Row;c.execute("PRAGMA foreign_keys=ON")
    c.executescript("CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY AUTOINCREMENT,name TEXT NOT NULL);CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY,document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,page INTEGER,text TEXT,embedding TEXT);")
    return closing(c)
@app.get("/")
def home():return FileResponse(ROOT/"static/index.html")
@app.get("/api/status")
def status():return {"local_model_configured":model.configured()}
@app.get("/api/documents")
def docs():
    with db() as c:return [dict(r) for r in c.execute("SELECT d.id,d.name,count(c.id) chunks FROM documents d JOIN chunks c ON c.document_id=d.id GROUP BY d.id ORDER BY d.id DESC")]
@app.post("/api/documents",status_code=201)
def upload(file:UploadFile=File(...),semantic:bool=Form(False)):
    data=file.file.read(5_000_001)
    if len(data)>5_000_000:raise HTTPException(413,"File limited to 5 MB")
    name=Path(file.filename or "document").name[:150]
    try:
        if name.lower().endswith(".pdf"):
            reader=PdfReader(io.BytesIO(data))
            if reader.is_encrypted or len(reader.pages)>100:raise ValueError("Encrypted or over 100 pages")
            pages=[p.extract_text() or "" for p in reader.pages]
        elif name.lower().endswith((".txt",".md")):pages=[data.decode("utf-8")]
        else:raise HTTPException(415,"Upload PDF, TXT or Markdown")
    except HTTPException:raise
    except Exception:raise HTTPException(422,"Unable to read document")
    if sum(map(len,pages))>250000:raise HTTPException(413,"Extracted text too large")
    parts=[(i,t) for i,p in enumerate(pages,1) for t in chunk(p)]
    if not parts:raise HTTPException(422,"No extractable text; scanned PDFs need OCR first")
    if len(parts)>500:raise HTTPException(413,"Too many chunks")
    vectors=[None]*len(parts);mode="keyword"
    if semantic:
        try:
            vectors=[]
            for i in range(0,len(parts),16):vectors.extend(model.embed([t for _,t in parts[i:i+16]]))
            mode="semantic"
        except Exception:raise HTTPException(503,"Local embedding model unavailable; retry with semantic indexing off")
    with db() as c,c:
        if c.execute("SELECT count(*) FROM chunks").fetchone()[0]+len(parts)>3000:raise HTTPException(413,"Library chunk limit reached")
        i=c.execute("INSERT INTO documents(name) VALUES(?)",(name,)).lastrowid
        c.executemany("INSERT INTO chunks(document_id,page,text,embedding) VALUES(?,?,?,?)",[(i,p,t,json.dumps(v) if v else None) for (p,t),v in zip(parts,vectors)])
    return {"id":i,"name":name,"chunks":len(parts),"mode":mode}
class Question(BaseModel):
    question:str=Field(min_length=1,max_length=1000)
    document_id:int|None=None
    use_ai:bool=False
@app.post("/api/ask")
def ask(q:Question):
    with db() as c:
        sql="SELECT c.id,d.name document,c.page,c.text,c.embedding FROM chunks c JOIN documents d ON d.id=c.document_id"
        rows=[dict(r) for r in c.execute(sql+(" WHERE d.id=?" if q.document_id is not None else ""), (q.document_id,) if q.document_id is not None else ())]
    for r in rows:r["embedding"]=json.loads(r["embedding"]) if r["embedding"] else None
    vector=None;mode="keyword";warning=None
    if q.use_ai and any(r["embedding"] for r in rows):
        try:vector=model.embed([q.question])[0];mode="hybrid"
        except Exception:warning="Semantic retrieval unavailable; keyword retrieval used."
    sources=rank(q.question,rows,vector)
    if not sources:return {"answer":"No relevant evidence found in the selected library.","sources":[],"mode":mode,"generated":False,"warning":warning}
    text="Relevant excerpts:\n"+"\n".join(f"[{i}] {r['text']}" for i,r in enumerate(sources,1));generated=False
    if q.use_ai:
        try:
            candidate=model.answer(q.question,sources)
            refs=[int(i) for i in re.findall(r"\[(\d+)\]",candidate)]
            if not refs or any(i<1 or i>len(sources) for i in refs):raise model.CitationError("Invalid citations")
            text=candidate;generated=True
        except model.CitationError:warning="Model returned missing or invalid citations; showing retrieved excerpts instead."
        except Exception:warning="Local chat model unavailable or response failed; showing retrieved excerpts instead. Check Ollama and chat model."
    return {"answer":text,"sources":sources,"mode":mode,"generated":generated,"warning":warning}
