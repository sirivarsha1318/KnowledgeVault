import unittest,tempfile,os
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import app
from retrieval import chunk,rank
class Tests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup)
        p=patch.dict(os.environ,{"VAULT_DB":d.name+"/test.db"});p.start();self.addCleanup(p.stop);self.c=TestClient(app)
    def add(self,name="notes.txt",text="PostgreSQL stores relational data.",semantic=False):
        return self.c.post("/api/documents",files={"file":(name,text.encode(),"text/plain")},data={"semantic":str(semantic).lower()})
    def test_upload(self):self.assertEqual(self.add().status_code,201);self.assertEqual(len(self.c.get("/api/documents").json()),1)
    def test_retrieve(self):
        self.add();r=self.c.post("/api/ask",json={"question":"PostgreSQL data"}).json();self.assertEqual(r["sources"][0]["document"],"notes.txt");self.assertFalse(r["generated"])
    def test_unknown(self):
        self.add();self.assertEqual(self.c.post("/api/ask",json={"question":"penguins"}).json()["sources"],[])
    def test_scope(self):
        self.add();i=self.add("other.txt","Redis stores queues.").json()["id"];self.assertEqual(self.c.post("/api/ask",json={"question":"PostgreSQL","document_id":i}).json()["sources"],[])
    def test_empty(self):self.assertEqual(self.add(text=" ").status_code,422)
    def test_type(self):self.assertEqual(self.add("a.exe").status_code,415)
    def test_invalid_pdf(self):self.assertEqual(self.add("a.pdf").status_code,422)
    def test_chunk(self):self.assertGreater(len(list(chunk("word "*500))),1)
    def test_semantic(self):
        with patch("model.embed",return_value=[[1.,0.]]):
            self.assertEqual(self.add(semantic=True).status_code,201)
            with patch("model.answer",return_value="Relational data [1]."):
                r=self.c.post("/api/ask",json={"question":"database","use_ai":True}).json();self.assertTrue(r["generated"]);self.assertEqual(r["mode"],"hybrid")
    def test_citation_fallback(self):
        self.add()
        with patch("model.answer",return_value="Wrong citation [99]"):
            self.assertFalse(self.c.post("/api/ask",json={"question":"PostgreSQL","use_ai":True}).json()["generated"])
    def test_home(self):self.assertEqual(self.c.get("/").status_code,200)
    def test_missing_model(self):
        with patch("model.embed",side_effect=RuntimeError):self.assertEqual(self.add(semantic=True).status_code,503)
    def test_structured_answer(self):
        import model,json
        with patch("model.call",return_value={"message":{"content":json.dumps({"answer":"Redis queues jobs.","citations":[1]})}}):
            self.assertEqual(model.answer("What does Redis do?",[{"text":"Redis queues jobs."}]),"Redis queues jobs. [1]")
    def test_structured_invalid(self):
        import model,json
        with patch("model.call",return_value={"message":{"content":json.dumps({"answer":"Test","citations":[99]})}}):
            with self.assertRaises(model.CitationError):model.answer("Question",[{"text":"Evidence"}])
    def test_certificate_ranking(self):
        rows=[{"id":1,"document":"demo.pdf","page":2,"text":"Certificate REF ABC123 https://example.com/reference/certificate","embedding":[1.,0.]},{"id":2,"document":"demo.pdf","page":1,"text":"The learner successfully completed the course Introduction to Data Engineering. Issued by Example Academy.","embedding":[.9,.1]}]
        self.assertEqual(rank("What certification was awarded?",rows,[1.,0.])[0]["id"],2)
