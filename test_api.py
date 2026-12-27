import json
import subprocess
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from fastapi.testclient import TestClient
from api import create_app


class Parity(unittest.TestCase):
    def check(self, name):
        js = """
        const {parseCSV,train,encode,infer}=require('./docs/core');
        const ds=parseCSV(require('fs').readFileSync('docs/'+process.argv[1]+'.csv','utf8'));
        const a=train({...ds,cls:process.argv[1]==='shipments',chosen:[0,1,2,3,4],target:5});
        const tests=ds.rows.slice(0,60).map(row=>[
          Object.fromEntries(a.fields.map(f=>[f.name,row[f.j]])),
          infer(a.model,encode(a.fields,row),a.cls)]);
        console.log(JSON.stringify({a,tests}));
        """
        fixture = json.loads(subprocess.check_output(["node", "-e", js, name]))
        with TemporaryDirectory() as temp:
            path = Path(temp, "artifact.json")
            path.write_text(json.dumps(fixture["a"]))
            with TestClient(create_app(path)) as client:
                self.assertEqual(client.get("/schema").status_code, 200)
                self.assertEqual(client.post("/predict", json={}).status_code, 422)
                for record, expected in fixture["tests"]:
                    prediction = client.post("/predict", json=record).json()["prediction"]
                    self.assertAlmostEqual(expected, prediction)

    def test_forest(self):
        self.check("shipments")

    def test_neighbours(self):
        self.check("sales")
