"""Run locally with python -m uvicorn api:app. Load trusted exports only."""
import json
import math
import os
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException


def encode(fields, record):
    if set(record) != {field["name"] for field in fields}:
        raise ValueError("Provide exactly the input names listed at /schema.")
    vector = []
    for field in fields:
        v = record[field["name"]]
        if v is None or v == "":
            v = field["fill"]
        if "levels" in field:
            if str(v) not in field["levels"]:
                raise ValueError("Unknown category in " + field["name"])
            vector.extend(int(str(v) == level) for level in field["levels"])
        else:
            value = float(v)
            if not math.isfinite(value) or abs(value) > 1e12:
                raise ValueError("Invalid numeric input.")
            vector.append((value - field["centre"]) / field["scale"])
    return vector


def predict(model, vector, classification):
    def combine(values):
        if classification:
            return Counter(values).most_common(1)[0][0]
        return sum(values) / len(values)

    if "rows" in model:
        def distance(row):
            return sum((a-b)**2 for a,b in zip(row["x"], vector))
        neighbours = sorted(model["rows"], key=distance)[:7]
        return combine([row["y"] for row in neighbours])
    if "forest" in model:
        return combine([predict(t, vector, classification) for t in model["forest"]])
    while "left" in model:
        model = model["left" if vector[model["j"]] <= model["t"] else "right"]
    return model["value"]


def create_app(path):
    service = FastAPI(title="CORTEX · Local prediction API")
    artifact = json.loads(Path(path).read_text(encoding="utf8")) if Path(path).is_file() else None

    def current():
        if not artifact or "model" not in artifact:
            raise HTTPException(503, "Save cortex-model.json here and restart the server.")
        return artifact

    @service.get("/schema")
    def schema():
        a = current()
        return {"target": a["target"], "fields": a["fields"]}

    @service.post("/predict")
    def score(record: dict):
        a = current()
        try:
            vector = encode(a["fields"], record)
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"target": a["target"], "prediction": predict(a["model"], vector, a["cls"])}

    return service


app = create_app(os.getenv("CORTEX_MODEL", "cortex-model.json"))
