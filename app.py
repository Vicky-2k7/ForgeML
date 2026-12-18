import csv, hashlib, io, json, os, pickle, sqlite3, time
from contextlib import closing
from pathlib import Path
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

app = FastAPI(title="Forge ML")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)
path = os.getenv("FORGE_DB", "forge.db")


def db():
    return sqlite3.connect(path, timeout=20)


def check(ok, msg, status=422):
    if not ok:
        raise HTTPException(status, msg)


@app.middleware("http")
async def local(request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if (
            origin and origin != str(request.base_url).rstrip("/")
        ) or request.headers.get("content-type", "").split(";")[
            0
        ] != "application/json":
            return JSONResponse({"detail": "Use same-origin JSON"}, 403)
        if int(request.headers.get("content-length") or 0) > 3000000:
            return JSONResponse({"detail": "Maximum request is 3 MB"}, 413)
    return await call_next(request)


def data(p):
    if "csv" not in p:
        w = load_wine()
        return (
            w.feature_names,
            w.data,
            w.target.astype(str),
            "Wine cultivars",
            "cultivar",
        )
    try:
        rows = list(csv.reader(io.StringIO(p["csv"].lstrip("\ufeff")), strict=True))
        check(41 <= len(rows) <= 20001, "Use 40–20,000 records plus a header.")
        head = [i.strip() for i in rows[0]]
        check(
            2 <= len(head) <= 51
            and len(set(head)) == len(head)
            and all(0 < len(i) <= 60 for i in head),
            "Use unique headers and 1–50 features.",
        )
        k = head.index(p["target"].strip())
        check(all(len(r) == len(head) for r in rows[1:]), "Inconsistent column count.")
        y = np.array([r.pop(k).strip() for r in rows[1:]])
        x = np.array(rows[1:], float)
        check(
            np.isfinite(x).all() and abs(x).max() <= 1e12,
            "Use finite numeric features up to ±1 trillion.",
        )
        labels, counts = np.unique(y, return_counts=True)
        check(
            2 <= len(labels) <= 12
            and counts.min() >= 5
            and all(0 < len(i) <= 60 for i in labels),
            "Use 2–12 named classes with at least 5 rows each.",
        )
        target = head.pop(k)
        return head, x, y, str(p.get("name") or "Custom CSV")[:64], target
    except (ValueError, KeyError, AttributeError, csv.Error, TypeError):
        raise HTTPException(
            422, "Check target name, CSV format and numeric feature values."
        )


@app.post("/train")
def train(p: dict):
    names, x, y, name, target = data(p)
    depth = p.get("depth", 6)
    check(type(depth) == int and 1 <= depth <= 16, "Depth must be 1–16.")
    key = hashlib.sha256(
        json.dumps([names, target, x.tolist(), y.tolist()]).encode()
    ).hexdigest()[:16]
    a, b, c, d = train_test_split(x, y, test_size=0.25, stratify=y, random_state=42)
    models = {
        "Linear": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)),
        "Tree": DecisionTreeClassifier(max_depth=depth, random_state=42),
        "Forest": RandomForestClassifier(
            n_estimators=80, max_depth=depth, random_state=42
        ),
    }
    choice = p.get("model", "Compare all")
    check(
        choice == "Compare all" or choice in list(models),
        "Choose a supported classifier.",
    )
    profiles = []
    for column in a.T:
        edges = np.unique(
            np.r_[
                np.quantile(column, [0, 0.2, 0.4, 0.6, 0.8]),
                np.nextafter(column.max(), np.inf),
            ]
        )
        bins = np.searchsorted(edges, column, side="right")
        profiles.append(
            [
                edges.tolist(),
                (np.bincount(bins, minlength=len(edges) + 1) / len(column)).tolist(),
            ]
        )
    batch = []
    for alg, m in models.items():
        if choice not in ("Compare all", alg):
            continue
        cv = cross_val_score(
            m,
            a,
            c,
            cv=StratifiedKFold(3, shuffle=True, random_state=42),
            scoring="f1_macro",
            error_score="raise",
        )
        start = time.perf_counter()
        m.fit(a, c)
        pred = m.predict(b)
        info = dict(
            profiles=profiles,
            dataset=name,
            key=key,
            target=target,
            features=names,
            model=alg,
            rows=len(x),
            test=len(b),
            depth=depth if alg != "Linear" else None,
            ms=round((time.perf_counter() - start) * 1000, 2),
            cv=cv.tolist(),
            accuracy=accuracy_score(d, pred),
            f1=f1_score(d, pred, average="macro", zero_division=0),
            matrix=confusion_matrix(d, pred, labels=m.classes_).tolist(),
            labels=m.classes_.tolist(),
            baseline=[float(np.mean(c == label)) for label in m.classes_],
            sample=b[0].tolist(),
            low=a.min(0).tolist(),
            high=a.max(0).tolist(),
        )
        batch.append((json.dumps(info), pickle.dumps(m)))
    with closing(db()) as con, con:
        ids = [
            con.execute("insert into runs(info,model) values(?,?)", row).lastrowid
            for row in batch
        ]
    return ids


def active(con):
    row = con.execute(
        "select version from releases order by id desc limit 1"
    ).fetchone()
    return row[0] if row else None


@app.post("/release")
def release(p: dict):
    with closing(db()) as con, con:
        con.execute("begin immediate")
        old = active(con)
        check(p.get("expected") == old, "Deployment changed. Refresh first.", 409)
        v = p.get("version")
        check(type(p.get("rollback", False)) is bool, "Rollback must be a boolean.")
        if p.get("rollback"):
            row = con.execute(
                "select version from releases order by id desc limit 1 offset 1"
            ).fetchone()
            check(row, "No earlier deployment.", 409)
            v = row[0]
        check(
            type(v) == int
            and con.execute("select 1 from runs where id=?", (v,)).fetchone(),
            "Unknown version.",
            404,
        )
        check(old != v, "Already live.", 409)
        con.execute(
            "insert into releases(version,action) values(?,?)",
            (v, "Rollback" if p.get("rollback") else "Deploy"),
        )
        return {"live": v}


@app.post("/predict")
def predict(p: dict):
    with closing(db()) as con, con:
        v = active(con)
        check(
            v and type(p.get("version")) is int and p.get("version") == v,
            "Live version changed. Reload inputs.",
            409,
        )
        raw, blob = con.execute(
            "select info,model from runs where id=?", (v,)
        ).fetchone()
        r = json.loads(raw)
        f = p.get("features")
        check(
            isinstance(f, dict) and set(f) == set(r["features"]),
            "Feature names must match the live schema.",
        )
        x = [f[n] for n in r["features"]]
        check(
            all(type(t) in (float, int) and abs(t) <= 1e12 for t in x),
            "Enter valid numbers within ±1 trillion.",
        )
        outside = [
            n
            for n, t, l, h in zip(r["features"], x, r["low"], r["high"])
            if not l <= t <= h
        ]
        start = time.perf_counter()
        model = pickle.loads(blob)
        scores = model.predict_proba([x])[0]
        label = str(model.classes_[scores.argmax()])
        ms = round((time.perf_counter() - start) * 1000, 2)
        con.execute(
            "insert into logs(version,label,ms,warnings) values(?,?,?,?)",
            (v, label, ms, len(outside)),
        )
        if r.get("profiles"):
            buckets = [
                int(np.searchsorted(profile[0], value, side="right"))
                for profile, value in zip(r["profiles"], x)
            ]
            con.execute(
                "insert into buckets(version,values_json) values(?,?)",
                (v, json.dumps(buckets)),
            )
            con.execute(
                "delete from buckets where version=? and id <= (select id from buckets where version=? order by id desc limit 1 offset 200)",
                (v, v),
            )
        return dict(
            version=v,
            label=label,
            scores=dict(zip(model.classes_, scores.tolist())),
            outside=outside,
            ms=ms,
        )


def drift(con, runs):
    live = active(con)
    run = next((r for r in runs if r["id"] == live), None)
    if not run or "baseline" not in run:
        return None
    recent = [
        row[0]
        for row in con.execute(
            "select label from logs where version=? order by id desc limit 200", (live,)
        )
    ]
    shares = (
        [recent.count(label) / len(recent) for label in run["labels"]] if recent else []
    )
    distance = (
        sum(abs(a - b) for a, b in zip(run["baseline"], shares)) / 2
        if len(recent) >= 30
        else None
    )
    changes = []
    observations = [
        json.loads(row[0])
        for row in con.execute(
            "select values_json from buckets where version=?", (live,)
        )
    ]
    if len(observations) >= 30:
        for name, profile, values in zip(
            run["features"], run["profiles"], zip(*observations)
        ):
            reference = profile[1]
            current = np.bincount(values, minlength=len(reference)) / len(values)
            changes.append([name, float(abs(current - reference).sum() / 2)])
        changes.sort(key=lambda item: item[1], reverse=True)
    return dict(count=len(recent), shares=shares, distance=distance, features=changes)


@app.get("/state")
def state():
    with closing(db()) as con:
        con.execute("begin")
        runs = [
            dict(json.loads(i), id=v, time=t)
            for v, i, t in con.execute(
                "select id,info,stamp from runs order by id desc"
            )
        ]
        return dict(
            runs=runs,
            drift=drift(con, runs),
            live=active(con),
            history=con.execute(
                "select version,action,stamp from releases order by id desc"
            ).fetchall(),
            logs=con.execute(
                "select version,label,ms,warnings,stamp from logs order by id desc limit 100"
            ).fetchall(),
            stats=con.execute(
                "select count(*),avg(ms),sum(warnings>0) from logs where version=?",
                (active(con),),
            ).fetchone(),
        )


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


with closing(db()) as con:
    con.executescript("""
    create table if not exists runs(id integer primary key,info text,model blob,stamp default current_timestamp);
    create table if not exists releases(id integer primary key,version integer,action text,stamp default current_timestamp);
    create table if not exists logs(id integer primary key,version integer,label text,ms real,warnings integer,stamp default current_timestamp);
    create table if not exists buckets(id integer primary key,version integer,values_json text);
    create index if not exists bucket_version on buckets(version,id);
    create index if not exists logs_version on logs(version,id);
    """)
    if not con.execute("select 1 from runs").fetchone():
        versions = train({})
        release({"version": max(state()["runs"], key=lambda r: sum(r["cv"]))["id"]})

if __name__ == "__main__":
    import uvicorn, threading, webbrowser

    threading.Timer(1, lambda: webbrowser.open("http://127.0.0.1:8790")).start()
    uvicorn.run(app, host="127.0.0.1", port=8790)
