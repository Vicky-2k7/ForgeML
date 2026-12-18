"""Black-box checks using a disposable service and database."""

import os, subprocess, sys, tempfile, time, unittest
from concurrent.futures import ThreadPoolExecutor
import httpx


class Acceptance(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.env = dict(os.environ, FORGE_DB=folder.name + "/test.db")
        self.client = httpx.Client(
            base_url="http://127.0.0.1:18790", trust_env=False, timeout=10
        )
        self.addCleanup(self.client.close)
        self.start()
        self.addCleanup(self.stop)

    def start(self):
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--port",
                "18790",
                "--log-level",
                "error",
            ],
            env=self.env,
        )
        for _ in range(150):
            self.assertIsNone(self.proc.poll())
            try:
                self.state()
                return
            except httpx.ConnectError:
                time.sleep(0.1)
        self.stop()
        self.fail("Server failed to start")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)

    def state(self):
        return self.client.get("/state").raise_for_status().json()

    def post(self, path, p, status=200):
        res = self.client.post("/" + path, json=p)
        self.assertEqual(res.status_code, status, res.text[:150])
        return res.json()

    def test_lifecycle(self):
        s = self.state()
        self.assertEqual(len(s["runs"]), 3)
        for r in s["runs"]:
            self.assertEqual(sum(map(sum, r["matrix"])), 45)
            self.assertAlmostEqual(
                sum(a[i] for i, a in enumerate(r["matrix"])) / 45, r["accuracy"]
            )
        csv = "amount,region,class\n" + "".join(
            f'{i},{i%3},{"a" if i<30 else "b"}\n' for i in range(60)
        )
        ids = self.post("train", dict(csv=csv, target="class"))
        self.assertEqual(len(ids), 3)
        self.assertEqual(self.state()["live"], s["live"])
        v = ids[-1]
        self.post("release", dict(version=v, expected=s["live"]))
        self.post("release", dict(version=1, expected=s["live"]), 409)
        p = dict(version=v, features=dict(region=1, amount=500))
        a = self.post("predict", p)
        self.assertEqual(a["outside"], ["amount"])
        self.assertAlmostEqual(sum(a["scores"].values()), 1)
        self.assertEqual(a["label"], "b")
        self.stop()
        self.start()
        self.assertEqual(self.state()["stats"][0], 1)
        self.assertEqual(self.post("predict", p)["scores"], a["scores"])
        self.assertEqual(
            self.post("release", dict(expected=v, rollback=True))["live"], s["live"]
        )
        self.post("predict", p, 409)

    def test_snapshot(self):
        from backup import backup
        from pathlib import Path

        s = self.state()
        r = next(x for x in s["runs"] if x["id"] == s["live"])
        payload = dict(version=r["id"], features=dict(zip(r["features"], r["sample"])))
        expected = self.post("predict", payload)
        source = Path(self.env["FORGE_DB"])
        snapshot = source.with_name("snapshot.db")
        backup(source, snapshot)
        with self.assertRaises(FileExistsError):
            backup(source, snapshot)
        self.post("predict", payload)
        self.stop()
        self.env["FORGE_DB"] = str(snapshot)
        self.start()
        self.assertEqual(self.state()["stats"][0], 1)
        self.assertEqual(self.post("predict", payload)["scores"], expected["scores"])

    def test_rejection(self):
        v = self.state()["live"]
        self.post("release", dict(expected=v, rollback=True), 409)
        self.post("release", dict(expected=v, version=999), 404)
        self.post("predict", dict(version=v, features={}), 422)
        for p in [
            dict(model="unknown"),
            dict(depth=17),
            dict(csv=""),
            dict(csv="x,y\n" + "NaN,b\n" * 50, target="y"),
            dict(csv="x,x\n" + "2,b\n" * 50, target="x"),
            dict(csv="x,y\n" + "2,b\n" * 50, target="y"),
        ]:
            self.post("train", p, 422)
        self.assertEqual(len(self.state()["runs"]), 3)
        self.assertEqual(
            self.client.post(
                "/train", json={}, headers={"Origin": "https://example.org"}
            ).status_code,
            403,
        )

    def test_drift(self):
        s = self.state()
        r = next(x for x in s["runs"] if x["id"] == s["live"])
        self.assertIsNone(s["drift"]["distance"])
        for _ in range(30):
            result = self.post(
                "predict",
                dict(version=r["id"], features=dict(zip(r["features"], r["sample"]))),
            )
        drift = self.state()["drift"]
        self.assertEqual(drift["count"], 30)
        self.assertEqual(len(drift["features"]), len(r["features"]))
        self.assertTrue(all(0 <= value <= 1 for name, value in drift["features"]))
        self.assertGreater(drift["features"][0][1], 0.4)
        self.assertAlmostEqual(
            drift["distance"], 1 - r["baseline"][r["labels"].index(result["label"])]
        )

    def test_parallel(self):
        s = self.state()
        r = next(r for r in s["runs"] if r["id"] == s["live"])
        p = dict(version=r["id"], features=dict(zip(r["features"], r["sample"])))
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(lambda _: self.post("predict", p), range(48)))
            codes = list(
                pool.map(
                    lambda v: self.client.post(
                        "/release", json=dict(expected=s["live"], version=v)
                    ).status_code,
                    [r["id"] for r in s["runs"] if r["id"] != s["live"]],
                )
            )
        self.assertEqual(len(self.state()["logs"]), 48)
        self.assertEqual(len(set(a["label"] for a in results)), 1)
        self.assertEqual(sorted(codes), [200, 409])


if __name__ == "__main__":
    unittest.main(verbosity=2)
