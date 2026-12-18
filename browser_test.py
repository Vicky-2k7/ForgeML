from playwright.sync_api import sync_playwright
import os, tempfile, subprocess, sys, time, atexit

folder = tempfile.TemporaryDirectory()
server = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--port",
        "18791",
        "--log-level",
        "warning",
    ],
    env=dict(os.environ, FORGE_DB=folder.name + "/browser.db"),
)


@atexit.register
def cleanup():
    server.terminate()
    server.wait()
    folder.cleanup()


import httpx

for attempt in range(150):
    try:
        if httpx.get("http://127.0.0.1:18791/state", trust_env=False).is_success:
            break
    except httpx.ConnectError:
        time.sleep(0.2)
else:
    raise RuntimeError("Service startup timed out")
assert server.poll() is None
with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path=os.getenv("CHROME_BIN"), args=["--no-sandbox"]
    )
    for width in [1340, 390]:
        page = b.new_page(viewport=dict(width=width, height=870))
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto("http://127.0.0.1:18791")
        click = lambda t: page.get_by_role("button", name=t).first.click()
        page.wait_for_timeout(300)
        print(errors, page.locator("body").inner_text()[:90])

        click("Inspect")
        with page.expect_download() as down:
            click("Export")
        print(down.value.suggested_filename)
        click("Close")
        click("New experiment")
        page.select_option("#source", index=1)
        click("Start training")
        assert "Choose" in page.inner_text("#error")
        page.set_input_files(
            "#file",
            dict(
                name="demo.csv",
                mimeType="text/csv",
                buffer=(
                    "temp,label\n" + "".join(f"{i},{i//25}\n" for i in range(50))
                ).encode(),
            ),
        )
        page.fill("#target", "bad")
        click("Start training")
        page.wait_for_selector("#error:not(:empty)")
        page.fill("#target", "label")
        click("Start training")
        page.wait_for_selector("#train", state="hidden")
        page.locator("tbody tr").first.get_by_text("Deploy", exact=True).click()
        click("Confirm")
        page.wait_for_selector("#infer")
        assert page.locator("#infer input").count() == 1
        page.fill("#infer input", "900")
        click("Run prediction")
        page.wait_for_selector("#result .warn")
        other = b.new_page()
        other.goto("http://127.0.0.1:18791")
        other.get_by_role("button", name="Deployment").click()
        other.wait_for_selector("#infer")
        click("Roll back")
        click("Confirm")
        page.wait_for_selector("#infer label:nth-child(2)")
        other.get_by_role("button", name="Run prediction").click()
        other.wait_for_selector("#infer label:nth-child(2)", timeout=5000)
        other.close()
        click("Monitoring")
        assert "Rollback" in page.inner_text("section")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        click("New experiment")
        page.select_option("#source", index=1)
        page.set_input_files("#file", "iris.csv")
        page.fill("#target", "species")
        page.select_option("#alg", "Linear")
        click("Start training")
        page.wait_for_selector("#train", state="hidden")
        page.wait_for_selector('tbody tr:first-child:has-text("iris.csv")')
        page.reload()
        click("Experiments")
        assert "iris.csv" in page.inner_text("section")
        assert not errors, errors
        print("PASS", width)
