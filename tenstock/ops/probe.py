"""Reachability probe for the daily-run data sources (run inside GitHub Actions)."""
import datetime as dt
import json
import os
import urllib.request

UA = {"User-Agent": "tenstock research (award-signal)"}
SEC_UA = {"User-Agent": os.environ.get("SEC_CONTACT") or "tenstock research"}
TARGETS = [
    ("yahoo_chart", "https://query1.finance.yahoo.com/v8/finance/chart/NVDA?range=5d&interval=1d&events=div", UA),
    ("stooq", "https://stooq.com/q/d/l/?s=nvda.us&i=d", UA),
    ("fred_dtb3", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3", UA),
    ("gdelt_doc", "https://api.gdeltproject.org/api/v2/doc/doc?query=Lockheed&mode=artlist&maxrecords=5&format=json", UA),
    ("google_news_rss", "https://news.google.com/rss/search?q=Kratos+Defense&hl=en-US&gl=US&ceid=US:en", UA),
    ("sec_submissions", "https://data.sec.gov/submissions/CIK0001045810.json", SEC_UA),
    ("sec_fulltext", "https://efts.sec.gov/LATEST/search-index?q=%22Vertiv%22&forms=8-K", SEC_UA),
    ("anthropic", "https://api.anthropic.com/v1/models", {"x-api-key": os.environ.get("ANTHROPIC_API_KEY", ""), "anthropic-version": "2023-06-01"}),
]
lines = [f"probe {dt.datetime.utcnow().isoformat()}Z"]
for name, url, hdr in TARGETS:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=30) as r:
            body = r.read(400)
            lines.append(f"{name}: {r.status} {len(body)}B")
    except Exception as e:
        lines.append(f"{name}: ERROR {type(e).__name__} {str(e)[:80]}")
tok = os.environ.get("GITHUB_TOKEN")
if tok:
    try:
        req = urllib.request.Request(f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs?per_page=8",
                                     headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"})
        runs = json.loads(urllib.request.urlopen(req, timeout=30).read())["workflow_runs"]
        for r in runs:
            lines.append(f"run: {r['name']} | {r['status']} {r.get('conclusion')} | started {r['run_started_at']} | {r['head_commit']['message'][:50]}")
            if r["name"] == "tenstock history" and r["status"] != "completed" and os.path.exists("tenstock/ops/cancel_history.txt"):
                try:
                    urllib.request.urlopen(urllib.request.Request(r["cancel_url"], method="POST",
                        headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}), timeout=30)
                    lines.append(f"   cancelled run started {r['run_started_at']}")
                except Exception as e:
                    lines.append(f"   cancel failed: {e}")
            if r["name"] in ("tenstock history", "tenstock daily") and not globals().get("_seen_" + r["name"]):
                globals()["_seen_" + r["name"]] = True
                jr = json.loads(urllib.request.urlopen(urllib.request.Request(r["jobs_url"], headers={"Authorization": f"Bearer {tok}"}), timeout=30).read())
                for j in jr["jobs"]:
                    for st in j["steps"]:
                        lines.append(f"   step {st['name']}: {st['status']} {st.get('conclusion')}")
                    try:
                        class NoRedirect(urllib.request.HTTPRedirectHandler):
                            def redirect_request(self, *a, **k):
                                return None
                        op = urllib.request.build_opener(NoRedirect)
                        try:
                            op.open(urllib.request.Request(
                                f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions/jobs/{j['id']}/logs",
                                headers={"Authorization": f"Bearer {tok}"}), timeout=60)
                            loc = None
                        except urllib.error.HTTPError as he:
                            loc = he.headers.get("Location")
                        lg = urllib.request.urlopen(loc, timeout=60).read().decode("utf-8", "ignore") if loc else ""
                        lines.append("   --- log tail ---")
                        lines += ["   " + x[:220] for x in lg.splitlines() if 'Commit data' in x or 'git' in x.lower() or 'error' in x.lower() or 'fatal' in x.lower() or 'reject' in x.lower()][-60:]
                    except Exception as e:
                        lines.append(f"   log: ERROR {e}")
    except Exception as e:
        lines.append(f"runs: ERROR {e}")
lines.append(f"secrets: anthropic={'yes' if os.environ.get('ANTHROPIC_API_KEY') else 'no'} sec_contact={'yes' if os.environ.get('SEC_CONTACT') else 'no'}")
open("tenstock/ops/probe_result.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
