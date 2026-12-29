import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app

client = app.test_client()
assert client.get("/").status_code == 200
r1 = client.post("/api/analyze", json={"subject": "URGENT", "body": "Verify your Microsoft 365 password at http://verify-login.top"}).get_json()
assert r1["threat_class"] == "Phishing", r1
r2 = client.post("/api/analyze", json={"subject": "CEO Request", "body": "Wire $50,000 urgently and open invoice_99.zip with macros."}).get_json()
assert r2["threat_class"] == "Malware/BEC", r2
assert client.get("/api/history").status_code == 200
print("Major Email Threat DL smoke tests passed!", r1["threat_class"], r2["threat_class"])
