"""Exercise the persistent SQLite audit ledger and dosage tamper detection."""

from __future__ import annotations

import json

from tier5_security.sqlite_ledger import SQLiteAppendOnlyLedger


def run_ledger_tamper_test() -> dict:
    ledger = SQLiteAppendOnlyLedger()
    payload = {
        "action": ["Administered 0.4 mg sublingual nitroglycerin"],
        "demo_record": True,
    }

    grant = ledger.grantAccess("nurse-demo", "patient-demo", "READ_WRITE")
    allowed = ledger.checkAccess("nurse-demo", "patient-demo", "READ")
    receipt = ledger.logEvent(
        actor_id="nurse-demo",
        patient_id="patient-demo",
        action_type="DART_NOTE_APPROVED",
        offchain_payload=payload,
        tx_id=None,
    )
    authentic = ledger.verifyEvent(receipt["tx_id"], payload)
    altered_payload = json.loads(json.dumps(payload))
    altered_payload["action"][0] = "Administered 4.0 mg sublingual nitroglycerin"
    tampered = ledger.verifyEvent(receipt["tx_id"], altered_payload)

    print(f"SQLite ledger: {ledger.db_path}")
    print(f"Access granted: {allowed} (grant tx: {grant['tx_id']})")
    print(f"Authentic payload verified: {authentic['verified']}")
    print(f"Tamper alert: {tampered['alert_code']}")
    print(f"Anchored SHA-256:   {tampered['on_chain_sha256']}")
    print(f"Recomputed SHA-256: {tampered['recomputed_sha256']}")
    return tampered


if __name__ == "__main__":
    result = run_ledger_tamper_test()
    if result["verified"] or not result["alert_triggered"]:
        raise SystemExit("SQLite ledger tamper demonstration failed.")
