import unittest

import pandas as pd

from security.integrity import (
    create_integrity_snapshot,
    detect_unauthorized_changes,
    generate_security_report,
    protect_columns,
    validate_export,
    verify_integrity,
)


class TestDataIntegrity(unittest.TestCase):
    def setUp(self):
        self.original = pd.DataFrame({
            "Customer ID": ["C101", "C102", "C103"],
            "Name": ["Rahul", "Priya", "Anu"],
            "Balance": [5000, 7000, 9000],
        })
        self.protected = ["Customer ID", "Balance"]
        self.snapshot = create_integrity_snapshot(self.original, self.protected)

    def test_unchanged_data_passes(self):
        result = verify_integrity(self.snapshot, self.original.copy())
        self.assertTrue(result["integrity_passed"])

    def test_unprotected_column_can_change(self):
        cleaned = self.original.copy()
        cleaned["Name"] = cleaned["Name"].str.upper()
        result = verify_integrity(self.snapshot, cleaned)
        self.assertTrue(result["integrity_passed"])

    def test_protected_column_change_fails(self):
        cleaned = self.original.copy()
        cleaned.loc[0, "Balance"] = 1
        result = verify_integrity(self.snapshot, cleaned)
        self.assertFalse(result["integrity_passed"])
        self.assertIn("Balance", result["changed_columns"])

    def test_missing_protected_column_fails(self):
        cleaned = self.original.drop(columns=["Customer ID"])
        result = verify_integrity(self.snapshot, cleaned)
        self.assertFalse(result["integrity_passed"])
        self.assertIn("Customer ID", result["missing_columns"])

    def test_row_deletion_fails(self):
        cleaned = self.original.iloc[:-1].copy()
        result = verify_integrity(self.snapshot, cleaned)
        self.assertFalse(result["integrity_passed"])
        self.assertTrue(result["row_count_changed"])

    def test_row_reordering_fails(self):
        cleaned = self.original.iloc[::-1].copy()
        result = verify_integrity(self.snapshot, cleaned)
        self.assertFalse(result["integrity_passed"])

    def test_export_is_blocked_after_protected_change(self):
        cleaned = self.original.copy()
        cleaned.loc[1, "Customer ID"] = "CHANGED"
        result = validate_export(self.snapshot, cleaned)
        self.assertFalse(result["export_allowed"])

    def test_export_allowed_when_only_unprotected_data_changes(self):
        cleaned = self.original.copy()
        cleaned["Name"] = ["RAHUL", "PRIYA", "ANU"]
        result = validate_export(self.snapshot, cleaned)
        self.assertTrue(result["export_allowed"])

    def test_detect_unauthorized_changes(self):
        cleaned = self.original.copy()
        cleaned.loc[2, "Balance"] = 999
        result = detect_unauthorized_changes(self.snapshot, cleaned)
        self.assertTrue(result["unauthorized_changes_detected"])

    def test_report_does_not_include_cell_values(self):
        cleaned = self.original.copy()
        cleaned.loc[0, "Balance"] = 123
        verification = verify_integrity(self.snapshot, cleaned)
        report = generate_security_report(verification)
        self.assertEqual(report["status"], "FAILED")
        self.assertNotIn("Rahul", str(report))
        self.assertNotIn("123", str(report))

    def test_invalid_protected_column_is_rejected(self):
        with self.assertRaises(ValueError):
            protect_columns(self.original, ["Not a column"])

    def test_empty_protected_columns_are_rejected(self):
        with self.assertRaises(ValueError):
            protect_columns(self.original, [])


if __name__ == "__main__":
    unittest.main()
