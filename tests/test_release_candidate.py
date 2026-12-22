from scripts.verify_journal_release import verify

def test_all_frozen_journal_tables():
    report=verify()
    assert report["archive_rows"] == 94669
    assert report["profit_grid_rows_verified"] == 606
