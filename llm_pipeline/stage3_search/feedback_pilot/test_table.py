import hashlib

import pytest

from .table import verify_table_files


def test_release_check_rejects_changed_missing_and_unconfirmed_data(tmp_path):
    data = b'{"row": 1}\n'
    path = tmp_path / "fit.jsonl"
    path.write_bytes(data)
    expected = hashlib.sha256(b"fit.jsonl\0" + hashlib.sha256(data).digest()).hexdigest()
    verify_table_files(tmp_path, expected)
    path.write_bytes(data.replace(b"1", b"2"))
    with pytest.raises(ValueError, match="altered"):
        verify_table_files(tmp_path, expected)
    path.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        verify_table_files(tmp_path, expected)
    path.write_bytes(data)
    (tmp_path / "fit.jsonl.unconfirmed").touch()
    with pytest.raises(ValueError, match="Unconfirmed"):
        verify_table_files(tmp_path, expected)
