from __future__ import annotations

import unittest

from te_msi.data.split import split_records


class TemplateSplitTests(unittest.TestCase):
    def test_template_ids_do_not_cross_splits(self) -> None:
        records = [
            {"template_id": "A", "value": 1},
            {"template_id": "A", "value": 2},
            {"template_id": "B", "value": 3},
            {"template_id": "B", "value": 4},
            {"template_id": "C", "value": 5},
            {"template_id": "C", "value": 6},
        ]

        train, val = split_records(records, val_split=0.34, split_mode="template", seed=7)
        train_ids = {record["template_id"] for record in train}
        val_ids = {record["template_id"] for record in val}

        self.assertTrue(train)
        self.assertTrue(val)
        self.assertTrue(train_ids.isdisjoint(val_ids))


if __name__ == "__main__":
    unittest.main()
