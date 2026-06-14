import unittest

from app.core.labels import load_default_label_store


JUPITER_V6 = "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4"
UNKNOWN_ADDRESS = "Vote111111111111111111111111111111111111111"


class AddressLabelStoreTests(unittest.TestCase):
    def test_known_program_gets_label(self) -> None:
        store = load_default_label_store()

        address_label = store.get(JUPITER_V6)

        self.assertIsNotNone(address_label)
        assert address_label is not None
        self.assertEqual(address_label.label, "Jupiter Aggregator v6")
        self.assertEqual(address_label.category, "dex_aggregator")
        self.assertEqual(store.label_for(JUPITER_V6), "Jupiter Aggregator v6")
        self.assertEqual(store.category_for(JUPITER_V6), "dex_aggregator")

    def test_unknown_address_stays_unknown(self) -> None:
        store = load_default_label_store()

        self.assertIsNone(store.get(UNKNOWN_ADDRESS))
        self.assertIsNone(store.label_for(UNKNOWN_ADDRESS))
        self.assertIsNone(store.category_for(UNKNOWN_ADDRESS))
        self.assertEqual(store.labels_for([UNKNOWN_ADDRESS]), [])


if __name__ == "__main__":
    unittest.main()
