import tempfile
import unittest
from pathlib import Path

from app.ml.edge import compute_forward_return, summarize_wallet_edge
from app.ml.events import SemanticTransactionEvent, TokenDelta


WALLET_A = "11111111111111111111111111111111"
TOKEN_MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6iB7iGCRWJg8mYQ"


def write_prices(data_dir: Path, rows: list[tuple[int, float]]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    content = "timestamp,price\n" + "".join(
        f"{timestamp},{price}\n"
        for timestamp, price in rows
    )
    (data_dir / f"{TOKEN_MINT}.csv").write_text(
        content,
        encoding="utf-8",
    )


def build_event(
    intent: str,
    timestamp: int = 1_700_000_000,
) -> SemanticTransactionEvent:
    delta = TokenDelta(mint=TOKEN_MINT, amount=100.0)
    is_buy = intent == "probable_buy"
    return SemanticTransactionEvent(
        wallet=WALLET_A,
        signature=f"edge-{intent}-{timestamp}",
        timestamp=timestamp,
        event_type="dex_swap",
        intent=intent,
        confidence=0.85,
        sol_delta=-5.0 if is_buy else 5.0,
        token_in=[delta] if is_buy else [],
        token_out=[] if is_buy else [delta],
        counterparty=None,
        program_ids=[],
        labels=[],
        destination_category="DEX-related",
        program_categories=["dex_aggregator"],
    )


class HistoricalEdgeTests(unittest.TestCase):
    def test_missing_price_file_returns_unavailable_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = compute_forward_return(
                TOKEN_MINT,
                1_700_000_000,
                86_400,
                Path(directory),
            )

        self.assertFalse(result.available)
        self.assertIsNone(result.entry_price)
        self.assertIsNone(result.forward_return)

    def test_missing_prices_return_zero_edge_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = summarize_wallet_edge(
                WALLET_A,
                [build_event("probable_buy")],
                data_dir=Path(directory),
            )

        self.assertEqual(summary.events_evaluated, 1)
        self.assertEqual(summary.events_with_price, 0)
        self.assertEqual(summary.edge_score, 0.0)
        self.assertIn(
            "local_price_data_unavailable",
            summary.edge_reasons,
        )

    def test_forward_return_calculates_from_synthetic_csv(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            write_prices(
                data_dir,
                [
                    (1_700_000_000, 10.0),
                    (1_700_086_400, 12.5),
                ],
            )
            result = compute_forward_return(
                TOKEN_MINT,
                1_700_000_000,
                86_400,
                data_dir,
            )

        self.assertTrue(result.available)
        self.assertEqual(result.entry_price, 10.0)
        self.assertEqual(result.future_price, 12.5)
        self.assertAlmostEqual(result.forward_return or 0.0, 0.25)

    def test_probable_buy_before_increase_counts_as_win(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            write_prices(
                data_dir,
                [
                    (1_700_000_000, 10.0),
                    (1_700_086_400, 12.0),
                ],
            )
            summary = summarize_wallet_edge(
                WALLET_A,
                [build_event("probable_buy")],
                data_dir=data_dir,
            )

        self.assertEqual(summary.buy_events_with_price, 1)
        self.assertEqual(summary.buy_win_rate, 1.0)
        self.assertAlmostEqual(
            summary.avg_buy_forward_return or 0.0,
            0.20,
        )
        self.assertGreater(summary.edge_score, 0.0)

    def test_probable_sell_before_decrease_counts_as_win(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            write_prices(
                data_dir,
                [
                    (1_700_000_000, 10.0),
                    (1_700_086_400, 8.0),
                ],
            )
            summary = summarize_wallet_edge(
                WALLET_A,
                [build_event("probable_sell")],
                data_dir=data_dir,
            )

        self.assertEqual(summary.sell_events_with_price, 1)
        self.assertEqual(summary.sell_win_rate, 1.0)
        self.assertAlmostEqual(
            summary.avg_sell_avoided_return or 0.0,
            0.20,
        )
        self.assertGreater(summary.edge_score, 0.0)

    def test_edge_score_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            write_prices(
                data_dir,
                [
                    (1_700_000_000, 1.0),
                    (1_700_086_400, 100.0),
                ],
            )
            events = [build_event("probable_buy") for _ in range(100)]
            summary = summarize_wallet_edge(
                WALLET_A,
                events,
                data_dir=data_dir,
            )

        self.assertGreaterEqual(summary.edge_score, 0.0)
        self.assertLessEqual(summary.edge_score, 1.0)


if __name__ == "__main__":
    unittest.main()
