from __future__ import annotations

import io
import unittest

import openpyxl

from rl_replenishment import (
    RLReplenishmentConfig,
    export_rl_prediction_excel,
    inspect_all_field_window_plan,
    prepare_dataset_from_uploads,
    train_and_predict,
)


def _build_two_row_csv(header_top: list[str], header_sub: list[str], rows: list[list[object]]) -> bytes:
    buf = io.StringIO()
    buf.write(",".join(header_top) + "\n")
    buf.write(",".join(header_sub) + "\n")
    for r in rows:
        buf.write(",".join("" if v is None else str(v) for v in r) + "\n")
    return buf.getvalue().encode("utf-8-sig")


def _build_two_row_xlsx(header_top: list[str], header_sub: list[str], rows: list[list[object]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(header_top)
    ws.append(header_sub)
    for r in rows:
        ws.append(r)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _build_price_csv(rows: list[list[object]]) -> bytes:
    buf = io.StringIO()
    buf.write("物料代码,价格\n")
    for r in rows:
        buf.write(",".join("" if v is None else str(v) for v in r) + "\n")
    return buf.getvalue().encode("utf-8-sig")


def _build_price_xlsx(rows: list[list[object]]) -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["物料代码", "价格"])
    for r in rows:
        ws.append(r)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


class RLReplenishmentTests(unittest.TestCase):
    def _make_sample_inputs(self, as_xlsx: bool = False):
        week_cols = [f"2026'{w}" for w in range(3, 52)]  # 49 weeks

        snap_top = [
            "快照日期", "物料", "产品基本信息", "库存信息", "库存信息", "库存信息", "在途在产信息", "在途在产信息",
        ]
        snap_sub = [
            "快照日期", "物料代码", "级别", "非限制库存", "未清订单", "当前可用库存", "在途数量", "在产数量",
        ]
        snap_rows = [
            ["2026-07-12", "300001", "Central Wh. Parent", 500, 100, 400, 200, 300],
            ["2026-07-12", "300002", "Central Wh. Parent", 800, 50, 750, 100, 150],
            ["2026-07-12", "300003", "Central Wh. Parent", 300, 20, 280, 50, 50],
            ["2026-07-12", "300004", "Central Wh. Parent", 200, 10, 190, 40, 60],
            ["2026-07-12", "300006", "Central Wh. Parent", 100, 0, 100, 0, 0],
            ["2026-07-12", "300007", "Central Wh. Parent", 120, 0, 120, 0, 0],
        ]

        af_top = [
            "物料", "物料", "产品基本信息", "产品基本信息", "产品基本信息", "产品基本信息", "产品基本信息", "产品基本信息",
            *["实际销量"] * len(week_cols),
            "区域下单数", "库存信息", "库存信息", "库存信息", "在途在产信息", "在途在产信息",
        ]
        af_sub = [
            "物料", "物料描述", "级别", "产品状态", "产品组", "产品组描述", "Current Stock level", "库存月数",
            *week_cols,
            "海运数量-推荐", "非限制库存", "未清订单", "当前可用库存", "在途数量", "在产数量",
        ]
        sales_full = [50 + (i % 7) * 5 for i in range(len(week_cols))]
        sales_incomplete = [50] * (len(week_cols) - 1) + [None]

        af_rows = [
            # Eligible: PARENT + NORMAL + in snapshot + full weekly sales + valid price
            ["300001", "Camera A", "Parent", "Normal", "01", "经销IP", "RA", 6, *sales_full, 420, 300, 50, 250, 120, 180],
            # Eligible: PARENT + PHASING OUT + PA (important) + in snapshot + full weekly sales + valid price
            ["300002", "Alarm B", "Parent", "Phasing out", "10", "Alarm", "PA", 6, *sales_full, 610, 200, 20, 180, 80, 100],
            # Excluded: Son level
            ["300001", "Camera A Son", "Son", "Normal", "01", "经销IP", "RA", 6, *sales_full, 420, 300, 50, 250, 120, 180],
            # Excluded: EOL product status
            ["300003", "Old DVR", "Parent", "EOL", "02", "NVR", "RB", 5, *sales_full, 0, 100, 0, 100, 0, 0],
            # Excluded: missing from historical snapshot (no full 1-year history)
            ["300005", "New Launch", "Parent", "Normal", "22", "HDD", "RA", 6, *sales_full, 900, 100, 0, 100, 0, 0],
            # Excluded: incomplete weekly sales (None in last week)
            ["300004", "Incomplete SKU", "Parent", "Normal", "16", "Bracket", "RB", 5, *sales_incomplete, 150, 100, 0, 100, 0, 0],
            # Eligible: another PARENT + NORMAL + valid price
            ["300006", "Switch C", "PARENT", "NORMAL", "13", "数通", "RB", 5, *sales_full, 310, 150, 30, 120, 50, 50],
            # Excluded: missing price in price table
            ["300007", "No Price SKU", "Parent", "Normal", "13", "数通", "RB", 5, *sales_full, 200, 100, 0, 100, 0, 0],
        ]

        price_rows = [
            ["300001", 45.5],
            ["300002", 120.0],
            ["300003", 80.0],
            ["300004", 12.0],
            ["300005", 60.0],
            ["300006", 32.0],
        ]

        if as_xlsx:
            return (
                _build_two_row_xlsx(snap_top, snap_sub, snap_rows),
                "snapshot.xlsx",
                _build_two_row_xlsx(af_top, af_sub, af_rows),
                "all_field.xlsx",
                _build_price_xlsx(price_rows),
                "price.xlsx",
            )
        return (
            _build_two_row_csv(snap_top, snap_sub, snap_rows),
            "snapshot.csv",
            _build_two_row_csv(af_top, af_sub, af_rows),
            "all_field.csv",
            _build_price_csv(price_rows),
            "price.csv",
        )

    def test_auto_window_plan_guarantees_8_eval_plus_15_lead_time_zero_padding(self):
        _, _, af_b, af_n, _, _ = self._make_sample_inputs(as_xlsx=False)
        plan = inspect_all_field_window_plan(af_b, af_n, lead_time=15, valid_eval_weeks=8)
        self.assertEqual(plan.total_weeks, 49)
        self.assertEqual(plan.lookback_weeks, 26)
        self.assertEqual(plan.start_week_idx, 26)
        self.assertEqual(plan.eval_start_week_idx, 41)
        self.assertEqual(plan.end_week_idx - plan.eval_start_week_idx + 1, 8)
        self.assertEqual(plan.target_snapshot_week, "2026-W28")
        self.assertEqual(plan.target_snapshot_sunday, "2026-07-12")

    def test_strict_filtering_parent_status_full_year_and_price(self):
        snap_b, snap_n, af_b, af_n, prc_b, prc_n = self._make_sample_inputs(as_xlsx=False)
        cfg = RLReplenishmentConfig(lookback_weeks=32, lead_time=15, cover_weeks=4)
        ds = prepare_dataset_from_uploads(
            snap_b, snap_n, af_b, af_n, cfg, price_bytes=prc_b, price_filename=prc_n
        )

        sku_ids = [r.sku_id for r in ds.records]
        self.assertEqual(sku_ids, ["300001", "300002", "300006"])
        self.assertEqual([r.unit_value for r in ds.records], [45.5, 120.0, 32.0])
        self.assertEqual(ds.diagnostics["Parent行数"], 7)
        self.assertEqual(ds.diagnostics["Parent且Normal/PhasingOut行数"], 6)
        self.assertEqual(ds.diagnostics["缺失历史快照剔除数"], 1)
        self.assertEqual(ds.diagnostics["周销量不完整剔除数"], 1)
        self.assertEqual(ds.diagnostics["价格缺失或无效剔除数"], 1)
        self.assertEqual(ds.diagnostics["最终纳入训练与预测物料数"], 3)
        self.assertEqual(ds.diagnostics["重要物料(PA)数"], 1)

    def test_end_to_end_train_predict_and_excel_export_xlsx(self):
        snap_b, snap_n, af_b, af_n, prc_b, prc_n = self._make_sample_inputs(as_xlsx=True)
        cfg = RLReplenishmentConfig(
            lookback_weeks=32,
            lead_time=15,
            cover_weeks=4,
            num_iterations=3,
            skus_per_iter=3,
            eval_interval=1,
            seed=7,
        )
        ds = prepare_dataset_from_uploads(
            snap_b, snap_n, af_b, af_n, cfg, price_bytes=prc_b, price_filename=prc_n
        )
        result = train_and_predict(ds, cfg)

        # Next-week reward must produce non-zero episode rewards immediately
        self.assertEqual(len(result.training_log_df), 3)
        self.assertTrue((result.training_log_df["train_mean_ep_reward"] != 0.0).all())

        # Predictions must include required comparison & USD columns
        for col in ("物料", "产品组", "单价(USD)", "公式算法下单量", "新算法下单量", "公式算法下单金额(USD)", "新算法下单金额(USD)"):
            self.assertIn(col, result.predictions_df.columns)
        self.assertEqual(len(result.predictions_df), 3)
        self.assertTrue((result.predictions_df["新算法下单量"] >= 0.0).all())

        # Excel export verification
        xlsx_bytes = export_rl_prediction_excel(result)
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
        self.assertEqual(wb.sheetnames, ["补货预测汇总", "产品组汇总", "训练摘要与参数"])

        ws1 = wb["补货预测汇总"]
        headers = [cell.value for cell in ws1[1]]
        for col in ("物料", "产品组", "单价(USD)", "公式算法下单量", "新算法下单量", "公式算法下单金额(USD)", "新算法下单金额(USD)"):
            self.assertIn(col, headers)
        self.assertEqual(ws1.max_row, 5)
        self.assertEqual(ws1.cell(row=5, column=1).value, "合计")


if __name__ == "__main__":
    unittest.main()
