"""Reusable PPO-Lagrangian RL replenishment training, inference, and Excel export module.

Designed to be self-contained inside Inventory-Webapp so users can upload:
  1. Historical Snapshot Report (two-row grouped header, .xlsx or .csv)
  2. Replenishment Forecastint Report All Field (two-row grouped header, .xlsx or .csv)
filter to eligible SKUs (Product Status in {NORMAL, PHASING OUT}, Level == PARENT,
and complete 1-year historical data), train the PPO-Lagrangian model directly with
next-week reward calculation, predict replenishment orders, and export an Excel comparison
summary (公式算法下单量 vs 新算法下单量).
"""

from __future__ import annotations

import io
import math
import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from inventory_structure_analysis import InventoryStructureAnalyzer


ALLOWED_PRODUCT_STATUSES = {"NORMAL", "PHASING OUT", "PHASINGOUT"}
ALLOWED_LEVELS = {"PARENT"}
WEEK_COL_PATTERN = re.compile(r"^(?:(\d{4})['\-/\s]?[Ww]?(\d{1,2}))$")


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RLReplenishmentConfig:
    important_stock_tier: str = "PA"
    clip_negative_sales_to_zero: bool = True
    max_zero_sales_ratio: float = 0.90  # Exclude SKUs with >90% zero weekly sales across history

    lookback_weeks: int = 32  # Dynamically overridden from All Field length: total_weeks - (lead_time + valid_eval_weeks)
    lead_time: int = 15
    valid_eval_weeks: int = 8
    cover_weeks: int = 4

    init_pipeline_mode: str = "split_transit_prod"
    init_transit_weeks: int = 7

    fr_target_normal: float = 0.80
    fr_target_important: float = 0.90
    cancel_fr_threshold: float = 0.80
    initial_last_valid_fr: float = 1.0

    val_ratio: float = 0.20
    max_val_skus: int = 250

    inventory_cost_weight: float = 2.0
    lost_sales_weight: float = 0.0
    lost_sales_fixed_penalty: float = 0.0
    lambda_normal_init: float = 0.2
    lambda_important_init: float = 0.8
    lambda_lr: float = 0.5
    lambda_max: float = 20.0
    fr_violation_tolerance_normal: float = 0.0
    fr_violation_tolerance_important: float = 0.0

    # PPO hyperparameters
    seq_encoder: str = "cnn"  # "cnn" or "gru"
    hidden_dim: int = 128
    gamma: float = 0.985
    gae_lambda: float = 0.95
    clip_eps: float = 0.20
    lr: float = 3e-4
    ppo_epochs: int = 6
    batch_size: int = 256
    target_kl: float = 0.03
    value_coef: float = 0.5
    entropy_coef: float = 0.005
    max_grad_norm: float = 0.5
    max_demand_multiplier: float = 5.0
    num_iterations: int = 80
    skus_per_iter: int = 192
    eval_interval: int = 5
    mask_unlanded_actions: bool = True
    device: str = "auto"
    seed: int = 42

    @property
    def scenario_horizon(self) -> int:
        return self.lead_time + self.cover_weeks - 1


@dataclass
class SKUTrainingRecord:
    sku_id: str
    description: str
    product_group: str
    product_group_desc: str
    product_status: str
    stock_tier: str
    stock_grade: str
    inventory_months: float
    is_important: int
    unit_value: float
    pack_qty: float
    week_labels: List[str]
    new_orders: np.ndarray  # shape: (total_weeks,), clipped >= 0
    raw_weekly_sales: np.ndarray

    # Initial state for RL simulation (aligned to start_idx - 1 from File 1)
    init_total_in_hold: float
    init_reserved_in_hold: float
    init_available_in_hold: float
    init_pipeline: np.ndarray  # shape: (lead_time,)
    init_snapshot_date: str

    # Current state for next-week prediction (from File 2)
    curr_total_in_hold: float
    curr_reserved_in_hold: float
    curr_available_in_hold: float
    curr_in_transit: float
    curr_in_production: float
    curr_pipeline: np.ndarray  # shape: (lead_time,)
    formula_order_qty: float
    formula_order_qty_source: str


@dataclass
class WindowPlan:
    total_weeks: int
    week_labels: List[str]
    lookback_weeks: int
    lead_time: int
    valid_eval_weeks: int
    start_week_idx: int
    end_week_idx: int
    eval_start_week_idx: int
    target_snapshot_week: str
    target_snapshot_monday: str
    target_snapshot_sunday: str
    lookback_range: str
    warmup_range: str
    eval_range: str


@dataclass
class PreparedDataset:
    records: List[SKUTrainingRecord]
    week_labels: List[str]
    start_week_idx: int
    end_week_idx: int
    matched_snapshot_date: str
    window_plan: WindowPlan
    diagnostics: Dict[str, Any]


@dataclass
class TrainingAndPredictionResult:
    predictions_df: pd.DataFrame
    group_summary_df: pd.DataFrame
    training_log_df: pd.DataFrame
    best_val_summary: Dict[str, Any]
    company_val_summary: Dict[str, Any]
    diagnostics: Dict[str, Any]
    config: RLReplenishmentConfig
    checkpoint_bytes: bytes
    elapsed_sec: float


# ---------------------------------------------------------------------------
# File reading & column detection helpers
# ---------------------------------------------------------------------------

def _clean(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower().startswith("unnamed:"):
        return ""
    return text


def _base_header(value: object) -> str:
    return re.sub(r"\.\d+$", "", _clean(value))


def _normalize_material_code(value: object) -> str:
    text = _clean(value)
    if not text:
        return ""
    if re.fullmatch(r"\d+\.0+", text):
        return text.split(".", 1)[0]
    return text


def _normalize_status(value: object) -> str:
    return re.sub(r"\s+", " ", _clean(value)).upper()


def _normalize_level(value: object) -> str:
    return _clean(value).upper()


def _to_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float, np.number)):
        f = float(value)
        return default if math.isnan(f) or math.isinf(f) else f
    text = _clean(value).replace(",", "")
    if not text:
        return default
    try:
        f = float(text)
        return default if math.isnan(f) or math.isinf(f) else f
    except ValueError:
        return default


def _to_optional_float(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float, np.number)):
        f = float(value)
        return None if math.isnan(f) or math.isinf(f) else f
    text = _clean(value).replace(",", "")
    if not text:
        return None
    try:
        f = float(text)
        return None if math.isnan(f) or math.isinf(f) else f
    except ValueError:
        return None


def _parse_week_header(field_name: object) -> Optional[Tuple[int, int, str]]:
    text = _base_header(field_name)
    m = WEEK_COL_PATTERN.match(text)
    if not m:
        return None
    year = int(m.group(1))
    week = int(m.group(2))
    if not (2000 <= year <= 2100 and 1 <= week <= 53):
        return None
    return year, week, f"{year}-W{week:02d}"


def _parse_iso_week_label(label: str) -> Tuple[int, int]:
    year_str, week_str = label.split("-W")
    return int(year_str), int(week_str)


def read_grouped_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read a two-row grouped-header Excel (.xlsx/.xls) or CSV (.csv) file."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        last_err: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1"):
            try:
                df = pd.read_csv(
                    io.BytesIO(file_bytes),
                    header=[0, 1],
                    dtype=str,
                    encoding=encoding,
                    keep_default_na=True,
                )
                break
            except Exception as exc:
                last_err = exc
        else:
            raise ValueError(f"无法读取 CSV 文件 {filename}：{last_err}")
    elif lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(
            io.BytesIO(file_bytes),
            header=[0, 1],
            dtype=str,
        )
    else:
        raise ValueError(f"不支持的文件格式：{filename}（请上传 .xlsx 或 .csv 文件）")

    if not isinstance(df.columns, pd.MultiIndex) or df.columns.nlevels != 2:
        raise ValueError(f"文件 {filename} 必须包含两行表头（第一行为分组，第二行为字段名）。")

    df.columns = pd.MultiIndex.from_tuples(
        [(_clean(a), _clean(b)) for a, b in df.columns],
        names=["Section", "Field"],
    )
    return df.dropna(how="all").reset_index(drop=True)


def _find_column(
    columns: Iterable[Tuple[str, str]],
    field_names: Iterable[str],
    section_names: Optional[Iterable[str]] = None,
    required: bool = False,
) -> Optional[Tuple[str, str]]:
    fields = {_clean(x).lower() for x in field_names}
    sections = {_clean(x).lower() for x in section_names} if section_names else None
    for col in columns:
        sec = _clean(col[0]).lower()
        fld = _base_header(col[1]).lower()
        if fld in fields and (sections is None or sec in sections):
            return col
    if required:
        raise ValueError(f"缺少必需字段：{', '.join(field_names)}")
    return None


def _build_initial_pipeline(
    in_transit: float,
    in_production: float,
    lead_time: int,
    mode: str = "split_transit_prod",
    transit_weeks: int = 7,
) -> np.ndarray:
    pipeline = np.zeros(lead_time, dtype=np.float64)
    in_transit = max(0.0, float(in_transit))
    in_production = max(0.0, float(in_production))
    if mode == "zero" or lead_time <= 0:
        return pipeline
    if mode == "uniform":
        total = in_transit + in_production
        if total > 0:
            pipeline[:] = total / lead_time
        return pipeline
    if mode == "split_transit_prod":
        t_weeks = max(1, min(transit_weeks, lead_time))
        p_weeks = lead_time - t_weeks
        if in_transit > 0:
            pipeline[:t_weeks] += in_transit / t_weeks
        if in_production > 0:
            if p_weeks > 0:
                pipeline[t_weeks:] += in_production / p_weeks
            else:
                pipeline[:] += in_production / lead_time
        return pipeline
    raise ValueError(f"Unknown init_pipeline_mode: {mode}")


def _iso_week_monday_sunday(week_label: str) -> Tuple[str, str]:
    year, week = _parse_iso_week_label(week_label)
    try:
        monday = date.fromisocalendar(year, week, 1)
        sunday = date.fromisocalendar(year, week, 7)
    except ValueError:
        # Handle edge case of week 53 in a 52-week year
        monday = date.fromisocalendar(year, min(week, 52), 1)
        sunday = date.fromisocalendar(year, min(week, 52), 7)
    return monday.isoformat(), sunday.isoformat()


def compute_window_plan(
    week_labels: List[str],
    lead_time: int = 15,
    valid_eval_weeks: int = 8,
    min_lookback_weeks: int = 8,
) -> WindowPlan:
    """Compute exact zero-padding lookback, warmup, and valid evaluation windows.

    Guarantees:
        - valid_eval_weeks (default 8) of landed evaluation at the end of the report
        - lead_time (default 15) weeks of sea-freight warmup immediately before valid_eval_weeks
        - remaining leading weeks form the pure real historical lookback window (ZERO padding)
        - required historical snapshot aligns to the weekend of week_labels[start_week_idx - 1]
    """
    total_weeks = len(week_labels)
    sim_weeks = lead_time + valid_eval_weeks
    lookback_weeks = total_weeks - sim_weeks
    if lookback_weeks < min_lookback_weeks:
        raise ValueError(
            f"All Field 报表仅有 {total_weeks} 周实际销量，扣除 {lead_time} 周海运期 + "
            f"{valid_eval_weeks} 周有效评估期（共 {sim_weeks} 周）后，仅剩 {lookback_weeks} 周历史观测，"
            f"少于最低要求 {min_lookback_weeks} 周。"
        )

    start_week_idx = lookback_weeks
    end_week_idx = total_weeks - 1
    eval_start_week_idx = start_week_idx + lead_time
    target_snap_week = week_labels[start_week_idx - 1]
    mon_str, sun_str = _iso_week_monday_sunday(target_snap_week)

    return WindowPlan(
        total_weeks=total_weeks,
        week_labels=list(week_labels),
        lookback_weeks=lookback_weeks,
        lead_time=lead_time,
        valid_eval_weeks=valid_eval_weeks,
        start_week_idx=start_week_idx,
        end_week_idx=end_week_idx,
        eval_start_week_idx=eval_start_week_idx,
        target_snapshot_week=target_snap_week,
        target_snapshot_monday=mon_str,
        target_snapshot_sunday=sun_str,
        lookback_range=f"{week_labels[0]} ~ {week_labels[start_week_idx - 1]}",
        warmup_range=f"{week_labels[start_week_idx]} ~ {week_labels[eval_start_week_idx - 1]}",
        eval_range=f"{week_labels[eval_start_week_idx]} ~ {week_labels[end_week_idx]}",
    )


def inspect_all_field_window_plan(
    all_field_bytes: bytes,
    all_field_filename: str,
    lead_time: int = 15,
    valid_eval_weeks: int = 8,
) -> WindowPlan:
    """Inspect uploaded All Field report to determine exact lookback window and required snapshot date."""
    all_df = read_grouped_table(all_field_bytes, all_field_filename)
    weekly_col_entries: List[Tuple[int, int, str, Tuple[str, str]]] = []
    for col in all_df.columns:
        if "实际销量" not in _clean(col[0]):
            continue
        parsed = _parse_week_header(col[1])
        if parsed is not None:
            weekly_col_entries.append((parsed[0], parsed[1], parsed[2], col))
    if not weekly_col_entries:
        raise ValueError(
            "未在 All Field 报表的“实际销量”分组中识别到周销量列（例如 2026'3 .. 2026'51）。"
        )
    weekly_col_entries.sort(key=lambda x: (x[0], x[1]))
    week_labels = [x[2] for x in weekly_col_entries]
    return compute_window_plan(
        week_labels=week_labels,
        lead_time=lead_time,
        valid_eval_weeks=valid_eval_weeks,
    )


def _match_snapshot_date_to_target(
    snapshot_dates: List[str],
    target_week_label: str,
) -> Tuple[str, Optional[int]]:
    """Select the snapshot date closest to (preferring <=) the target weekend; returns (date_str, day_diff)."""
    target_iso = _parse_iso_week_label(target_week_label)
    _, target_sunday_str = _iso_week_monday_sunday(target_week_label)
    target_ts = pd.Timestamp(target_sunday_str)

    dated: List[Tuple[Tuple[int, int], pd.Timestamp, str]] = []
    for d in snapshot_dates:
        ts = pd.to_datetime(d, errors="coerce")
        if pd.isna(ts):
            continue
        iso = ts.isocalendar()
        dated.append(((int(iso.year), int(iso.week)), ts, d))

    if not dated:
        return (snapshot_dates[0] if snapshot_dates else "uploaded_snapshot"), None

    dated.sort(key=lambda x: x[1])
    le_candidates = [item for item in dated if item[0] <= target_iso]
    if le_candidates:
        chosen = le_candidates[-1]
    else:
        chosen = min(dated, key=lambda x: abs((x[1] - target_ts).days))
    day_diff = int((chosen[1] - target_ts).days)
    return chosen[2], day_diff


def _extract_stock_grade(stock_tier: str) -> str:
    tier = _clean(stock_tier).upper()
    if not tier:
        return "NONE"
    if tier in {"A", "B", "C"}:
        return tier
    if tier[-1] in {"A", "B", "C"}:
        return tier[-1]
    return tier


def _compute_company_formula_fallback(
    new_orders: np.ndarray,
    stock_grade: str,
    inventory_months: float,
    available_in_hold: float,
    pipeline_sum: float,
    weeks_per_month: float = 4.0,
) -> float:
    n = len(new_orders)
    if n == 0 or inventory_months <= 0:
        return 0.0
    grade = stock_grade.strip().upper()
    if grade == "C":
        w1 = min(24, n)
        avg_m1 = float(np.mean(new_orders[-w1:])) * weeks_per_month
        if n > 24:
            earlier = new_orders[max(0, n - 48) : n - 24]
            avg_m2 = float(np.mean(earlier)) * weeks_per_month
            avg_monthly = 0.6 * avg_m1 + 0.4 * avg_m2
        else:
            avg_monthly = avg_m1
    else:
        w1 = min(12, n)
        avg_m1 = float(np.mean(new_orders[-w1:])) * weeks_per_month
        if n > 12:
            earlier = new_orders[max(0, n - 24) : n - 12]
            avg_m2 = float(np.mean(earlier)) * weeks_per_month
            avg_monthly = 0.6 * avg_m1 + 0.4 * avg_m2
        else:
            avg_monthly = avg_m1
    return float(max(0.0, inventory_months * avg_monthly - (available_in_hold + pipeline_sum)))


def read_price_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read a price table (.xlsx/.xls/.csv) using the same logic as InventoryStructureAnalyzer."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        last_err: Optional[Exception] = None
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1"):
            try:
                return pd.read_csv(io.BytesIO(file_bytes), dtype=str, encoding=encoding)
            except Exception as exc:
                last_err = exc
        raise ValueError(f"无法读取价格 CSV 文件 {filename}：{last_err}")
    if lower.endswith((".xlsx", ".xls")):
        return InventoryStructureAnalyzer().read_price_excel(io.BytesIO(file_bytes))
    raise ValueError(f"不支持的价格表格式：{filename}（请上传 .xlsx 或 .csv 文件）")


def detect_price_table_columns(price_df: pd.DataFrame) -> Tuple[Optional[object], Optional[object]]:
    """Auto-detect (material_code_col, unit_price_col) from a price table."""
    return InventoryStructureAnalyzer().detect_price_columns(price_df)


def build_price_lookup(
    price_df: pd.DataFrame,
    material_col: object,
    price_col: object,
) -> Tuple[Dict[str, float], int]:
    """Build material_code -> positive unit price (USD) mapping; returns (lookup, conflict_count)."""
    if material_col not in price_df.columns or price_col not in price_df.columns:
        raise ValueError("价格表中未找到指定的物料代码列或单价列。")

    grouped_vals: Dict[str, List[float]] = {}
    for raw_sku, raw_price in zip(price_df[material_col].tolist(), price_df[price_col].tolist()):
        code = _normalize_material_code(raw_sku)
        if not code:
            continue
        val = _to_optional_float(raw_price)
        if val is None or val <= 0.0:
            continue
        grouped_vals.setdefault(code, []).append(float(val))

    lookup: Dict[str, float] = {}
    conflicts = 0
    for code, vals in grouped_vals.items():
        uniq = sorted(set(round(v, 6) for v in vals))
        if len(uniq) > 1:
            conflicts += 1
            lookup[code] = float(np.median(vals))
        else:
            lookup[code] = float(vals[0])
    return lookup, conflicts


def prepare_dataset_from_uploads(
    snapshot_bytes: bytes,
    snapshot_filename: str,
    all_field_bytes: bytes,
    all_field_filename: str,
    cfg: RLReplenishmentConfig,
    price_bytes: bytes,
    price_filename: str,
    price_material_col: Optional[object] = None,
    price_col: Optional[object] = None,
) -> PreparedDataset:
    """Parse all three uploaded files (Snapshot, All Field, Price), filter eligible SKUs,
    and build aligned SKUTrainingRecords weighted by real unit prices."""
    snap_df = read_grouped_table(snapshot_bytes, snapshot_filename)
    all_df = read_grouped_table(all_field_bytes, all_field_filename)
    price_df = read_price_table(price_bytes, price_filename)

    det_mat, det_price = detect_price_table_columns(price_df)
    mat_col = price_material_col if price_material_col is not None else det_mat
    prc_col = price_col if price_col is not None else det_price
    if mat_col is None or prc_col is None:
        raise ValueError("无法自动识别价格表中的物料代码列或单价列，请在页面中手动选择。")
    price_lookup, price_conflicts = build_price_lookup(price_df, mat_col, prc_col)

    # --- Detect columns in File 2 (Replenishment Forecastint Report All Field) ---
    af_cols = list(all_df.columns)
    af_sku_col = _find_column(af_cols, ["物料", "物料代码", "material_code"], required=True)
    af_desc_col = _find_column(af_cols, ["物料描述", "material_description"])
    af_pg_col = _find_column(af_cols, ["产品组", "product_group"])
    af_pg_desc_col = _find_column(af_cols, ["产品组描述", "product_group_description"])
    af_level_col = _find_column(af_cols, ["级别", "hierarchy_level"], required=True)
    af_status_col = _find_column(af_cols, ["产品状态", "product_status"], required=True)
    af_tier_col = _find_column(af_cols, ["Current Stock level", "当前库存等级", "stock_tier"])
    af_mos_col = _find_column(af_cols, ["库存月数", "inventory_months"])
    af_pack_col = _find_column(af_cols, ["一包多数量", "一包多数量-人工"])
    af_unrestricted_col = _find_column(af_cols, ["非限制库存", "unrestricted_inventory"], required=True)
    af_open_col = _find_column(af_cols, ["未清订单", "open_order_quantity"], required=True)
    af_avail_col = _find_column(af_cols, ["当前可用库存", "available_inventory"])
    af_transit_col = _find_column(af_cols, ["在途数量", "in_transit_quantity"], required=True)
    af_prod_col = _find_column(af_cols, ["在产数量", "in_production_quantity"], required=True)
    af_formula_col = _find_column(
        af_cols,
        ["海运数量-推荐", "FCL Order Qty"],
        section_names=["区域下单数"],
    ) or _find_column(af_cols, ["海运数量-推荐", "FCL Order Qty"])

    # Detect weekly actual sales columns under "实际销量"
    weekly_col_entries: List[Tuple[int, int, str, Tuple[str, str]]] = []
    for col in af_cols:
        sec_clean = _clean(col[0])
        if "实际销量" not in sec_clean:
            continue
        parsed = _parse_week_header(col[1])
        if parsed is not None:
            year, week, label = parsed
            weekly_col_entries.append((year, week, label, col))

    if not weekly_col_entries:
        raise ValueError(
            "未在 All Field 报表的“实际销量”分组中识别到周销量列（例如 2026'3 .. 2026'51）。"
        )

    weekly_col_entries.sort(key=lambda x: (x[0], x[1]))
    week_labels = [x[2] for x in weekly_col_entries]
    weekly_cols = [x[3] for x in weekly_col_entries]
    total_weeks = len(week_labels)

    window_plan = compute_window_plan(
        week_labels=week_labels,
        lead_time=cfg.lead_time,
        valid_eval_weeks=cfg.valid_eval_weeks,
    )
    cfg.lookback_weeks = window_plan.lookback_weeks
    start_week_idx = window_plan.start_week_idx
    end_week_idx = window_plan.end_week_idx

    # --- Detect columns in File 3 (Historical Snapshot) ---
    sp_cols = list(snap_df.columns)
    sp_date_col = _find_column(sp_cols, ["快照日期", "snapshot_date"])
    sp_sku_col = _find_column(sp_cols, ["物料代码", "物料", "material_code"], required=True)
    sp_level_col = _find_column(sp_cols, ["级别", "hierarchy_level"])
    sp_unrestricted_col = _find_column(sp_cols, ["非限制库存", "unrestricted_inventory"], required=True)
    sp_open_col = _find_column(sp_cols, ["未清订单", "open_order_quantity"], required=True)
    sp_transit_col = _find_column(sp_cols, ["在途数量", "in_transit_quantity"], required=True)
    sp_prod_col = _find_column(sp_cols, ["在产数量", "in_production_quantity"], required=True)

    # Match snapshot date to window_plan.target_snapshot_week (week_labels[start_week_idx - 1])
    if sp_date_col is not None:
        raw_dates = [_clean(v) for v in snap_df[sp_date_col].tolist() if _clean(v)]
        unique_dates = sorted(set(raw_dates))
        matched_snap_date, snap_day_diff = _match_snapshot_date_to_target(
            unique_dates, window_plan.target_snapshot_week
        )
        snap_subset = snap_df[snap_df[sp_date_col].map(_clean) == matched_snap_date].copy()
    else:
        matched_snap_date = "uploaded_snapshot"
        snap_day_diff = None
        snap_subset = snap_df.copy()

    # Build lookup from File 1: material_code -> initial inventory state
    # Also track all material codes present in File 1 (proving 1-year existence)
    snap_sku_set: set[str] = set()
    for val in snap_df[sp_sku_col].tolist():
        code = _normalize_material_code(val)
        if code:
            snap_sku_set.add(code)

    snap_lookup: Dict[str, Tuple[float, float, float, float]] = {}
    for _, srow in snap_subset.iterrows():
        code = _normalize_material_code(srow[sp_sku_col])
        if not code:
            continue
        lvl = _normalize_level(srow[sp_level_col]) if sp_level_col is not None else ""
        is_son = lvl == "SON"
        if code in snap_lookup and is_son:
            continue
        snap_lookup[code] = (
            max(0.0, _to_float(srow[sp_unrestricted_col], 0.0)),
            max(0.0, _to_float(srow[sp_open_col], 0.0)),
            max(0.0, _to_float(srow[sp_transit_col], 0.0)),
            max(0.0, _to_float(srow[sp_prod_col], 0.0)),
        )

    # --- Filter File 2 strictly: PARENT + (NORMAL / PHASING OUT) + complete 1-year history ---
    total_all_field_rows = len(all_df)
    parent_rows = 0
    status_valid_rows = 0
    excluded_no_snapshot = 0
    excluded_incomplete_sales = 0
    excluded_sparse_zero_sales = 0
    excluded_no_price = 0
    duplicate_skus_skipped = 0

    seen_skus: set[str] = set()
    records: List[SKUTrainingRecord] = []

    for _, row in all_df.iterrows():
        level = _normalize_level(row[af_level_col])
        if level not in ALLOWED_LEVELS:
            continue
        parent_rows += 1

        status = _normalize_status(row[af_status_col])
        if status not in ALLOWED_PRODUCT_STATUSES:
            continue
        status_valid_rows += 1

        sku_id = _normalize_material_code(row[af_sku_col])
        if not sku_id:
            continue
        if sku_id in seen_skus:
            duplicate_skus_skipped += 1
            continue

        # Must exist in File 1 (historical snapshot) to verify complete 1-year history
        if sku_id not in snap_sku_set or sku_id not in snap_lookup:
            excluded_no_snapshot += 1
            continue

        # Must have non-null weekly sales across all weekly columns in File 2
        raw_weekly_opt = [_to_optional_float(row[c]) for c in weekly_cols]
        if any(v is None for v in raw_weekly_opt):
            excluded_incomplete_sales += 1
            continue

        raw_sales = np.array([float(v) for v in raw_weekly_opt], dtype=np.float64)
        new_orders = np.maximum(0.0, raw_sales) if cfg.clip_negative_sales_to_zero else raw_sales.copy()

        # Exclude ultra-sparse SKUs where > max_zero_sales_ratio (default 90%) of weekly sales are 0
        zero_ratio = float(np.mean(new_orders <= 0.0))
        if zero_ratio > cfg.max_zero_sales_ratio:
            excluded_sparse_zero_sales += 1
            continue

        # Must have a valid positive unit price in the uploaded Price table
        unit_price = price_lookup.get(sku_id)
        if unit_price is None or unit_price <= 0.0:
            excluded_no_price += 1
            continue

        seen_skus.add(sku_id)

        init_total, init_reserved, init_transit, init_prod = snap_lookup[sku_id]
        init_available = init_total - init_reserved
        init_pipeline = _build_initial_pipeline(
            in_transit=init_transit,
            in_production=init_prod,
            lead_time=cfg.lead_time,
            mode=cfg.init_pipeline_mode,
            transit_weeks=cfg.init_transit_weeks,
        )

        curr_total = max(0.0, _to_float(row[af_unrestricted_col], 0.0))
        curr_reserved = max(0.0, _to_float(row[af_open_col], 0.0))
        curr_avail_opt = _to_optional_float(row[af_avail_col]) if af_avail_col is not None else None
        curr_available = float(curr_avail_opt) if curr_avail_opt is not None else (curr_total - curr_reserved)
        curr_transit = max(0.0, _to_float(row[af_transit_col], 0.0))
        curr_prod = max(0.0, _to_float(row[af_prod_col], 0.0))
        curr_pipeline = _build_initial_pipeline(
            in_transit=curr_transit,
            in_production=curr_prod,
            lead_time=cfg.lead_time,
            mode=cfg.init_pipeline_mode,
            transit_weeks=cfg.init_transit_weeks,
        )

        stock_tier = _clean(row[af_tier_col]).upper() if af_tier_col is not None else "NONE"
        if not stock_tier:
            stock_tier = "NONE"
        stock_grade = _extract_stock_grade(stock_tier)
        is_important = int(stock_tier == cfg.important_stock_tier.upper())
        inv_months = _to_float(row[af_mos_col], 0.0) if af_mos_col is not None else 0.0
        pack_qty = _to_float(row[af_pack_col], 0.0) if af_pack_col is not None else 0.0

        formula_opt = _to_optional_float(row[af_formula_col]) if af_formula_col is not None else None
        if formula_opt is not None:
            formula_order_qty = max(0.0, float(formula_opt))
            formula_source = "报表海运数量-推荐"
        else:
            formula_order_qty = _compute_company_formula_fallback(
                new_orders=new_orders,
                stock_grade=stock_grade,
                inventory_months=inv_months,
                available_in_hold=curr_available,
                pipeline_sum=curr_transit + curr_prod,
            )
            formula_source = "公式兜底计算"

        pg_code = _clean(row[af_pg_col]) if af_pg_col is not None else ""
        pg_desc = _clean(row[af_pg_desc_col]) if af_pg_desc_col is not None else ""
        desc = _clean(row[af_desc_col]) if af_desc_col is not None else ""

        records.append(
            SKUTrainingRecord(
                sku_id=sku_id,
                description=desc,
                product_group=pg_code or "未分类",
                product_group_desc=pg_desc or "未分类",
                product_status=status,
                stock_tier=stock_tier,
                stock_grade=stock_grade,
                inventory_months=inv_months,
                is_important=is_important,
                unit_value=float(unit_price),
                pack_qty=pack_qty,
                week_labels=week_labels,
                new_orders=new_orders,
                raw_weekly_sales=raw_sales,
                init_total_in_hold=init_total,
                init_reserved_in_hold=init_reserved,
                init_available_in_hold=init_available,
                init_pipeline=init_pipeline,
                init_snapshot_date=matched_snap_date,
                curr_total_in_hold=curr_total,
                curr_reserved_in_hold=curr_reserved,
                curr_available_in_hold=curr_available,
                curr_in_transit=curr_transit,
                curr_in_production=curr_prod,
                curr_pipeline=curr_pipeline,
                formula_order_qty=formula_order_qty,
                formula_order_qty_source=formula_source,
            )
        )

    diagnostics = {
        "AllField总行数": total_all_field_rows,
        "Parent行数": parent_rows,
        "Parent且Normal/PhasingOut行数": status_valid_rows,
        "缺失历史快照剔除数": excluded_no_snapshot,
        "周销量不完整剔除数": excluded_incomplete_sales,
        "高零销量(>90%)剔除数": excluded_sparse_zero_sales,
        "价格缺失或无效剔除数": excluded_no_price,
        "价格冲突(取中位数)数": price_conflicts,
        "重复物料跳过数": duplicate_skus_skipped,
        "最终纳入训练与预测物料数": len(records),
        "重要物料(PA)数": sum(r.is_important for r in records),
        "普通物料数": sum(1 - r.is_important for r in records),
        "周历史长度": total_weeks,
        "历史观测窗口(周)": window_plan.lookback_weeks,
        "历史观测区间": window_plan.lookback_range,
        "海运预热区间": window_plan.warmup_range,
        "有效评估区间": window_plan.eval_range,
        "有效到货评估周数": window_plan.valid_eval_weeks,
        "推荐快照周": f"{window_plan.target_snapshot_week} ({window_plan.target_snapshot_monday} ~ {window_plan.target_snapshot_sunday})",
        "实际对齐快照日期": matched_snap_date,
        "快照日期偏差(天)": snap_day_diff,
    }

    return PreparedDataset(
        records=records,
        week_labels=week_labels,
        start_week_idx=start_week_idx,
        end_week_idx=end_week_idx,
        matched_snapshot_date=matched_snap_date,
        window_plan=window_plan,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Inventory transition, reward, and Lagrangian state
# ---------------------------------------------------------------------------

@dataclass
class InventoryStepResult:
    stock_before_shipping: float
    sale: float
    reserved_after_shipping: float
    available_before_orders: float
    lost_sales: float
    accepted_orders: float
    allocated_orders: float
    FR: float
    last_valid_FR: float
    total_in_hold: float
    reserved_in_hold: float
    available_in_hold: float


def update_inventory_level(
    *,
    prev_total_in_hold: float,
    prev_reserved_in_hold: float,
    prev_available_in_hold: float,
    prev_last_valid_FR: float,
    X_arrive: float,
    new_orders: float,
    cancel_fr_threshold: float = 0.80,
) -> InventoryStepResult:
    X_arrive = max(0.0, float(X_arrive))
    new_orders = max(0.0, float(new_orders))

    stock_before_shipping = prev_total_in_hold + X_arrive
    sale = min(prev_reserved_in_hold, stock_before_shipping)
    reserved_after_shipping = max(0.0, prev_reserved_in_hold - stock_before_shipping)
    available_before_orders = prev_available_in_hold + X_arrive

    if available_before_orders <= 0.0 and prev_last_valid_FR < cancel_fr_threshold:
        lost_sales = new_orders
    else:
        lost_sales = 0.0
    accepted_orders = new_orders - lost_sales

    allocated_orders = min(accepted_orders, max(0.0, available_before_orders))
    if new_orders > 0.0:
        FR = allocated_orders / new_orders
        last_valid_FR = FR
    else:
        FR = float("nan")
        last_valid_FR = prev_last_valid_FR

    total_in_hold = stock_before_shipping - sale
    reserved_in_hold = reserved_after_shipping + accepted_orders
    available_in_hold = total_in_hold - reserved_in_hold

    return InventoryStepResult(
        stock_before_shipping=float(stock_before_shipping),
        sale=float(sale),
        reserved_after_shipping=float(reserved_after_shipping),
        available_before_orders=float(available_before_orders),
        lost_sales=float(lost_sales),
        accepted_orders=float(accepted_orders),
        allocated_orders=float(allocated_orders),
        FR=float(FR),
        last_valid_FR=float(last_valid_FR),
        total_in_hold=float(total_in_hold),
        reserved_in_hold=float(reserved_in_hold),
        available_in_hold=float(available_in_hold),
    )


def make_replenishment_decision(
    *,
    curr_total_in_hold: float,
    curr_reserved_in_hold: float,
    curr_available_in_hold: float,
    curr_last_valid_FR: float,
    scheduled_arrivals: Sequence[float],
    scenario_new_orders: Sequence[float],
    lead_time: int = 15,
    cover_weeks: int = 4,
    cancel_fr_threshold: float = 0.80,
) -> float:
    required_horizon = lead_time + cover_weeks - 1
    sim_total = float(curr_total_in_hold)
    sim_reserved = float(curr_reserved_in_hold)
    sim_available = float(curr_available_in_hold)
    sim_last_valid_FR = float(curr_last_valid_FR)

    for k in range(lead_time - 1):
        res = update_inventory_level(
            prev_total_in_hold=sim_total,
            prev_reserved_in_hold=sim_reserved,
            prev_available_in_hold=sim_available,
            prev_last_valid_FR=sim_last_valid_FR,
            X_arrive=scheduled_arrivals[k],
            new_orders=max(0.0, float(scenario_new_orders[k])),
            cancel_fr_threshold=cancel_fr_threshold,
        )
        sim_total = res.total_in_hold
        sim_reserved = res.reserved_in_hold
        sim_available = res.available_in_hold
        sim_last_valid_FR = res.last_valid_FR

    cover_slice = scenario_new_orders[lead_time - 1 : required_horizon]
    raw_cover_demand = float(sum(max(0.0, float(d)) for d in cover_slice))
    return float(max(0.0, raw_cover_demand - sim_available))


class LagrangianState:
    def __init__(self, cfg: RLReplenishmentConfig) -> None:
        self.cfg = cfg
        self.lambda_normal: float = cfg.lambda_normal_init
        self.lambda_important: float = cfg.lambda_important_init

    def get_lambda(self, is_important: int) -> float:
        return self.lambda_important if is_important == 1 else self.lambda_normal

    def update(
        self,
        mean_fr_normal: Optional[float],
        mean_fr_important: Optional[float],
    ) -> Dict[str, Optional[float]]:
        gap_normal = (
            (self.cfg.fr_target_normal - mean_fr_normal)
            if mean_fr_normal is not None
            else None
        )
        gap_important = (
            (self.cfg.fr_target_important - mean_fr_important)
            if mean_fr_important is not None
            else None
        )
        if gap_normal is not None:
            self.lambda_normal = float(
                np.clip(
                    self.lambda_normal
                    + self.cfg.lambda_lr * (gap_normal - self.cfg.fr_violation_tolerance_normal),
                    0.0,
                    self.cfg.lambda_max,
                )
            )
        if gap_important is not None:
            self.lambda_important = float(
                np.clip(
                    self.lambda_important
                    + self.cfg.lambda_lr * (gap_important - self.cfg.fr_violation_tolerance_important),
                    0.0,
                    self.cfg.lambda_max,
                )
            )
        return {
            "lambda_normal": self.lambda_normal,
            "lambda_important": self.lambda_important,
            "signed_gap_normal": gap_normal,
            "signed_gap_important": gap_important,
        }


def compute_price_scale(unit_value: float, median_log_price: float) -> float:
    denom = max(median_log_price, 1e-6)
    return float(np.log1p(max(0.0, unit_value)) / denom)


def compute_weekly_reward(
    *,
    available_in_hold: float,
    unit_value: float,
    is_important: int,
    new_orders: float,
    fr: float,
    lost_sales: float,
    baseline_weekly_demand: float,
    median_log_price: float,
    cfg: RLReplenishmentConfig,
    lagrangian: LagrangianState,
) -> Tuple[float, float, float]:
    demand_scale = max(float(baseline_weekly_demand), 1.0)
    excess_available = max(0.0, float(available_in_hold))
    inventory_capital_raw = float(unit_value) * excess_available

    price_scale = compute_price_scale(unit_value, median_log_price)
    inventory_cost_norm = (
        cfg.inventory_cost_weight
        * price_scale
        * (excess_available / (cfg.cover_weeks * demand_scale))
    )

    if lost_sales > 0.0:
        lost_sales_penalty_norm = cfg.lost_sales_weight * (
            cfg.lost_sales_fixed_penalty + (float(lost_sales) / demand_scale)
        )
    else:
        lost_sales_penalty_norm = 0.0

    fr_target = cfg.fr_target_important if is_important == 1 else cfg.fr_target_normal
    if new_orders > 0.0 and not math.isnan(fr):
        fr_violation = max(0.0, fr_target - float(fr))
    else:
        fr_violation = 0.0

    lam = lagrangian.get_lambda(is_important)
    reward = -(inventory_cost_norm + lost_sales_penalty_norm + lam * fr_violation)
    return float(reward), float(inventory_capital_raw), float(fr_violation)


class SingleSKUEnvironment:
    def __init__(
        self,
        sku: SKUTrainingRecord,
        start_idx: int,
        end_idx: int,
        cfg: RLReplenishmentConfig,
        median_log_price: float,
        lagrangian: LagrangianState,
    ) -> None:
        self.sku = sku
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.cfg = cfg
        self.median_log_price = float(median_log_price)
        self.lagrangian = lagrangian

        if start_idx < cfg.lookback_weeks:
            raise ValueError(
                f"start_idx ({start_idx}) must be >= lookback_weeks ({cfg.lookback_weeks}) for zero-padding observation."
            )
        hist_slice = sku.new_orders[start_idx - cfg.lookback_weeks : start_idx]
        self.baseline_weekly_demand = float(np.mean(hist_slice)) if len(hist_slice) > 0 else 0.0

        self.current_week_idx = start_idx
        self.total_in_hold = 0.0
        self.reserved_in_hold = 0.0
        self.available_in_hold = 0.0
        self.last_valid_FR = cfg.initial_last_valid_fr
        self.arrivals_schedule = np.zeros(
            len(sku.new_orders) + cfg.lead_time + cfg.cover_weeks + 2, dtype=np.float64
        )
        self.records: List[Dict[str, Any]] = []
        self.done = False

    def reset(self) -> Dict[str, Any]:
        self.total_in_hold = self.sku.init_total_in_hold
        self.reserved_in_hold = self.sku.init_reserved_in_hold
        self.available_in_hold = self.sku.init_available_in_hold
        self.last_valid_FR = self.cfg.initial_last_valid_fr

        self.arrivals_schedule = np.zeros(
            len(self.sku.new_orders) + self.cfg.lead_time + self.cfg.cover_weeks + 2,
            dtype=np.float64,
        )
        self.arrivals_schedule[self.start_idx : self.start_idx + self.cfg.lead_time] = (
            self.sku.init_pipeline
        )
        self.records = []
        self.done = False
        self.current_week_idx = self.start_idx
        self._settle_week(self.current_week_idx)
        return self._build_observation(self.current_week_idx)

    def _settle_week(self, t: int) -> Dict[str, Any]:
        real_new_orders = float(self.sku.new_orders[t])
        x_arrive_t = float(self.arrivals_schedule[t])

        inv_res = update_inventory_level(
            prev_total_in_hold=self.total_in_hold,
            prev_reserved_in_hold=self.reserved_in_hold,
            prev_available_in_hold=self.available_in_hold,
            prev_last_valid_FR=self.last_valid_FR,
            X_arrive=x_arrive_t,
            new_orders=real_new_orders,
            cancel_fr_threshold=self.cfg.cancel_fr_threshold,
        )
        self.total_in_hold = inv_res.total_in_hold
        self.reserved_in_hold = inv_res.reserved_in_hold
        self.available_in_hold = inv_res.available_in_hold
        self.last_valid_FR = inv_res.last_valid_FR

        reward, excess_cap, fr_viol = compute_weekly_reward(
            available_in_hold=self.available_in_hold,
            unit_value=self.sku.unit_value,
            is_important=self.sku.is_important,
            new_orders=real_new_orders,
            fr=inv_res.FR,
            lost_sales=inv_res.lost_sales,
            baseline_weekly_demand=self.baseline_weekly_demand,
            median_log_price=self.median_log_price,
            cfg=self.cfg,
            lagrangian=self.lagrangian,
        )
        row = {
            "sku_id": self.sku.sku_id,
            "week_idx": t,
            "week": self.sku.week_labels[t],
            "is_important": self.sku.is_important,
            "new_orders": real_new_orders,
            "lost_sales": inv_res.lost_sales,
            "FR": inv_res.FR,
            "available_in_hold": inv_res.available_in_hold,
            "X": 0.0,
            "reward": reward,
            "inventory_capital_excess": excess_cap,
            "fr_violation": fr_viol,
        }
        self.records.append(row)
        return row

    def _build_observation(self, week_idx: int) -> Dict[str, Any]:
        hist_end = week_idx + 1
        hist_start = hist_end - self.cfg.lookback_weeks
        hist_window = self.sku.new_orders[hist_start:hist_end].copy()
        return {
            "sku_id": self.sku.sku_id,
            "week_idx": week_idx,
            "week_label": self.sku.week_labels[week_idx],
            "is_important": self.sku.is_important,
            "unit_value": self.sku.unit_value,
            "hist_new_orders": hist_window,
            "pipeline_arrivals": self.arrivals_schedule[
                week_idx + 1 : week_idx + 1 + self.cfg.lead_time
            ].copy(),
            "total_in_hold": self.total_in_hold,
            "reserved_in_hold": self.reserved_in_hold,
            "available_in_hold": self.available_in_hold,
            "last_valid_FR": self.last_valid_FR,
        }

    def step_with_order(self, order_x_t: float) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        t = self.current_week_idx
        order_x_t = max(0.0, float(order_x_t))
        self.arrivals_schedule[t + self.cfg.lead_time] += order_x_t
        self.records[-1]["X"] = order_x_t

        next_t = t + 1
        if next_t > self.end_idx:
            self.done = True
            return self._build_observation(t), 0.0, True, self.records[-1]

        self.current_week_idx = next_t
        next_row = self._settle_week(next_t)
        self.done = next_t >= self.end_idx
        return self._build_observation(next_t), float(next_row["reward"]), self.done, next_row

    def step_with_scenario(
        self, scenario_new_orders: Sequence[float]
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        t = self.current_week_idx
        future_scheduled = self.arrivals_schedule[t + 1 : t + self.cfg.lead_time]
        order_x_t = make_replenishment_decision(
            curr_total_in_hold=self.total_in_hold,
            curr_reserved_in_hold=self.reserved_in_hold,
            curr_available_in_hold=self.available_in_hold,
            curr_last_valid_FR=self.last_valid_FR,
            scheduled_arrivals=future_scheduled,
            scenario_new_orders=scenario_new_orders,
            lead_time=self.cfg.lead_time,
            cover_weeks=self.cfg.cover_weeks,
            cancel_fr_threshold=self.cfg.cancel_fr_threshold,
        )
        return self.step_with_order(order_x_t)


# ---------------------------------------------------------------------------
# Policy network & feature extraction
# ---------------------------------------------------------------------------

def _iso_week_num(week_label: str) -> int:
    try:
        return int(week_label.split("-W")[1])
    except Exception:
        return 1


def extract_state_features(
    obs: Dict[str, Any],
    median_log_price: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    hist = np.asarray(obs["hist_new_orders"], dtype=np.float32)
    hist_mean = float(np.mean(hist)) if len(hist) > 0 else 0.0
    hist_std = float(np.std(hist)) if len(hist) > 0 else 0.0
    # Use actual hist_mean as demand_scale (0.0 for zero-demand SKUs so we never
    # hallucinate 1 unit/week demand on dormant high-price items).
    demand_scale = max(hist_mean, 0.0)
    safe_scale = max(demand_scale, 1e-2)

    log_denom = max(math.log1p(safe_scale), 0.1)
    ch_norm = np.clip(hist / safe_scale, 0.0, 20.0)
    ch_log = np.log1p(np.maximum(0.0, hist)) / log_denom
    ch_zero = (hist <= 0.0).astype(np.float32)
    ch_zscore = np.clip((hist - hist_mean) / (hist_std + 1e-2), -10.0, 10.0)
    seq_feat = np.stack([ch_norm, ch_log, ch_zero, ch_zscore], axis=-1).astype(np.float32)

    pipeline = np.asarray(obs["pipeline_arrivals"], dtype=np.float32)
    pipe_norm = np.log1p(np.maximum(0.0, pipeline)) / log_denom

    def _signed_log_norm(val: float) -> float:
        return float(math.copysign(math.log1p(abs(val)), val) / log_denom)

    price_scale = compute_price_scale(float(obs["unit_value"]), median_log_price)
    iso_w = _iso_week_num(str(obs["week_label"]))
    sin_w = math.sin(2.0 * math.pi * iso_w / 52.0)
    cos_w = math.cos(2.0 * math.pi * iso_w / 52.0)

    scalar_feats = np.array(
        [
            _signed_log_norm(float(obs["total_in_hold"])),
            _signed_log_norm(float(obs["reserved_in_hold"])),
            _signed_log_norm(float(obs["available_in_hold"])),
            float(obs["last_valid_FR"]),
            float(obs["is_important"]),
            float(price_scale),
            float(sin_w),
            float(cos_w),
        ],
        dtype=np.float32,
    )
    curr_feat = np.concatenate([pipe_norm, scalar_feats], axis=0).astype(np.float32)
    return seq_feat, curr_feat, demand_scale


def action_to_scenario_new_orders(
    action: np.ndarray,
    demand_scale: float,
    max_multiplier: float = 5.0,
) -> List[float]:
    a = np.asarray(action, dtype=np.float64)
    sig = 1.0 / (1.0 + np.exp(-np.clip(a, -20.0, 20.0)))
    scenario = np.maximum(0.0, demand_scale * max_multiplier * sig)
    return scenario.tolist()


class ScenarioActorCritic(nn.Module):
    """Decoupled Actor and Critic networks so large value-function MSE gradients
    never starve or corrupt the Actor policy gradients."""

    def __init__(
        self,
        seq_channels: int,
        curr_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        seq_encoder: str = "cnn",
        max_demand_multiplier: float = 5.0,
    ) -> None:
        super().__init__()
        self.seq_encoder_type = seq_encoder
        self.action_dim = action_dim
        self.max_demand_multiplier = float(max_demand_multiplier)

        def _make_seq_encoder() -> Tuple[nn.Module, int]:
            if seq_encoder == "cnn":
                net = nn.Sequential(
                    nn.Conv1d(seq_channels, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv1d(32, 64, kernel_size=3, padding=2, dilation=2),
                    nn.ReLU(),
                    nn.Conv1d(64, 64, kernel_size=3, padding=1),
                    nn.ReLU(),
                )
                return net, 128
            elif seq_encoder == "gru":
                net = nn.GRU(
                    input_size=seq_channels,
                    hidden_size=64,
                    num_layers=1,
                    batch_first=True,
                )
                return net, 64
            raise ValueError(f"Unknown seq_encoder: {seq_encoder}")

        # Separate Actor branch
        self.actor_seq_net, seq_out_dim = _make_seq_encoder()
        self.actor_curr_net = nn.Sequential(
            nn.Linear(curr_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.actor_fusion = nn.Sequential(
            nn.Linear(seq_out_dim + 64, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        init_bias = -math.log(max(self.max_demand_multiplier - 1.0, 1e-6))
        self.actor_mean_normal = nn.Linear(hidden_dim, action_dim)
        self.actor_mean_important = nn.Linear(hidden_dim, action_dim)
        for head in (self.actor_mean_normal, self.actor_mean_important):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, init_bias)
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -1.0))

        # Separate Critic branch
        self.critic_seq_net, _ = _make_seq_encoder()
        self.critic_curr_net = nn.Sequential(
            nn.Linear(curr_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.critic_fusion = nn.Sequential(
            nn.Linear(seq_out_dim + 64, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.critic_head = nn.Linear(hidden_dim, 1)

    def actor_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = [self.actor_log_std]
        for mod in (
            self.actor_seq_net,
            self.actor_curr_net,
            self.actor_fusion,
            self.actor_mean_normal,
            self.actor_mean_important,
        ):
            params.extend(mod.parameters())
        return params

    def critic_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for mod in (
            self.critic_seq_net,
            self.critic_curr_net,
            self.critic_fusion,
            self.critic_head,
        ):
            params.extend(mod.parameters())
        return params

    def _encode_branch(
        self,
        seq_net: nn.Module,
        curr_net: nn.Module,
        fusion: nn.Module,
        seq_x: torch.Tensor,
        curr_x: torch.Tensor,
    ) -> torch.Tensor:
        if self.seq_encoder_type == "cnn":
            h = seq_net(seq_x.transpose(1, 2))
            seq_emb = torch.cat([h.mean(dim=-1), h[:, :, -1]], dim=-1)
        else:
            _, h_n = seq_net(seq_x)
            seq_emb = h_n[-1]
        curr_emb = curr_net(curr_x)
        return fusion(torch.cat([seq_emb, curr_emb], dim=-1))

    def forward(
        self, seq_x: torch.Tensor, curr_x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        actor_feat = self._encode_branch(
            self.actor_seq_net, self.actor_curr_net, self.actor_fusion, seq_x, curr_x
        )
        critic_feat = self._encode_branch(
            self.critic_seq_net, self.critic_curr_net, self.critic_fusion, seq_x, curr_x
        )
        is_imp = (curr_x[:, -4] > 0.5).unsqueeze(-1)
        raw_mean = torch.where(
            is_imp,
            self.actor_mean_important(actor_feat),
            self.actor_mean_normal(actor_feat),
        )
        mean = -0.75 + 3.75 * torch.tanh((raw_mean + 0.75) / 3.75)
        log_std = torch.clamp(self.actor_log_std, -2.5, -0.5).expand_as(mean)
        value = self.critic_head(critic_feat).squeeze(-1)
        return mean, log_std, value

    def get_action_and_value(
        self,
        seq_x: torch.Tensor,
        curr_x: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std, value = self.forward(seq_x, curr_x)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().mean(dim=-1)
        return action, log_prob, entropy, value


# ---------------------------------------------------------------------------
# PPO-Lagrangian Trainer & Inference
# ---------------------------------------------------------------------------

def _split_train_val(
    records: List[SKUTrainingRecord],
    val_ratio: float,
    max_val_skus: int,
    seed: int,
) -> Tuple[List[SKUTrainingRecord], List[SKUTrainingRecord]]:
    if len(records) <= 3 or val_ratio <= 0.0:
        return records, records

    rng = np.random.default_rng(seed)
    imp = [r for r in records if r.is_important == 1]
    norm = [r for r in records if r.is_important == 0]

    val_list: List[SKUTrainingRecord] = []
    train_list: List[SKUTrainingRecord] = []

    for bucket in (imp, norm):
        if not bucket:
            continue
        idx = np.arange(len(bucket))
        rng.shuffle(idx)
        n_val = max(1, int(round(len(bucket) * val_ratio))) if len(bucket) >= 5 else 0
        val_idx = set(idx[:n_val].tolist())
        for i, rec in enumerate(bucket):
            if i in val_idx:
                val_list.append(rec)
            else:
                train_list.append(rec)

    if not val_list:
        val_list = train_list[: min(len(train_list), max(1, int(round(len(train_list) * val_ratio))))]
    if len(val_list) > max_val_skus:
        # Keep ALL important (PA) validation SKUs so PA FR is low-variance,
        # and subsample only the normal validation bucket to fit max_val_skus.
        val_imp = [r for r in val_list if r.is_important == 1]
        val_norm = [r for r in val_list if r.is_important == 0]
        n_norm_keep = max(1, max_val_skus - len(val_imp))
        if len(val_norm) > n_norm_keep:
            chosen = rng.choice(len(val_norm), size=n_norm_keep, replace=False)
            val_norm = [val_norm[int(i)] for i in chosen]
        val_list = val_imp + val_norm

    return train_list, val_list


def _evaluate_policy(
    policy: ScenarioActorCritic,
    skus: Sequence[SKUTrainingRecord],
    start_idx: int,
    end_idx: int,
    median_log_price: float,
    cfg: RLReplenishmentConfig,
    lagrangian: LagrangianState,
    device: torch.device,
) -> Dict[str, float]:
    policy.eval()
    if not skus:
        return {
            "val_excess_capital": 0.0,
            "val_lost_sales_units": 0.0,
            "val_mean_FR_normal": 1.0,
            "val_mean_FR_important": 1.0,
        }

    arrival_effective_start = start_idx + cfg.lead_time
    envs = [
        SingleSKUEnvironment(
            sku=sku,
            start_idx=start_idx,
            end_idx=end_idx,
            cfg=cfg,
            median_log_price=median_log_price,
            lagrangian=lagrangian,
        )
        for sku in skus
    ]
    obs_list = [env.reset() for env in envs]
    active = [not env.done for env in envs]

    while any(active):
        active_indices = [i for i, is_act in enumerate(active) if is_act]
        seq_batch = []
        curr_batch = []
        d_scales = []
        for i in active_indices:
            sf, cf, ds = extract_state_features(obs_list[i], median_log_price)
            seq_batch.append(sf)
            curr_batch.append(cf)
            d_scales.append(ds)

        seq_t = torch.from_numpy(np.asarray(seq_batch, dtype=np.float32)).to(device)
        curr_t = torch.from_numpy(np.asarray(curr_batch, dtype=np.float32)).to(device)
        with torch.no_grad():
            act_t, _, _, _ = policy.get_action_and_value(seq_t, curr_t, deterministic=True)
        act_np = act_t.cpu().numpy()

        for b_idx, i in enumerate(active_indices):
            scenario = action_to_scenario_new_orders(
                act_np[b_idx],
                d_scales[b_idx],
                max_multiplier=cfg.max_demand_multiplier,
            )
            next_obs, _, done, _ = envs[i].step_with_scenario(scenario)
            obs_list[i] = next_obs
            active[i] = not done

    total_excess_cap = 0.0
    total_lost_sales = 0.0
    fr_normal: List[float] = []
    fr_important: List[float] = []
    for sku, env in zip(skus, envs):
        for rec in env.records:
            if rec["week_idx"] < arrival_effective_start:
                continue
            total_excess_cap += float(rec["inventory_capital_excess"])
            total_lost_sales += float(rec["lost_sales"])
            if rec["new_orders"] > 0.0 and not math.isnan(rec["FR"]):
                if sku.is_important == 1:
                    fr_important.append(float(rec["FR"]))
                else:
                    fr_normal.append(float(rec["FR"]))

    return {
        "val_excess_capital": float(total_excess_cap),
        "val_lost_sales_units": float(total_lost_sales),
        "val_mean_FR_normal": float(np.mean(fr_normal)) if fr_normal else 1.0,
        "val_mean_FR_important": float(np.mean(fr_important)) if fr_important else 1.0,
    }


def _evaluate_company_formula(
    skus: Sequence[SKUTrainingRecord],
    start_idx: int,
    end_idx: int,
    median_log_price: float,
    cfg: RLReplenishmentConfig,
    lagrangian: LagrangianState,
) -> Dict[str, float]:
    """Evaluate the company's current replenishment formula on the exact same validation SKUs
    and 8-week arrival-effective window for apples-to-apples FR & excess capital comparison."""
    if not skus:
        return {
            "val_excess_capital": 0.0,
            "val_lost_sales_units": 0.0,
            "val_mean_FR_normal": 1.0,
            "val_mean_FR_important": 1.0,
        }

    arrival_effective_start = start_idx + cfg.lead_time
    total_excess_cap = 0.0
    total_lost_sales = 0.0
    fr_normal: List[float] = []
    fr_important: List[float] = []

    for sku in skus:
        env = SingleSKUEnvironment(
            sku=sku,
            start_idx=start_idx,
            end_idx=end_idx,
            cfg=cfg,
            median_log_price=median_log_price,
            lagrangian=lagrangian,
        )
        obs = env.reset()
        done = False
        while not done:
            week_idx = int(obs["week_idx"])
            hist = sku.new_orders[: week_idx + 1]
            order_x = _compute_company_formula_fallback(
                new_orders=hist,
                stock_grade=sku.stock_grade,
                inventory_months=sku.inventory_months,
                available_in_hold=float(obs["total_in_hold"]),
                pipeline_sum=float(np.sum(obs["pipeline_arrivals"])),
            )
            obs, _, done, _ = env.step_with_order(order_x)

        for rec in env.records:
            if rec["week_idx"] < arrival_effective_start:
                continue
            total_excess_cap += float(rec["inventory_capital_excess"])
            total_lost_sales += float(rec["lost_sales"])
            if rec["new_orders"] > 0.0 and not math.isnan(rec["FR"]):
                if sku.is_important == 1:
                    fr_important.append(float(rec["FR"]))
                else:
                    fr_normal.append(float(rec["FR"]))

    return {
        "val_excess_capital": float(total_excess_cap),
        "val_lost_sales_units": float(total_lost_sales),
        "val_mean_FR_normal": float(np.mean(fr_normal)) if fr_normal else 1.0,
        "val_mean_FR_important": float(np.mean(fr_important)) if fr_important else 1.0,
    }


def predict_next_week_orders(
    policy: ScenarioActorCritic,
    dataset: PreparedDataset,
    median_log_price: float,
    cfg: RLReplenishmentConfig,
    device: torch.device,
) -> pd.DataFrame:
    """Run deterministic batched inference on the latest state from File 2 for all eligible SKUs."""
    policy.eval()
    records = dataset.records
    latest_week_label = dataset.week_labels[-1]

    seq_batch: List[np.ndarray] = []
    curr_batch: List[np.ndarray] = []
    d_scales: List[float] = []

    for sku in records:
        obs = {
            "sku_id": sku.sku_id,
            "week_label": latest_week_label,
            "is_important": sku.is_important,
            "unit_value": sku.unit_value,
            "hist_new_orders": sku.new_orders[-cfg.lookback_weeks :],
            "pipeline_arrivals": sku.curr_pipeline,
            "total_in_hold": sku.curr_total_in_hold,
            "reserved_in_hold": sku.curr_reserved_in_hold,
            "available_in_hold": sku.curr_available_in_hold,
            "last_valid_FR": cfg.initial_last_valid_fr,
        }
        seq_f, curr_f, d_scale = extract_state_features(obs, median_log_price)
        seq_batch.append(seq_f)
        curr_batch.append(curr_f)
        d_scales.append(d_scale)

    seq_t = torch.from_numpy(np.asarray(seq_batch, dtype=np.float32)).to(device)
    curr_t = torch.from_numpy(np.asarray(curr_batch, dtype=np.float32)).to(device)

    actions_list: List[np.ndarray] = []
    batch_size = 512
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            act_t, _, _, _ = policy.get_action_and_value(
                seq_t[start : start + batch_size],
                curr_t[start : start + batch_size],
                deterministic=True,
            )
            actions_list.append(act_t.cpu().numpy())

    all_actions = np.concatenate(actions_list, axis=0) if actions_list else np.zeros((0, cfg.scenario_horizon))

    rows: List[Dict[str, Any]] = []
    for i, sku in enumerate(records):
        scenario = action_to_scenario_new_orders(
            all_actions[i],
            d_scales[i],
            max_multiplier=cfg.max_demand_multiplier,
        )
        rl_order_raw = make_replenishment_decision(
            curr_total_in_hold=sku.curr_total_in_hold,
            curr_reserved_in_hold=sku.curr_reserved_in_hold,
            curr_available_in_hold=sku.curr_available_in_hold,
            curr_last_valid_FR=cfg.initial_last_valid_fr,
            scheduled_arrivals=sku.curr_pipeline[: cfg.lead_time - 1],
            scenario_new_orders=scenario,
            lead_time=cfg.lead_time,
            cover_weeks=cfg.cover_weeks,
            cancel_fr_threshold=cfg.cancel_fr_threshold,
        )
        rl_order = round(max(0.0, rl_order_raw), 2)
        formula_order = round(max(0.0, sku.formula_order_qty), 2)
        diff = round(rl_order - formula_order, 2)
        diff_ratio = (diff / formula_order) if formula_order > 0 else np.nan
        unit_price = round(float(sku.unit_value), 4)
        formula_amt = round(formula_order * sku.unit_value, 2)
        rl_amt = round(rl_order * sku.unit_value, 2)
        amt_diff = round(rl_amt - formula_amt, 2)
        hist_32_mean = round(float(np.mean(sku.new_orders[-cfg.lookback_weeks :])), 2)

        rows.append(
            {
                "物料": sku.sku_id,
                "物料描述": sku.description,
                "产品组": sku.product_group,
                "产品组描述": sku.product_group_desc,
                "产品状态": sku.product_status,
                "库存等级": sku.stock_tier,
                "单价(USD)": unit_price,
                "公式算法下单量": formula_order,
                "新算法下单量": rl_order,
                "下单量差异(新-公式)": diff,
                "差异比例": diff_ratio,
                "公式算法下单金额(USD)": formula_amt,
                "新算法下单金额(USD)": rl_amt,
                "下单金额差异(USD)": amt_diff,
                "当前可用库存": round(sku.curr_available_in_hold, 2),
                "在途+在产": round(sku.curr_in_transit + sku.curr_in_production, 2),
                "观测窗口周均销量": hist_32_mean,
            }
        )

    pred_df = pd.DataFrame(rows)
    if not pred_df.empty:
        pred_df = pred_df.sort_values(
            by=["产品组", "公式算法下单量", "新算法下单量"],
            ascending=[True, False, False],
        ).reset_index(drop=True)
    return pred_df


def build_group_summary(pred_df: pd.DataFrame) -> pd.DataFrame:
    if pred_df.empty:
        return pd.DataFrame(
            columns=[
                "产品组",
                "产品组描述",
                "物料数",
                "公式算法下单量",
                "新算法下单量",
                "下单量差异(新-公式)",
                "差异比例",
                "公式算法下单金额(USD)",
                "新算法下单金额(USD)",
                "下单金额差异(USD)",
            ]
        )
    grouped = (
        pred_df.groupby(["产品组", "产品组描述"], as_index=False)
        .agg(
            物料数=("物料", "count"),
            公式算法下单量=("公式算法下单量", "sum"),
            新算法下单量=("新算法下单量", "sum"),
            公式算法下单金额=("公式算法下单金额(USD)", "sum"),
            新算法下单金额=("新算法下单金额(USD)", "sum"),
        )
        .rename(
            columns={
                "公式算法下单金额": "公式算法下单金额(USD)",
                "新算法下单金额": "新算法下单金额(USD)",
            }
        )
    )
    grouped["公式算法下单量"] = grouped["公式算法下单量"].round(2)
    grouped["新算法下单量"] = grouped["新算法下单量"].round(2)
    grouped["下单量差异(新-公式)"] = (grouped["新算法下单量"] - grouped["公式算法下单量"]).round(2)
    grouped["差异比例"] = np.where(
        grouped["公式算法下单量"] > 0,
        grouped["下单量差异(新-公式)"] / grouped["公式算法下单量"],
        np.nan,
    )
    grouped["公式算法下单金额(USD)"] = grouped["公式算法下单金额(USD)"].round(2)
    grouped["新算法下单金额(USD)"] = grouped["新算法下单金额(USD)"].round(2)
    grouped["下单金额差异(USD)"] = (
        grouped["新算法下单金额(USD)"] - grouped["公式算法下单金额(USD)"]
    ).round(2)
    return grouped[
        [
            "产品组",
            "产品组描述",
            "物料数",
            "公式算法下单量",
            "新算法下单量",
            "下单量差异(新-公式)",
            "差异比例",
            "公式算法下单金额(USD)",
            "新算法下单金额(USD)",
            "下单金额差异(USD)",
        ]
    ].sort_values(by="公式算法下单金额(USD)", ascending=False).reset_index(drop=True)


def train_and_predict(
    dataset: PreparedDataset,
    cfg: RLReplenishmentConfig,
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> TrainingAndPredictionResult:
    """Train PPO-Lagrangian with next-week reward and predict orders for all eligible SKUs."""
    if not dataset.records:
        raise ValueError("没有符合筛选条件（PARENT + NORMAL/PHASING OUT + 完整一年历史数据）的物料，无法训练。")

    cfg.lookback_weeks = dataset.window_plan.lookback_weeks
    t_start = time.perf_counter()
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    median_log_price = float(
        np.median(np.log1p(np.array([r.unit_value for r in dataset.records], dtype=np.float64)))
    )
    train_skus, val_skus = _split_train_val(
        dataset.records,
        val_ratio=cfg.val_ratio,
        max_val_skus=cfg.max_val_skus,
        seed=cfg.seed,
    )

    lagrangian = LagrangianState(cfg)
    policy = ScenarioActorCritic(
        seq_channels=4,
        curr_dim=cfg.lead_time + 8,
        action_dim=cfg.scenario_horizon,
        hidden_dim=cfg.hidden_dim,
        seq_encoder=cfg.seq_encoder,
        max_demand_multiplier=cfg.max_demand_multiplier,
    ).to(device)
    actor_params = policy.actor_parameters()
    critic_params = policy.critic_parameters()
    actor_optimizer = torch.optim.Adam(actor_params, lr=cfg.lr)
    critic_optimizer = torch.optim.Adam(critic_params, lr=cfg.lr * 3.0)

    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    best_feasible_cap = float("inf")
    best_infeasible_key = (float("inf"), float("inf"))
    has_feasible = False
    best_val_summary: Dict[str, Any] = {}
    logs: List[Dict[str, Any]] = []

    train_pa = [r for r in train_skus if r.is_important == 1]
    train_norm = [r for r in train_skus if r.is_important == 0]

    for it in range(1, cfg.num_iterations + 1):
        if cfg.skus_per_iter > 0 and cfg.skus_per_iter < len(train_skus):
            # Stratified sampling so PA important SKUs are consistently represented every iteration
            if train_pa and train_norm:
                pa_ratio = len(train_pa) / len(train_skus)
                n_pa = min(len(train_pa), max(4, int(round(cfg.skus_per_iter * pa_ratio))))
                n_norm = min(len(train_norm), max(1, cfg.skus_per_iter - n_pa))
                pa_idx = rng.choice(len(train_pa), size=n_pa, replace=False)
                norm_idx = rng.choice(len(train_norm), size=n_norm, replace=False)
                chosen_skus = [train_pa[int(i)] for i in pa_idx] + [train_norm[int(i)] for i in norm_idx]
            else:
                chosen_idx = rng.choice(len(train_skus), size=cfg.skus_per_iter, replace=False)
                chosen_skus = [train_skus[int(i)] for i in chosen_idx]
        else:
            chosen_skus = train_skus

        # --- Collect batched rollout (next-week reward, no pre-arrival zeroing) ---
        n_chosen = len(chosen_skus)
        envs = [
            SingleSKUEnvironment(
                sku=sku,
                start_idx=dataset.start_week_idx,
                end_idx=dataset.end_week_idx,
                cfg=cfg,
                median_log_price=median_log_price,
                lagrangian=lagrangian,
            )
            for sku in chosen_skus
        ]
        obs_list = [env.reset() for env in envs]
        active = [not env.done for env in envs]

        per_sku_seq: List[List[np.ndarray]] = [[] for _ in range(n_chosen)]
        per_sku_curr: List[List[np.ndarray]] = [[] for _ in range(n_chosen)]
        per_sku_act: List[List[np.ndarray]] = [[] for _ in range(n_chosen)]
        per_sku_logp: List[List[float]] = [[] for _ in range(n_chosen)]
        per_sku_val: List[List[float]] = [[] for _ in range(n_chosen)]
        per_sku_rew: List[List[float]] = [[] for _ in range(n_chosen)]
        per_sku_done: List[List[float]] = [[] for _ in range(n_chosen)]
        per_sku_mask: List[List[float]] = [[] for _ in range(n_chosen)]

        fr_normal_rollout: List[float] = []
        fr_important_rollout: List[float] = []
        ep_rewards = [0.0] * n_chosen
        arrival_eff_start = dataset.start_week_idx + cfg.lead_time

        policy.eval()
        while any(active):
            active_indices = [i for i, is_act in enumerate(active) if is_act]
            seq_batch = []
            curr_batch = []
            d_scales = []
            for i in active_indices:
                sf, cf, ds = extract_state_features(obs_list[i], median_log_price)
                seq_batch.append(sf)
                curr_batch.append(cf)
                d_scales.append(ds)

            seq_t = torch.from_numpy(np.asarray(seq_batch, dtype=np.float32)).to(device)
            curr_t = torch.from_numpy(np.asarray(curr_batch, dtype=np.float32)).to(device)
            with torch.no_grad():
                act_t, logp_t, _, val_t = policy.get_action_and_value(
                    seq_t, curr_t, deterministic=False
                )

            act_np = act_t.cpu().numpy()
            logp_np = logp_t.cpu().numpy()
            val_np = val_t.cpu().numpy()

            for b_idx, i in enumerate(active_indices):
                decision_week_idx = int(obs_list[i]["week_idx"])
                is_landed = (decision_week_idx + cfg.lead_time) <= dataset.end_week_idx
                scenario = action_to_scenario_new_orders(
                    act_np[b_idx],
                    d_scales[b_idx],
                    max_multiplier=cfg.max_demand_multiplier,
                )
                next_obs, reward, done, info = envs[i].step_with_scenario(scenario)
                step_reward = float(reward)

                per_sku_seq[i].append(seq_batch[b_idx])
                per_sku_curr[i].append(curr_batch[b_idx])
                per_sku_act[i].append(act_np[b_idx])
                per_sku_logp[i].append(float(logp_np[b_idx]))
                per_sku_val[i].append(float(val_np[b_idx]))
                per_sku_rew[i].append(step_reward)
                per_sku_done[i].append(1.0 if done else 0.0)
                per_sku_mask[i].append(1.0 if is_landed else 0.0)
                ep_rewards[i] += step_reward

                if (
                    info["week_idx"] >= arrival_eff_start
                    and info["new_orders"] > 0.0
                    and not math.isnan(info["FR"])
                ):
                    if chosen_skus[i].is_important == 1:
                        fr_important_rollout.append(float(info["FR"]))
                    else:
                        fr_normal_rollout.append(float(info["FR"]))

                obs_list[i] = next_obs
                active[i] = not done

        # Flatten episodes sequentially so GAE stays strictly per-episode
        seq_list: List[np.ndarray] = []
        curr_list: List[np.ndarray] = []
        act_list: List[np.ndarray] = []
        logp_list: List[float] = []
        val_list: List[float] = []
        rew_list: List[float] = []
        done_list: List[float] = []
        valid_mask_list: List[float] = []
        for i in range(n_chosen):
            seq_list.extend(per_sku_seq[i])
            curr_list.extend(per_sku_curr[i])
            act_list.extend(per_sku_act[i])
            logp_list.extend(per_sku_logp[i])
            val_list.extend(per_sku_val[i])
            rew_list.extend(per_sku_rew[i])
            done_list.extend(per_sku_done[i])
            valid_mask_list.extend(per_sku_mask[i])

        # Compute GAE
        n = len(rew_list)
        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            if done_list[t] > 0.5:
                next_val = 0.0
                gae = 0.0
            else:
                next_val = val_list[t + 1] if (t + 1) < n else 0.0
            delta = rew_list[t] + cfg.gamma * next_val - val_list[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * gae
            advantages[t] = gae
            returns[t] = gae + val_list[t]

        # --- PPO update ---
        policy.train()
        seq_t = torch.from_numpy(np.asarray(seq_list, dtype=np.float32)).to(device)
        curr_t = torch.from_numpy(np.asarray(curr_list, dtype=np.float32)).to(device)
        act_t = torch.from_numpy(np.asarray(act_list, dtype=np.float32)).to(device)
        old_logp_t = torch.from_numpy(np.asarray(logp_list, dtype=np.float32)).to(device)
        ret_t = torch.from_numpy(returns).to(device)
        adv_t = torch.from_numpy(advantages).to(device)

        if cfg.mask_unlanded_actions:
            mask_t = torch.from_numpy(np.asarray(valid_mask_list, dtype=np.float32)).to(device)
        else:
            mask_t = torch.ones_like(adv_t)

        valid_bool = mask_t > 0.5
        if torch.any(valid_bool):
            adv_t = (adv_t - adv_t[valid_bool].mean()) / (adv_t[valid_bool].std(unbiased=False) + 1e-8)
        else:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        # Scale minibatch size with rollout size (~8 minibatches/epoch) + KL early stopping
        # to prevent PPO policy overshoot when skus_per_iter is large (e.g. 192-512)
        mb_size = min(n, max(cfg.batch_size, n // 8))
        p_losses, v_losses, entropies = [], [], []
        kl_exceeded = False
        for _ in range(cfg.ppo_epochs):
            if kl_exceeded:
                break
            perm = torch.randperm(n, device=device)
            for start in range(0, n, mb_size):
                idx = perm[start : start + mb_size]
                _, new_logp, entropy, new_val = policy.get_action_and_value(
                    seq_t[idx], curr_t[idx], action=act_t[idx]
                )
                log_ratio = new_logp - old_logp_t[idx]
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[idx]
                per_step_policy_loss = -torch.min(surr1, surr2)
                m = mask_t[idx]
                m_sum = m.sum()
                if m_sum.item() > 0.0:
                    p_loss = (per_step_policy_loss * m).sum() / m_sum
                    ent_mean = (entropy * m).sum() / m_sum
                    approx_kl = (((ratio - 1.0) - log_ratio) * m).sum() / m_sum
                else:
                    p_loss = per_step_policy_loss.new_tensor(0.0)
                    ent_mean = entropy.new_tensor(0.0)
                    approx_kl = log_ratio.new_tensor(0.0)

                actor_loss = p_loss - cfg.entropy_coef * ent_mean
                v_loss = F.mse_loss(new_val, ret_t[idx])

                actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor_params, cfg.max_grad_norm)
                actor_optimizer.step()

                critic_optimizer.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic_params, cfg.max_grad_norm)
                critic_optimizer.step()

                p_losses.append(float(p_loss.item()))
                v_losses.append(float(v_loss.item()))
                entropies.append(float(ent_mean.item()))

                if cfg.target_kl > 0.0 and float(approx_kl.item()) > cfg.target_kl:
                    kl_exceeded = True
                    break

        mean_fr_norm = float(np.mean(fr_normal_rollout)) if fr_normal_rollout else None
        mean_fr_imp = float(np.mean(fr_important_rollout)) if fr_important_rollout else None
        lam_stats = lagrangian.update(mean_fr_norm, mean_fr_imp)

        log_row: Dict[str, Any] = {
            "iteration": it,
            "train_mean_ep_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
            "train_mean_FR_normal": mean_fr_norm,
            "train_mean_FR_important": mean_fr_imp,
            "lambda_normal": lam_stats["lambda_normal"],
            "lambda_important": lam_stats["lambda_important"],
            "policy_loss": float(np.mean(p_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
        }

        if it % cfg.eval_interval == 0 or it == cfg.num_iterations:
            val_summary = _evaluate_policy(
                policy=policy,
                skus=val_skus,
                start_idx=dataset.start_week_idx,
                end_idx=dataset.end_week_idx,
                median_log_price=median_log_price,
                cfg=cfg,
                lagrangian=lagrangian,
                device=device,
            )
            log_row.update(val_summary)

            gap_norm = max(0.0, cfg.fr_target_normal - val_summary["val_mean_FR_normal"])
            gap_pa = max(0.0, cfg.fr_target_important - val_summary["val_mean_FR_important"])
            is_feasible = (gap_norm <= 1e-9) and (gap_pa <= 1e-9)
            val_cap = val_summary["val_excess_capital"]

            improved = False
            if is_feasible:
                if (not has_feasible) or (val_cap < best_feasible_cap):
                    has_feasible = True
                    best_feasible_cap = val_cap
                    improved = True
            elif not has_feasible:
                key = (gap_norm + gap_pa, val_cap)
                if key < best_infeasible_key:
                    best_infeasible_key = key
                    improved = True

            if improved:
                best_val_summary = dict(val_summary)
                best_val_summary["best_iteration"] = it
                best_state_dict = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

        logs.append(log_row)
        if progress_callback is not None:
            progress_callback(it, cfg.num_iterations, log_row)

    if best_state_dict is not None:
        policy.load_state_dict(best_state_dict)

    company_val_summary = _evaluate_company_formula(
        skus=val_skus,
        start_idx=dataset.start_week_idx,
        end_idx=dataset.end_week_idx,
        median_log_price=median_log_price,
        cfg=cfg,
        lagrangian=lagrangian,
    )

    pred_df = predict_next_week_orders(
        policy=policy,
        dataset=dataset,
        median_log_price=median_log_price,
        cfg=cfg,
        device=device,
    )
    group_df = build_group_summary(pred_df)

    ckpt_buf = io.BytesIO()
    torch.save(
        {
            "policy_state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
            "lambda_normal": lagrangian.lambda_normal,
            "lambda_important": lagrangian.lambda_important,
            "median_log_price": median_log_price,
            "config": cfg,
            "best_val_summary": best_val_summary,
            "company_val_summary": company_val_summary,
        },
        ckpt_buf,
    )

    elapsed = time.perf_counter() - t_start
    return TrainingAndPredictionResult(
        predictions_df=pred_df,
        group_summary_df=group_df,
        training_log_df=pd.DataFrame(logs),
        best_val_summary=best_val_summary,
        company_val_summary=company_val_summary,
        diagnostics=dict(dataset.diagnostics),
        config=cfg,
        checkpoint_bytes=ckpt_buf.getvalue(),
        elapsed_sec=elapsed,
    )


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------

def export_rl_prediction_excel(result: TrainingAndPredictionResult) -> bytes:
    """Export predictions, product-group summary, and training metadata into a formatted .xlsx."""
    wb = openpyxl.Workbook()

    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    total_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    total_font = Font(bold=True, size=11)
    thin_side = Side(style="thin", color="D9D9D9")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    def _style_table(
        ws: Any,
        df: pd.DataFrame,
        percent_cols: set[str],
        int_cols: set[str],
        add_total_row: bool = False,
        total_sum_cols: Optional[set[str]] = None,
    ) -> None:
        cols = list(df.columns)
        ws.append(cols)
        for c_idx in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=c_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border

        for row_vals in df.itertuples(index=False, name=None):
            cleaned = [
                None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v
                for v in row_vals
            ]
            ws.append(cleaned)

        data_end_row = ws.max_row
        for r_idx in range(2, data_end_row + 1):
            for c_idx, col_name in enumerate(cols, start=1):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.border = cell_border
                if col_name in percent_cols and cell.value is not None:
                    cell.number_format = "0.00%"
                    cell.alignment = Alignment(horizontal="right")
                elif col_name in int_cols and cell.value is not None:
                    cell.number_format = "#,##0"
                    cell.alignment = Alignment(horizontal="right")
                elif isinstance(cell.value, (int, float)):
                    cell.number_format = "#,##0.00"
                    cell.alignment = Alignment(horizontal="right")

        if add_total_row and len(df) > 0 and total_sum_cols:
            total_row_idx = data_end_row + 1
            for c_idx, col_name in enumerate(cols, start=1):
                cell = ws.cell(row=total_row_idx, column=c_idx)
                cell.fill = total_fill
                cell.font = total_font
                cell.border = cell_border
                if c_idx == 1:
                    cell.value = "合计"
                elif col_name in total_sum_cols:
                    col_letter = get_column_letter(c_idx)
                    cell.value = f"=SUM({col_letter}2:{col_letter}{data_end_row})"
                    cell.number_format = "#,##0" if col_name in int_cols else "#,##0.00"
                    cell.alignment = Alignment(horizontal="right")
                elif col_name == "差异比例" and "公式算法下单量" in cols and "下单量差异(新-公式)" in cols:
                    f_col = get_column_letter(cols.index("公式算法下单量") + 1)
                    d_col = get_column_letter(cols.index("下单量差异(新-公式)") + 1)
                    cell.value = f"=IF({f_col}{total_row_idx}>0,{d_col}{total_row_idx}/{f_col}{total_row_idx},\"\")"
                    cell.number_format = "0.00%"
                    cell.alignment = Alignment(horizontal="right")

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{data_end_row}"

        for c_idx, col_name in enumerate(cols, start=1):
            max_len = len(str(col_name)) + 4
            for r_idx in range(2, min(ws.max_row, 200) + 1):
                val = ws.cell(row=r_idx, column=c_idx).value
                if val is not None:
                    max_len = max(max_len, min(len(str(val)) + 3, 42))
            ws.column_dimensions[get_column_letter(c_idx)].width = max(12, min(max_len + 2, 42))

    # Sheet 1: 补货预测汇总
    ws1 = wb.active
    ws1.title = "补货预测汇总"
    _style_table(
        ws1,
        result.predictions_df,
        percent_cols={"差异比例"},
        int_cols=set(),
        add_total_row=True,
        total_sum_cols={
            "公式算法下单量",
            "新算法下单量",
            "下单量差异(新-公式)",
            "公式算法下单金额(USD)",
            "新算法下单金额(USD)",
            "下单金额差异(USD)",
            "当前可用库存",
            "在途+在产",
        },
    )

    # Sheet 2: 产品组汇总
    ws2 = wb.create_sheet(title="产品组汇总")
    _style_table(
        ws2,
        result.group_summary_df,
        percent_cols={"差异比例"},
        int_cols={"物料数"},
        add_total_row=True,
        total_sum_cols={
            "物料数",
            "公式算法下单量",
            "新算法下单量",
            "下单量差异(新-公式)",
            "公式算法下单金额(USD)",
            "新算法下单金额(USD)",
            "下单金额差异(USD)",
        },
    )

    # Sheet 3: 训练摘要与参数
    ws3 = wb.create_sheet(title="训练摘要与参数")
    summary_rows: List[Tuple[str, Any]] = [
        ("导出时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("训练与预测总耗时(秒)", round(result.elapsed_sec, 2)),
        ("Reward计算口径", "从下单后下一周(t+1)开始计算"),
    ]
    for k, v in result.diagnostics.items():
        summary_rows.append((str(k), v))
    summary_rows.extend(
        [
            ("序列编码器", result.config.seq_encoder),
            ("训练迭代轮数", result.config.num_iterations),
            ("每轮采样SKU数", result.config.skus_per_iter),
            ("历史窗口(lookback_weeks)", result.config.lookback_weeks),
            ("海运周期(lead_time)", result.config.lead_time),
            ("到货覆盖周数(cover_weeks)", result.config.cover_weeks),
            ("需求倍数上限(M)", result.config.max_demand_multiplier),
            ("普通SKU目标FR", result.config.fr_target_normal),
            ("重要(PA)SKU目标FR", result.config.fr_target_important),
            ("随机种子", result.config.seed),
        ]
    )
    for k, v in result.best_val_summary.items():
        summary_rows.append((f"最终RL模型(验证集8周)_{k}", round(v, 4) if isinstance(v, float) else v))
    for k, v in result.company_val_summary.items():
        summary_rows.append((f"公司公式基线(验证集8周)_{k}", round(v, 4) if isinstance(v, float) else v))

    summary_df = pd.DataFrame(summary_rows, columns=["项目", "数值"])
    _style_table(ws3, summary_df, percent_cols=set(), int_cols=set(), add_total_row=False)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
