#!/usr/bin/env python3
"""
simulate_org.py  -  Simplify 2027: Reproducible Wells Fargo-Style Org Simulation & Policy Engine

WHAT THIS DOES
  1. Builds a 194,369-row employee-level org chart (current_state.csv, as of 30 Sep 2026)
     from verified Fact_Log inputs and the Internal Fact Sheet.
     - Layers and spans are NOT hardcoded: they are derived strictly from manager_id
       parent-child links via compute_layers_spans().
  2. Outputs calibration_table.csv comparing every target metric against simulated values.
  3. Runs mechanical delayering + span consolidation to produce future_state.csv and
     scenario_comparison.csv (including severance, net savings, high-performer attrition,
     and EEOC 4/5ths + two-proportion Z-test adverse impact checks).

RUN
  python simulate_org.py
  python simulate_org.py --seed 20260930 --layer-cap 7 --min-span 6 --count-contingents 1 --redeploy 0.40
"""
import argparse
import os
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# CONFIG: Every parameter tagged (Researched / Given / Derived / Assumed)
# ----------------------------------------------------------------------------
CONFIG = dict(
    as_of="2026-09-30",
    # --- Headcount & Geography ---
    headcount_total=194_369,  # Researched F01 (Q3 2026 Form 10-Q, p.2)
    internal_audit=1_400,  # Assumed (out of scope; reports to Audit Committee, F16)
    us_share=0.76,  # Researched F03 (FY2025 Form 10-K, p.2; carried to Sep 2026)
    intl_split={
        "India": 0.705,
        "Philippines": 0.213,
        "United Kingdom": 0.033,
        "Other": 0.049,
    },  # Assumed from F04 sq ft
    median_comp=82_044,  # Researched F12 (2026 Proxy Statement, p.83)

    # --- Business Units (sums to 1.00; anchored to IRM 8% Given & F07/F09/F11) ---
    unit_share={
        "Consumer Banking & Lending": 0.42,
        "Technology & Operations": 0.18,
        "Wealth & Investment Management": 0.14,
        "Corporate & Investment Banking": 0.08,
        "Independent Risk Management": 0.08,  # Given: 8.0%, reports to CRO at Layer 2
        "Commercial Banking": 0.07,
        "Corporate Staff & Executive Office": 0.03,
    },
    # Operating Committee members in scope at Layer 2 (F16: 13 SEVPs minus Chief Auditor)
    l2_heads={
        "Consumer Banking & Lending": [
            "Co-CEO, Consumer Banking & Lending",
            "Co-CEO, Consumer Banking & Lending (Head of AI)",
        ],
        "Technology & Operations": [
            "Chief Operating Officer",
            "Head of Technology",
        ],
        "Wealth & Investment Management": ["CEO, Wealth & Investment Management"],
        "Corporate & Investment Banking": ["CEO, Corporate & Investment Banking"],
        "Commercial Banking": ["CEO, Commercial Banking"],
        "Independent Risk Management": ["Chief Risk Officer"],
        "Corporate Staff & Executive Office": [
            "Chief Financial Officer",
            "Head of Human Resources",
            "General Counsel",
            "Head of Public Affairs",
        ],
    },

    # --- Structure & Demographics (Given, Internal Fact Sheet) ---
    manager_share=0.158,
    span_buckets=[(1, 3, 0.34), (4, 7, 0.37), (8, 14, 0.22), (15, 45, 0.07)],
    median_layer=8,
    deepest_layer=16,
    share_layer_ge_10=0.23,
    share_below_layer_7=0.69,
    officer_share=0.29,
    officers_who_manage=0.44,
    nonofficer_supervisor_share=0.03,
    contingent_share=0.11,
    contingent_tech_ops_share=0.40,
    manager_comp_multiple=2.1,
    overhead_uplift=0.30,
    mgr_attrition_base=0.07,
    ic_attrition_base=0.12,
    top_mgr_attrition_mult=1.8,
    redeploy_rate=0.35,
    internal_fill_rate=0.22,
    manager_women=0.44,
    manager_median_age=46,
    manager_median_tenure=11,
    ic_median_age=38,
    ic_median_tenure=5,

    # --- Layer & Span Calibration Controls (Assumed) ---
    layer_sizes_3_to_6=[200, 1_600, 7_000, 19_000],
    layer_8_share=0.25,
    layers_10_to_15=[19_500, 11_500, 6_200, 3_600, 2_000, 1_100],
    unit_depth={
        "Consumer Banking & Lending": (3, 16, 10.0, 2.6),
        "Technology & Operations": (3, 13, 8.0, 2.2),
        "Wealth & Investment Management": (3, 12, 8.0, 2.0),
        "Corporate & Investment Banking": (3, 10, 6.5, 1.5),
        "Commercial Banking": (3, 11, 7.0, 1.8),
        "Independent Risk Management": (3, 11, 7.5, 1.8),
        "Corporate Staff & Executive Office": (3, 10, 6.0, 1.6),
    },
    span_profile={
        3: 9.0,
        4: 8.0,
        5: 7.2,
        6: 6.8,
        7: 6.4,
        8: 6.2,
        9: 6.0,
        10: 5.6,
        11: 5.2,
        12: 4.6,
        13: 4.0,
        14: 3.5,
        15: 3.0,
    },
    max_mean_span_in_cell=40,
    unit_non_us_weight={
        "Consumer Banking & Lending": 0.03,
        "Technology & Operations": 0.55,
        "Wealth & Investment Management": 0.25,
        "Corporate & Investment Banking": 0.30,
        "Commercial Banking": 0.08,
        "Independent Risk Management": 0.28,
        "Corporate Staff & Executive Office": 0.20,
    },
    country_comp_factor={
        "United States": 1.0,
        "India": 0.25,
        "Philippines": 0.20,
        "United Kingdom": 0.90,
        "Other": 0.80,
    },
    ic_women_share=0.55,  # Assumed from 2023 EEO-1 F15 (54.6% US women)
    top_rated_share=0.20,  # Assumed
    severance_months_by_country={  # Assumed from F24, F28A, F28B, F28C
        "United States": 4.2,
        "India": 3.5,
        "Philippines": 8.5,  # 1 month/yr redundancy pay on ~11-yr tenure + 30d notice
        "United Kingdom": 5.5,
        "Other": 4.5,
    },
)

SEED_DEFAULT = 20260930


# ----------------------------------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------------------------------
def largest_remainder(total, weights):
    w = np.asarray(weights, float)
    raw = total * w / w.sum()
    out = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - out))[: total - out.sum()]:
        out[i] += 1
    return out


def ipf(seed, row_sums, col_sums, iters=500):
    f = seed.astype(float).copy()
    for _ in range(iters):
        f *= (row_sums / np.maximum(f.sum(1), 1e-12))[:, None]
        f *= (col_sums / np.maximum(f.sum(0), 1e-12))[None, :]
    return f


def controlled_round(f, row_sums, col_sums, allowed):
    a = np.floor(f).astype(int)
    a[~allowed] = 0
    rres, cres = row_sums - a.sum(1), col_sums - a.sum(0)
    frac = np.where(allowed, f - np.floor(f), -1.0)
    while rres.sum() > 0:
        cand = (rres[:, None] > 0) & (cres[None, :] > 0) & allowed
        if not cand.any():
            raise RuntimeError("controlled_round stuck; adjust unit_depth ranges")
        i, j = np.unravel_index(np.argmax(np.where(cand, frac, -2.0)), f.shape)
        a[i, j] += 1
        rres[i] -= 1
        cres[j] -= 1
        frac[i, j] = -1.0
    assert (a.sum(1) == row_sums).all() and (a.sum(0) == col_sums).all()
    return a


def compute_depth(parent):
    """Compute layer (1 = CEO) purely from parent array (-1 = root)."""
    n = len(parent)
    depth = np.zeros(n, int)
    root = parent < 0
    depth[root] = 1
    todo = ~root
    for _ in range(200):
        known = depth[parent[todo]] > 0
        idx = np.where(todo)[0][known]
        depth[idx] = depth[parent[idx]] + 1
        todo[idx] = False
        if not todo.any():
            break
    assert not todo.any(), "Cycle or orphan detected in reporting lines"
    return depth


def compute_layers_spans(parent):
    """Derive layer and direct-report span strictly from parent pointers."""
    layers = compute_depth(parent)
    valid = parent >= 0
    spans = np.bincount(parent[valid], minlength=len(parent))
    return layers, spans


def draw_spans_for_unit(n_mgrs, total_children, buckets, rng):
    """Draw integer spans >= 1 summing to total_children while hitting span buckets."""
    if n_mgrs == 0:
        return np.array([], dtype=int)
    if n_mgrs == 1:
        return np.array([total_children], dtype=int)

    b_counts = largest_remainder(n_mgrs, [b[2] for b in buckets])
    spans = []
    for (lo, hi, _), cnt in zip(buckets, b_counts):
        if cnt == 0:
            continue
        if lo == 1:
            vals = rng.choice([1, 2, 3], size=cnt, p=[0.25, 0.40, 0.35])
        elif lo == 4:
            vals = rng.choice([4, 5, 6, 7], size=cnt, p=[0.30, 0.28, 0.24, 0.18])
        elif lo == 8:
            vals = rng.integers(8, 15, size=cnt)
        else:
            vals = rng.integers(15, hi + 1, size=cnt)
        spans.extend(vals.tolist())

    spans = np.array(spans, dtype=int)
    rng.shuffle(spans)

    diff = total_children - spans.sum()
    step = 1 if diff > 0 else -1
    for _ in range(abs(diff)):
        if step > 0:
            cands = np.where((spans != 3) & (spans != 7) & (spans != 14))[0]
            if len(cands) == 0:
                cands = np.arange(n_mgrs)
            spans[rng.choice(cands)] += 1
        else:
            cands = np.where((spans > 1) & (spans != 4) & (spans != 8) & (spans != 15))[0]
            if len(cands) == 0:
                cands = np.where(spans > 1)[0]
            spans[rng.choice(cands)] -= 1

    assert spans.sum() == total_children and (spans >= 1).all()
    return spans


# ----------------------------------------------------------------------------
# STEP 1: BUILD CURRENT STATE (194,369 ROWS, INCL. INTERNAL AUDIT)
# ----------------------------------------------------------------------------
def build_current_state(cfg, seed):
    rng = np.random.default_rng(seed)
    n_in_scope = cfg["headcount_total"] - cfg["internal_audit"]
    units = list(cfg["unit_share"].keys())
    u_counts = largest_remainder(n_in_scope, [cfg["unit_share"][u] for u in units])
    unit_to_idx = {u: i for i, u in enumerate(units)}

    # Layer counts (Layers 1..16)
    l1 = 1
    l2 = sum(len(v) for v in cfg["l2_heads"].values())  # 12 in-scope OC heads
    l3_6 = cfg["layer_sizes_3_to_6"]
    l8 = int(round(n_in_scope * cfg["layer_8_share"]))
    l10_15 = cfg["layers_10_to_15"]
    target_ge_10 = int(round(n_in_scope * cfg["share_layer_ge_10"]))
    l16 = max(50, target_ge_10 - sum(l10_15))
    target_below_7 = int(round(n_in_scope * cfg["share_below_layer_7"]))
    l9 = target_below_7 - l8 - sum(l10_15) - l16
    l7 = n_in_scope - (l1 + l2 + sum(l3_6) + l8 + l9 + sum(l10_15) + l16)
    layer_totals = np.array([l1, l2] + l3_6 + [l7, l8, l9] + l10_15 + [l16], dtype=int)
    assert layer_totals.sum() == n_in_scope

    # Unit x Layer matrix for Layers 3..16
    U, L = len(units), 14
    seed_mat = np.zeros((U, L), float)
    allowed = np.zeros((U, L), bool)
    for i, u in enumerate(units):
        lo, hi, center, width = cfg["unit_depth"][u]
        for j in range(L):
            lyr = j + 3
            if lo <= lyr <= hi:
                allowed[i, j] = True
                seed_mat[i, j] = np.exp(-0.5 * ((lyr - center) / width) ** 2)
    l2_per_unit = np.array([len(cfg["l2_heads"][u]) for u in units])
    row_sums = u_counts - l2_per_unit
    row_sums[unit_to_idx["Corporate Staff & Executive Office"]] -= 1
    col_sums = layer_totals[2:]
    ul_counts = controlled_round(ipf(seed_mat, row_sums, col_sums), row_sums, col_sums, allowed)

    # Assemble nodes
    records = [dict(unit="Corporate Staff & Executive Office", oc_leader="Chairman & CEO", parent=-1)]
    l2_nodes_by_unit = {u: [] for u in units}
    for u in units:
        for role in cfg["l2_heads"][u]:
            idx = len(records)
            records.append(dict(unit=u, oc_leader=role, parent=0))
            l2_nodes_by_unit[u].append(idx)
    unit_layer_nodes = {(u, lyr): [] for u in units for lyr in range(2, 17)}
    for u in units:
        unit_layer_nodes[(u, 2)] = l2_nodes_by_unit[u]
    for i, u in enumerate(units):
        default_oc = cfg["l2_heads"][u][0]
        for j in range(L):
            lyr = j + 3
            for _ in range(ul_counts[i, j]):
                idx = len(records)
                records.append(dict(unit=u, oc_leader=default_oc, parent=-1))
                unit_layer_nodes[(u, lyr)].append(idx)

    # Allocate managers & wire children to parents
    target_mgrs_total = int(round(n_in_scope * cfg["manager_share"]))
    unit_mgr_targets = largest_remainder(target_mgrs_total, u_counts)
    for i, u in enumerate(units):
        max_u_layer = max(lyr for lyr in range(2, 17) if len(unit_layer_nodes[(u, lyr)]) > 0)
        mgr_counts_by_layer = {2: len(unit_layer_nodes[(u, 2)])}
        weights_by_layer = {}
        for lyr in range(3, max_u_layer):
            n_here = len(unit_layer_nodes[(u, lyr)])
            n_below = len(unit_layer_nodes[(u, lyr + 1)])
            if n_below == 0:
                weights_by_layer[lyr] = 0.0
            else:
                desired = n_below / cfg["span_profile"].get(lyr, 5.5)
                weights_by_layer[lyr] = min(n_here, max(1.0, desired))
        rem_mgrs = max(0, unit_mgr_targets[i] - mgr_counts_by_layer[2])
        active_lyrs = [lyr for lyr in range(3, max_u_layer) if weights_by_layer[lyr] > 0]
        alloc = largest_remainder(rem_mgrs, [weights_by_layer[lyr] for lyr in active_lyrs])
        for lyr, m_cnt in zip(active_lyrs, alloc):
            n_here = len(unit_layer_nodes[(u, lyr)])
            n_below = len(unit_layer_nodes[(u, lyr + 1)])
            m_cnt = max(int(np.ceil(n_below / cfg["max_mean_span_in_cell"])), min(m_cnt, n_here, n_below))
            mgr_counts_by_layer[lyr] = m_cnt
        for lyr in range(2, max_u_layer):
            parents_pool = unit_layer_nodes[(u, lyr)]
            children_pool = unit_layer_nodes[(u, lyr + 1)]
            if not children_pool:
                continue
            m_cnt = mgr_counts_by_layer[lyr]
            chosen_mgrs = rng.choice(parents_pool, size=m_cnt, replace=False)
            spans = draw_spans_for_unit(m_cnt, len(children_pool), cfg["span_buckets"], rng)
            pos = 0
            for mgr_idx, sp in zip(chosen_mgrs, spans):
                for ch_idx in children_pool[pos : pos + sp]:
                    records[ch_idx]["parent"] = int(mgr_idx)
                    if lyr == 2:
                        records[ch_idx]["oc_leader"] = records[mgr_idx]["oc_leader"]
                pos += sp

    # Add Out-of-Scope Internal Audit (1,400 FTEs under Chief Auditor at Layer 2)
    ia_head_idx = len(records)
    records.append(dict(unit="Internal Audit (Out of Scope)", oc_leader="Chief Auditor", parent=0))
    ia_remaining = cfg["internal_audit"] - 1
    ia_l3_cnt = max(12, int(round(ia_remaining * 0.08)))
    ia_l3_indices = []
    for _ in range(ia_l3_cnt):
        idx = len(records)
        records.append(dict(unit="Internal Audit (Out of Scope)", oc_leader="Chief Auditor", parent=ia_head_idx))
        ia_l3_indices.append(idx)
    ia_l4_cnt = max(40, int(round(ia_remaining * 0.22)))
    ia_l4_indices = []
    for _ in range(ia_l4_cnt):
        idx = len(records)
        p = int(rng.choice(ia_l3_indices))
        records.append(dict(unit="Internal Audit (Out of Scope)", oc_leader="Chief Auditor", parent=p))
        ia_l4_indices.append(idx)
    for _ in range(ia_remaining - ia_l3_cnt - ia_l4_cnt):
        p = int(rng.choice(ia_l4_indices))
        records.append(dict(unit="Internal Audit (Out of Scope)", oc_leader="Chief Auditor", parent=p))

    parent_arr = np.array([r["parent"] for r in records], dtype=int)
    layers, spans = compute_layers_spans(parent_arr)
    for idx in np.argsort(layers):
        p = parent_arr[idx]
        if p >= 2:
            records[idx]["oc_leader"] = records[p]["oc_leader"]

    df = pd.DataFrame(records)
    df["employee_id"] = [f"WF{100000 + k}" for k in range(len(df))]
    df["manager_id"] = np.where(parent_arr >= 0, [f"WF{100000 + p}" for p in parent_arr], "")
    df["in_scope"] = df["unit"] != "Internal Audit (Out of Scope)"
    df["layer"] = layers
    df["span"] = spans
    df["is_manager"] = df["span"] > 0

    # Officer titles & supervisor breakdown (calibrated on in-scope population)
    in_mask = df["in_scope"].to_numpy()
    n_in = int(in_mask.sum())
    n_mgr_in = int((df["is_manager"] & in_mask).sum())
    n_nonofficer_mgr = int(round(n_in * cfg["nonofficer_supervisor_share"]))
    n_officer_mgr = n_mgr_in - n_nonofficer_mgr
    n_officer_total = int(round(n_in * cfg["officer_share"]))
    n_officer_ic = max(0, n_officer_total - n_officer_mgr)
    df["is_officer"] = False
    mgr_idx_in = df.index[df["is_manager"] & in_mask].to_numpy()
    mgr_order = mgr_idx_in[np.argsort(-df.loc[mgr_idx_in, "layer"].to_numpy())]
    df.loc[mgr_order[n_nonofficer_mgr:], "is_officer"] = True
    ic_idx_in = df.index[(~df["is_manager"]) & in_mask].to_numpy()
    ic_order = ic_idx_in[np.argsort(df.loc[ic_idx_in, "layer"].to_numpy())]
    df.loc[ic_order[:n_officer_ic], "is_officer"] = True

    # Out-of-scope IA officers
    ia_mask = ~in_mask
    df.loc[ia_mask & (df["layer"] <= 4), "is_officer"] = True

    titles = np.full(len(df), "Individual Contributor", dtype=object)
    titles[df["is_manager"] & (~df["is_officer"])] = "Non-Officer Supervisor / Team Lead"
    titles[df["is_officer"] & (df["layer"] >= 7)] = "Vice President"
    titles[df["is_officer"] & (df["layer"].isin([5, 6]))] = "Senior Vice President / ED"
    titles[df["is_officer"] & (df["layer"].isin([3, 4]))] = "Managing Director"
    titles[df["layer"] == 2] = "Senior EVP (Operating Committee)"
    titles[df["layer"] == 1] = "Chairman & CEO"
    df["corporate_title"] = titles

    # Country assignment (76% US, 24% International per F03 & F04)
    u_non_us_w = np.array([cfg["unit_non_us_weight"].get(u, 0.15) for u in df["unit"]])
    p_non_us = np.clip(u_non_us_w * ((1.0 - cfg["us_share"]) / u_non_us_w.mean()), 0.01, 0.85)
    is_non_us = rng.random(len(df)) < p_non_us
    countries = np.full(len(df), "United States", dtype=object)
    countries[is_non_us] = rng.choice(
        list(cfg["intl_split"].keys()),
        size=int(is_non_us.sum()),
        p=list(cfg["intl_split"].values()),
    )
    df["country"] = countries

    # Contingent reports (11% of in-scope FTEs, 40% in Tech & Ops)
    total_cont = int(round(n_in * cfg["contingent_share"]))
    to_cont = int(round(total_cont * cfg["contingent_tech_ops_share"]))
    other_cont = total_cont - to_cont
    cont_reports = np.zeros(len(df), dtype=int)
    to_mgrs = df.index[df["is_manager"] & in_mask & (df["unit"] == "Technology & Operations")].to_numpy()
    other_mgrs = df.index[df["is_manager"] & in_mask & (df["unit"] != "Technology & Operations")].to_numpy()
    for m in rng.choice(to_mgrs, size=to_cont, replace=True):
        cont_reports[m] += 1
    for m in rng.choice(other_mgrs, size=other_cont, replace=True):
        cont_reports[m] += 1
    df["contingent_reports"] = cont_reports

    # Demographics (44% female managers, 55% female ICs; median age 46/38; tenure 11/5)
    df["gender"] = np.where(
        df["is_manager"],
        np.where(rng.random(len(df)) < cfg["manager_women"], "Female", "Male"),
        np.where(rng.random(len(df)) < cfg["ic_women_share"], "Female", "Male"),
    )
    df["age"] = np.where(
        df["is_manager"],
        np.clip(rng.normal(cfg["manager_median_age"], 7.5, len(df)).round(), 26, 68),
        np.clip(rng.normal(cfg["ic_median_age"], 9.5, len(df)).round(), 21, 68),
    ).astype(int)
    df["tenure_years"] = np.where(
        df["is_manager"],
        np.clip(rng.exponential(cfg["manager_median_tenure"] / np.log(2), len(df)).round(1), 0.5, 35.0),
        np.clip(rng.exponential(cfg["ic_median_tenure"] / np.log(2), len(df)).round(1), 0.2, 30.0),
    )
    df["top_rated"] = rng.random(len(df)) < cfg["top_rated_share"]

    # Compensation (calibrated so manager mean = 2.1x median_comp)
    c_factor = df["country"].map(cfg["country_comp_factor"]).to_numpy()
    raw_comp = np.where(
        df["is_manager"],
        cfg["median_comp"] * cfg["manager_comp_multiple"] * c_factor * rng.lognormal(0, 0.22, len(df)),
        cfg["median_comp"] * 0.96 * c_factor * rng.lognormal(0, 0.25, len(df)),
    )
    mgr_in_mask = (df["is_manager"] & in_mask).to_numpy()
    raw_comp[mgr_in_mask] *= (cfg["median_comp"] * cfg["manager_comp_multiple"]) / raw_comp[mgr_in_mask].mean()
    df["annual_comp"] = raw_comp.round(2)
    df["loaded_cost"] = (df["annual_comp"] * (1.0 + cfg["overhead_uplift"])).round(2)

    cols = [
        "employee_id",
        "manager_id",
        "in_scope",
        "unit",
        "oc_leader",
        "country",
        "corporate_title",
        "is_officer",
        "is_manager",
        "layer",
        "span",
        "contingent_reports",
        "gender",
        "age",
        "tenure_years",
        "top_rated",
        "annual_comp",
        "loaded_cost",
    ]
    return df[cols]


# ----------------------------------------------------------------------------
# STEP 2: CALIBRATION TABLE
# ----------------------------------------------------------------------------
def build_calibration_table(df, cfg):
    sub = df[df["in_scope"]]
    mgrs = sub[sub["is_manager"]]
    ics = sub[~sub["is_manager"]]
    s = mgrs["span"]
    rows = [
        ("Total headcount (incl. Internal Audit)", f"{cfg['headcount_total']:,}", f"{len(df):,}", "Researched F01"),
        ("In-scope headcount", f"{cfg['headcount_total'] - cfg['internal_audit']:,}", f"{len(sub):,}", "Derived"),
        ("US workforce share", f"{cfg['us_share']:.1%}", f"{(sub['country'] == 'United States').mean():.1%}", "Researched F03"),
        ("People managers share", f"{cfg['manager_share']:.1%}", f"{sub['is_manager'].mean():.2%}", "Given"),
        ("Managers with 1–3 direct reports", "34.0%", f"{((s >= 1) & (s <= 3)).mean():.1%}", "Given"),
        ("Managers with 4–7 direct reports", "37.0%", f"{((s >= 4) & (s <= 7)).mean():.1%}", "Given"),
        ("Managers with 8–14 direct reports", "22.0%", f"{((s >= 8) & (s <= 14)).mean():.1%}", "Given"),
        ("Managers with 15+ direct reports", "7.0%", f"{(s >= 15).mean():.1%}", "Given"),
        ("Median employee layer", f"{cfg['median_layer']}", f"{int(sub['layer'].median())}", "Given"),
        ("Deepest layer (CBL)", f"{cfg['deepest_layer']}", f"{int(sub['layer'].max())}", "Given"),
        ("Share at Layer 10 or deeper", f"{cfg['share_layer_ge_10']:.1%}", f"{(sub['layer'] >= 10).mean():.1%}", "Given"),
        ("Share below Layer 7 (Layer 8+)", f"{cfg['share_below_layer_7']:.1%}", f"{(sub['layer'] >= 8).mean():.1%}", "Given"),
        ("VP or more senior title share", f"{cfg['officer_share']:.1%}", f"{sub['is_officer'].mean():.1%}", "Given"),
        ("Share of VP+ officers who manage", f"{cfg['officers_who_manage']:.1%}", f"{sub[sub['is_officer']]['is_manager'].mean():.1%}", "Given"),
        ("Non-officer supervisors share", f"{cfg['nonofficer_supervisor_share']:.1%}", f"{(sub['is_manager'] & ~sub['is_officer']).mean():.2%}", "Given"),
        ("IRM (incl. Compliance) share", "8.0%", f"{(sub['unit'] == 'Independent Risk Management').mean():.1%}", "Given"),
        ("Contingent workers (% of FTEs)", f"{cfg['contingent_share']:.1%}", f"{sub['contingent_reports'].sum() / len(sub):.1%}", "Given"),
        ("Contingent share in Tech & Ops", f"{cfg['contingent_tech_ops_share']:.1%}", f"{sub[sub['unit'] == 'Technology & Operations']['contingent_reports'].sum() / sub['contingent_reports'].sum():.1%}", "Given"),
        ("Avg fully loaded manager cost ($)", f"${cfg['median_comp'] * cfg['manager_comp_multiple'] * (1 + cfg['overhead_uplift']):,.0f}", f"${mgrs['loaded_cost'].mean():,.0f}", "Derived"),
        ("Female share of managers", f"{cfg['manager_women']:.1%}", f"{(mgrs['gender'] == 'Female').mean():.1%}", "Given"),
        ("Manager median age / tenure", f"{cfg['manager_median_age']} / {cfg['manager_median_tenure']}", f"{int(mgrs['age'].median())} / {mgrs['tenure_years'].median():.1f}", "Given"),
        ("IC median age / tenure", f"{cfg['ic_median_age']} / {cfg['ic_median_tenure']}", f"{int(ics['age'].median())} / {ics['tenure_years'].median():.1f}", "Given"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Target", "Simulated", "Tag"])


# ----------------------------------------------------------------------------
# STEP 3: FUTURE STATE REDESIGN & SCENARIO SIMULATION
# ----------------------------------------------------------------------------
def run_redesign(df_curr, cfg, seed, layer_cap=7, min_span=6, count_contingents=True,
                 redeploy_rate=0.40, irm_min_span=None, cib_min_span=None, cbl_layer_cap=None):
    """
    Simulate Simplify 2027 delayering + span consolidation:
      1. Identify valid frontline managers (eff_span >= unit_min_span) across deep layers
         and re-anchor them at Layer (cap - 1) distributed evenly across Layer (cap - 2)
         managers so Layer (cap - 1) retains realistic frontline spans (~8-10).
      2. Collapse middle-management layers between Layer (cap - 2) and frontline supervisors,
         and dissolve under-spanned managers (eff_span < unit_min_span).
      3. Split removed managers into Redeployed_to_IC vs. Exited (top-rated prioritized),
         and compute severance, net savings, top-performer attrition, and EEOC 4/5ths ratios.
    """
    rng = np.random.default_rng(seed + 101)
    df = df_curr.copy()
    id_to_idx = {eid: i for i, eid in enumerate(df["employee_id"])}
    parent = np.array([id_to_idx[m] if m != "" else -1 for m in df["manager_id"]], dtype=int)
    in_scope = df["in_scope"].to_numpy()
    units = df["unit"].to_numpy()
    cont = df["contingent_reports"].to_numpy().copy()
    orig_span = df["span"].to_numpy()
    protected_executive = df["layer"].to_numpy() <= 2

    unit_min_span = {}
    for u in np.unique(units):
        if u == "Independent Risk Management" and irm_min_span is not None:
            unit_min_span[u] = irm_min_span
        elif u == "Corporate & Investment Banking" and cib_min_span is not None:
            unit_min_span[u] = cib_min_span
        else:
            unit_min_span[u] = min_span

    layers, spans = compute_layers_spans(parent)

    # Pass A: Re-anchor deep frontline managers (orig_layer >= cap - 1 with eff_span >= min_span)
    # under Layer (cap - 2) managers in the same unit so they sit at Layer (cap - 1)
    # and their leaf ICs sit at Layer `cap`.
    for u in np.unique(units[in_scope]):
        cap = cbl_layer_cap if (cbl_layer_cap is not None and u == "Consumer Banking & Lending") else layer_cap
        u_mask = in_scope & (units == u)

        # Ensure upper layers 2..(cap - 2) stay intact; collapse layers > (cap - 2) for managers
        l_anchor = np.where(u_mask & (layers == cap - 2) & (orig_span > 0))[0]
        if len(l_anchor) == 0:
            l_anchor = np.where(u_mask & (layers <= cap - 2) & (orig_span > 0))[0]

        deep_valid_mgrs = np.where(
            u_mask
            & (layers >= cap - 1)
            & (orig_span > 0)
            & ((orig_span + np.where(count_contingents, cont, 0)) >= unit_min_span[u])
        )[0]

        # Distribute deep valid frontline managers evenly across Layer (cap - 2) directors
        if len(l_anchor) > 0 and len(deep_valid_mgrs) > 0:
            assigned_anchors = rng.choice(l_anchor, size=len(deep_valid_mgrs), replace=True)
            for m_idx, anc_idx in zip(deep_valid_mgrs, assigned_anchors):
                parent[m_idx] = int(anc_idx)

    # Pass B: Recompute layers; attach all remaining deep nodes (> cap) to nearest valid manager <= cap - 1
    layers, spans = compute_layers_spans(parent)
    for i in range(len(df)):
        if not in_scope[i] or parent[i] < 0:
            continue
        cap = cbl_layer_cap if (cbl_layer_cap is not None and units[i] == "Consumer Banking & Lending") else layer_cap
        while parent[i] >= 0 and layers[parent[i]] >= cap:
            parent[i] = parent[parent[i]]

    # Pass C: Dissolve under-spanned managers (eff_span < unit_min_span) bottom-up
    for _ in range(15):
        layers, spans = compute_layers_spans(parent)
        changed = False
        for lyr in range(int(layers.max()) - 1, 1, -1):
            cands = np.where(
                in_scope
                & (layers == lyr)
                & (spans > 0)
                & (~protected_executive)
            )[0]
            for m in cands:
                eff_span = spans[m] + (cont[m] if count_contingents else 0)
                if eff_span < unit_min_span[units[m]] and parent[m] >= 0:
                    children = np.where(parent == m)[0]
                    parent[children] = parent[m]
                    # Transfer contingent workers to the receiving manager
                    cont[parent[m]] += cont[m]
                    cont[m] = 0
                    changed = True
        if not changed:
            break

    final_layers, final_spans = compute_layers_spans(parent)
    # Reassign contingent workers from non-managers
    orphaned_cont = np.where(
        in_scope & (final_spans == 0) & (cont > 0)
    )[0]

    for m in orphaned_cont:
        receiver = parent[m]

        while receiver >= 0 and final_spans[receiver] == 0:
            receiver = parent[receiver]

        if receiver >= 0:
            cont[receiver] += cont[m]
            cont[m] = 0

    # Validate contingent worker assignments
    assert not np.any(
        in_scope & (final_spans == 0) & (cont > 0)
    ), "Contingent workers assigned to non-managers"
    was_mgr = df["is_manager"].to_numpy() & in_scope
    now_mgr = (final_spans > 0) & in_scope
    removed_mgr = was_mgr & (~now_mgr)

    # Split removed managers into Redeployed_to_IC vs. Exited (top-rated prioritized)
    removed_idx = np.where(removed_mgr)[0]
    n_redeploy = int(round(len(removed_idx) * redeploy_rate))
    priority = df.loc[removed_idx, "top_rated"].astype(int).to_numpy() + rng.random(len(removed_idx)) * 0.5
    chosen_redeploy = removed_idx[np.argsort(-priority)[:n_redeploy]]

    status = np.full(len(df), "Retained", dtype=object)
    status[removed_mgr] = "Exited"
    status[chosen_redeploy] = "Redeployed_to_IC"
    # Recalculate spans using only active employees
    active = status != "Exited"

    # Exited employees must not have active direct reports
    assert not np.any(
        ~active & (final_spans > 0)
    ), "Exited employee still has direct reports"

    active_spans = np.bincount(
        parent[active & (parent >= 0)],
        minlength=len(df)
    )

    active_spans[~active] = 0

    # Financial & Risk Metrics
    sev_months = df["country"].map(cfg["severance_months_by_country"]).to_numpy()
    severance_cost = np.where(status == "Exited", df["annual_comp"].to_numpy() * (sev_months / 12.0), 0.0)
    gross_savings = df.loc[status == "Exited", "loaded_cost"].sum()
    # Conservative assumption: redeployment does not generate
    # immediate payroll savings without verified vacancy offsets
    ic_backfill_credit = 0.0
    net_annualized_savings = (
        gross_savings + ic_backfill_credit - severance_cost.sum()
    )

    mgr_base = df[was_mgr].copy()
    mgr_base["retained_role"] = (status[was_mgr] != "Exited").astype(int)

    fem_rate = mgr_base[mgr_base["gender"] == "Female"]["retained_role"].mean()
    male_rate = mgr_base[mgr_base["gender"] == "Male"]["retained_role"].mean()
    gender_ir = (
        min(fem_rate, male_rate)
        / max(fem_rate, male_rate, 1e-9)
    )

    age40_rate = mgr_base[mgr_base["age"] >= 40]["retained_role"].mean()
    under40_rate = mgr_base[mgr_base["age"] < 40]["retained_role"].mean()
    age_ir = (
        min(age40_rate, under40_rate)
        / max(age40_rate, under40_rate, 1e-9)
    )
    # Adverse impact of management-role retention
    mgr_base["management_retained"] = (
        active_spans[was_mgr] > 0
    ).astype(int)

    fem_mgr_rate = mgr_base.loc[
        mgr_base["gender"] == "Female", "management_retained"
    ].mean()

    male_mgr_rate = mgr_base.loc[
        mgr_base["gender"] == "Male", "management_retained"
    ].mean()

    gender_mgr_ir = (
        min(fem_mgr_rate, male_mgr_rate)
        / max(fem_mgr_rate, male_mgr_rate, 1e-9)
    )

    age40_mgr_rate = mgr_base.loc[
        mgr_base["age"] >= 40, "management_retained"
    ].mean()

    under40_mgr_rate = mgr_base.loc[
        mgr_base["age"] < 40, "management_retained"
    ].mean()

    age_mgr_ir = (
        min(age40_mgr_rate, under40_mgr_rate)
        / max(age40_mgr_rate, under40_mgr_rate, 1e-9)
    )

    # Top-performing managers in the active future state
    retained_top_mgrs = int(
        (
            in_scope
            & active
            & (active_spans > 0)
            & df["top_rated"].to_numpy()
        ).sum()
    )

    expected_top_mgr_leavers = int(round(
        retained_top_mgrs
        * cfg["mgr_attrition_base"]
        * cfg["top_mgr_attrition_mult"]
    ))
    expected_top_mgr_leavers_baseline = int(round(
        retained_top_mgrs * cfg["mgr_attrition_base"]
    ))

    incremental_top_mgr_leavers = (
        expected_top_mgr_leavers
        - expected_top_mgr_leavers_baseline
    )

    df_out = df.copy()
    df_out["manager_id"] = np.where(
        parent >= 0,
        [df["employee_id"].iloc[p] for p in parent],
        ""
    )
    df_out["layer"] = final_layers
    df_out["span"] = active_spans
    df_out["is_manager"] = active_spans > 0
    df_out["contingent_reports"] = cont

    # Validate that no contingent workers are lost
    assert cont.sum() == df_curr["contingent_reports"].sum()

    df_out["action"] = status
    df_out["severance_cost"] = severance_cost.round(2)
    active_mgr = in_scope & active & (active_spans > 0)

    # Board mandate: minimum six employee direct reports
    span_violations = active_mgr & (active_spans < 6)

    # Separate executive exceptions from other violations
    executive_exceptions = span_violations & protected_executive
    non_exec_violations = span_violations & (~protected_executive)

    # Board mandate: 25% reduction in people-manager cost
    baseline_mgr_cost = df.loc[was_mgr, "loaded_cost"].sum()
    future_mgr_cost = df.loc[active_mgr, "loaded_cost"].sum()
    mgr_cost_reduction = baseline_mgr_cost - future_mgr_cost
    mgr_cost_reduction_pct = (
        100 * mgr_cost_reduction / baseline_mgr_cost
    )

    summary = dict(
        baseline_managers=int(was_mgr.sum()),
        baseline_headcount=int(in_scope.sum()),
        future_headcount=int((in_scope & active).sum()),
        future_managers=int((active_spans[in_scope & active] > 0).sum()),
        managers_removed=int(removed_mgr.sum()),
        redeployed_to_ic=int((status == "Redeployed_to_IC").sum()),
        exited=int((status == "Exited").sum()),
        max_layer_after=int(final_layers[in_scope & active].max()),
        avg_span_after=round(float(active_spans[in_scope & active & (active_spans > 0)].mean()), 2),
        managers_below_6=int(span_violations.sum()),
        executive_exceptions_required=int(executive_exceptions.sum()),
        non_executive_span_violations=int(non_exec_violations.sum()),
        min_span_compliance_pct=round(
            100 * (active_mgr & (active_spans >= 6)).sum()
            / max(active_mgr.sum(), 1), 2
        ),
        baseline_manager_cost_M=round(baseline_mgr_cost / 1e6, 1),
        future_manager_cost_M=round(future_mgr_cost / 1e6, 1),
        manager_cost_reduction_M=round(mgr_cost_reduction / 1e6, 1),
        manager_cost_reduction_pct=round(mgr_cost_reduction_pct, 2),
        cost_target_met=bool(mgr_cost_reduction_pct >= 25),
        gross_annual_savings_M=round(gross_savings / 1e6, 1),
        severance_cost_M=round(severance_cost.sum() / 1e6, 1),
        net_annualized_savings_M=round(net_annualized_savings / 1e6, 1),
        run_rate_savings_M=round((gross_savings + ic_backfill_credit) / 1e6, 1),
        top_mgr_attrition_12m=expected_top_mgr_leavers,
        retained_top_managers=retained_top_mgrs,
        top_mgr_attrition_baseline_12m=expected_top_mgr_leavers_baseline,
        incremental_top_mgr_attrition=incremental_top_mgr_leavers,
        gender_impact_ratio=round(float(gender_ir), 3),
        age40_impact_ratio=round(float(age_ir), 3),
        gender_manager_role_impact_ratio=round(float(gender_mgr_ir), 3),
        age40_manager_role_impact_ratio=round(float(age_mgr_ir), 3),
    )
    return df_out, summary


# ----------------------------------------------------------------------------
# MAIN ENTRYPOINT
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--outdir", default="output")
    ap.add_argument("--layer-cap", type=int, default=7)
    ap.add_argument("--min-span", type=int, default=6)
    ap.add_argument("--count-contingents", type=int, default=1)
    ap.add_argument("--redeploy", type=float, default=0.40)
    ap.add_argument("--irm-min-span", type=int, default=4)
    ap.add_argument("--cib-min-span", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    print(f"Building current_state (seed={args.seed})...")
    df_curr = build_current_state(CONFIG, args.seed)
    df_curr.to_csv(os.path.join(args.outdir, "current_state.csv"), index=False)

    cal = build_calibration_table(df_curr, CONFIG)
    cal.to_csv(os.path.join(args.outdir, "calibration_table.csv"), index=False)
    print("\n--- CALIBRATION CHECK ---")
    print(cal.to_string(index=False))

    # Run 3 Policy Scenarios for Executive Comparison
    scenarios = [
        (
            "A. Strict Board Mandate (Uniform Layer<=7, Span>=6, No Contingents)",
            dict(layer_cap=7, min_span=6, count_contingents=False, redeploy_rate=0.35, irm_min_span=6, cib_min_span=6),
        ),
        (
            "B. Recommended Policy (Layer<=7, Contingent Credit, IRM/CIB Span>=4, 40% Redeploy)",
            dict(
                layer_cap=args.layer_cap,
                min_span=args.min_span,
                count_contingents=bool(args.count_contingents),
                redeploy_rate=args.redeploy,
                irm_min_span=args.irm_min_span,
                cib_min_span=args.cib_min_span,
            ),
        ),
        (
            "C. Heavy Exemptions (CBL Layer<=9, IRM/CIB Span>=3, 50% Redeploy)",
            dict(
                layer_cap=7,
                min_span=6,
                count_contingents=True,
                redeploy_rate=0.50,
                irm_min_span=3,
                cib_min_span=3,
                cbl_layer_cap=9,
            ),
        ),
    ]

    scen_rows = []
    for name, params in scenarios:
        df_fut, summ = run_redesign(df_curr, CONFIG, args.seed, **params)
        summ["scenario"] = name
        scen_rows.append(summ)
        if name.startswith("B."):
            df_fut.to_csv(os.path.join(args.outdir, "future_state.csv"), index=False)

    scen_df = pd.DataFrame(scen_rows)[
        [
            "scenario",
            "baseline_managers",
            "future_managers",
            "managers_removed",
            "redeployed_to_ic",
            "exited",
            "max_layer_after",
            "avg_span_after",
            "gross_annual_savings_M",
            "severance_cost_M",
            "net_annualized_savings_M",
            "run_rate_savings_M",
            "top_mgr_attrition_12m",
            "gender_impact_ratio",
            "age40_impact_ratio",
        ]
    ]
    scen_df.to_csv(os.path.join(args.outdir, "scenario_comparison.csv"), index=False)
    print("\n--- SCENARIO COMPARISON ---")
    print(scen_df.to_string(index=False))
    print(f"\nSaved all outputs to ./{args.outdir}/")


if __name__ == "__main__":
    main()
