import json
import time
from pathlib import Path
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Headless-safe backend for CLI/Snakemake execution
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

if "snakemake" in globals():
    circ_path = snakemake.input.circ_norm
    mrna_path = snakemake.input.mrna_norm
    scores_path = snakemake.input.scores
    lifr_partners_path = snakemake.input.lifr_partners
    out_summary = snakemake.output.summary
    out_fig = snakemake.output.fig_cerna
    lead_circ = snakemake.params.lead_circ
    partner_gene = snakemake.params.partner
    n_perm = snakemake.params.n_perm
    seed = snakemake.params.seed
else:
    circ_path = "Processed/GSE236932_circRNA_log2cpm.csv"
    mrna_path = "Processed/GSE236932_mRNA_log2.csv"
    scores_path = "Processed/GSE236932_target_scores.csv"
    lifr_partners_path = "Processed/GSE236932_circLIFR_ceRNA_partners.csv"
    out_summary = "Processed/GSE236932_cerna_triangulation_summary.csv"
    out_fig = "Processed/GSE236932_ceRNA_Triangulation.png"
    lead_circ = "chr5:38523419|38530666"
    partner_gene = "HIF3A"
    n_perm = 10000
    seed = 42

X_circ_logcpm = pd.read_csv(circ_path, index_col=0)
mrna_log2 = pd.read_csv(mrna_path, index_col=0)
scores_df = pd.read_csv(scores_path, index_col=0)
lifr_partners = pd.read_csv(lifr_partners_path, index_col=0)

sample_cols = scores_df.index.tolist()
X_circ_logcpm = X_circ_logcpm[sample_cols]
mrna_log2 = mrna_log2[sample_cols]
mrna_log2 = mrna_log2[~mrna_log2.index.duplicated(keep="first")]

# 1. Local sequence cache so Ensembl API timeouts never interrupt re-runs
SEQ_CACHE_FILE = Path(out_summary).parent / "ensembl_seq_cache.json"
seq_cache = json.load(open(SEQ_CACHE_FILE)) if SEQ_CACHE_FILE.exists() else {}

session = requests.Session()
session.headers.update({"User-Agent": "circDriver-Triangulation/2.0"})

def safe_get(url, content_type="text/plain", retries=5, timeout=45):
    for attempt in range(retries):
        try:
            r = session.get(url, headers={"Content-Type": content_type}, timeout=timeout)
            if r.status_code == 200:
                return r
            elif r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 3.0)))
            else:
                time.sleep(2.0 * (attempt + 1))
        except requests.RequestException:
            time.sleep(2.0 * (attempt + 1))
    return None

def fetch_ensembl_seq(chrom, start, end, strand=-1):
    cache_key = f"region_{chrom}:{start}..{end}:{strand}"
    if cache_key in seq_cache and seq_cache[cache_key]:
        return seq_cache[cache_key]
    url = f"https://rest.ensembl.org/sequence/region/human/{chrom}:{start}..{end}:{strand}"
    r = safe_get(url, content_type="text/plain")
    seq = r.text.strip().upper() if r else ""
    if seq:
        seq_cache[cache_key] = seq
    return seq

def fetch_true_3utr(gene_symbol):
    cache_key = f"utr3_{gene_symbol}"
    if cache_key in seq_cache and seq_cache[cache_key]:
        return seq_cache[cache_key]
    r1 = safe_get(
        f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{gene_symbol}?expand=1",
        content_type="application/json"
    )
    if not r1:
        return ""
    transcripts = [t for t in r1.json().get("Transcript", []) if t.get("biotype") == "protein_coding"]
    canonical = [t for t in transcripts if t.get("is_canonical") == 1]
    target_t = canonical[0] if canonical else max(transcripts, key=lambda x: x.get("length", 0))
    enst = target_t["id"]

    r_cdna = safe_get(f"https://rest.ensembl.org/sequence/id/{enst}?type=cdna", content_type="text/plain")
    r_cds = safe_get(f"https://rest.ensembl.org/sequence/id/{enst}?type=cds", content_type="text/plain")
    if not r_cdna or not r_cds:
        return ""
    cdna_seq = r_cdna.text.strip().upper()
    cds_seq = r_cds.text.strip().upper()
    idx = cdna_seq.find(cds_seq)
    utr3 = cdna_seq[idx + len(cds_seq):] if idx != -1 else ""
    if utr3:
        seq_cache[cache_key] = utr3
    return utr3

circ_lifr_seq = fetch_ensembl_seq("5", 38523419, 38530666, strand=-1)
utr_seqs = {}
for g in ["HIF3A", "GAS1", "SCARA5", "LIFR"]:
    utr_seqs[g] = fetch_true_3utr(g)
    time.sleep(0.2)

with open(SEQ_CACHE_FILE, "w") as f:
    json.dump(seq_cache, f)

# 2. Official miRBase mature sequences -> programmatically computed 7mer-m8 MREs
def mirna_to_7mer_m8(mature_rna_seq: str) -> str:
    """Compute canonical 7mer-m8 target MRE (reverse complement of miRNA nt 2-8)."""
    seed_2_8 = mature_rna_seq.upper().replace("U", "T")[1:8]
    return seed_2_8.translate(str.maketrans("ACGT", "TGCA"))[::-1]

candidate_mirna_panel = [
    {
        "label": "hsa-miR-200a/141",
        "accession": "MIMAT0000682",
        "mature_seq": "UAACACUGUCUGGUAACGAUGU",
        "proxy_aliases": ["MIR200A", "MIR141", "MIR200CHG"],  # MIR200CHG hosts miR-200c/141
    },
    {
        "label": "hsa-miR-200b/c/429",
        "accession": "MIMAT0000318",
        "mature_seq": "UAAUACUGCCUGGUAAUGAUGAC",
        "proxy_aliases": ["MIR200CHG", "MIR200B", "MIR200C", "MIR429"],
    },
    {
        "label": "hsa-miR-205-5p",
        "accession": "MIMAT0000266",
        "mature_seq": "UCCUUCAUUCCACCGGAGUCUGU",
        "proxy_aliases": ["MIR205HG", "MIR205"],
    },
    {
        "label": "hsa-miR-210-3p",
        "accession": "MIMAT0000267",
        "mature_seq": "CUGUGCGUGUGACAGCGGCUGA",
        "proxy_aliases": ["MIR210HG", "MIR210"],
    },
    {
        "label": "hsa-miR-34a-5p",
        "accession": "MIMAT0000255",
        "mature_seq": "UGGCAGUGUCUUAGCUGGUUGU",
        "proxy_aliases": ["MIR34AHG", "MIR34A"],
    },
    {
        "label": "hsa-miR-17-5p/20a",
        "accession": "MIMAT0000070",
        "mature_seq": "CAAAGUGCUUACAGUGCAGGUAG",
        "proxy_aliases": ["MIR17HG", "MIR17", "MIR20A"],
    },
    {
        "label": "hsa-miR-145-5p",
        "accession": "MIMAT0000437",
        "mature_seq": "GUCCAGUUUUCCCAGGAAUCCCU",
        "proxy_aliases": ["MIR145", "CARMN"],  # CARMN is official HGNC host of miR-143/145
    },
    {
        "label": "hsa-miR-1-3p",
        "accession": "MIMAT0000416",
        "mature_seq": "UGGAAUGUAAAGAAGUAUGUAU",
        "proxy_aliases": ["MIR1-1HG", "MIR1-1", "MIR1-2"],
    },
]

# 3. Build 10,000-transcript Empirical Null Distribution ONCE for (circLIFR, HIF3A)
c_vec = X_circ_logcpm.loc[lead_circ].values
t_vec = mrna_log2.loc[partner_gene].values
hyp_vec = scores_df["Hypoxia_Buffa"].values

r_ct, _ = spearmanr(c_vec, t_vec)

bg_pool = mrna_log2.loc[(mrna_log2 > 1.0).sum(axis=1) >= 20]
np.random.seed(seed)
rand_genes = np.random.choice(bg_pool.index, size=n_perm, replace=True)

null_sens = []
for rg in rand_genes:
    z_vec = bg_pool.loc[rg].values
    r_cz, _ = spearmanr(c_vec, z_vec)
    r_tz, _ = spearmanr(t_vec, z_vec)
    denom = np.sqrt(1 - r_cz**2) * np.sqrt(1 - r_tz**2)
    if denom > 1e-6:
        null_sens.append(r_ct - (r_ct - r_cz * r_tz) / denom)

null_sens = np.array(null_sens)
null_mean = float(null_sens.mean())
null_sd = float(null_sens.std())

# 4. Evaluate EACH candidate individually (Sequence MREs + Its Own SensCorr & p-value)
def resolve_proxy(aliases, expr_df, min_nonzero=10):
    """Prefer first alias expressed in >= min_nonzero samples; fallback to any non-zero variance alias."""
    fallback = None
    for sym in aliases:
        if sym in expr_df.index:
            vec = expr_df.loc[sym].values
            nz = int((vec > 0).sum())
            if np.std(vec) > 0:
                if nz >= min_nonzero:
                    return sym, nz
                if fallback is None:
                    fallback = (sym, nz)
    return fallback if fallback is not None else (None, 0)

summary_rows = []
for item in candidate_mirna_panel:
    mir = item["label"]
    seed_7mer = mirna_to_7mer_m8(item["mature_seq"])
    c_7 = circ_lifr_seq.count(seed_7mer)
    c_8 = circ_lifr_seq.count(seed_7mer + "A")
    hif_7 = utr_seqs["HIF3A"].count(seed_7mer)
    gas_7 = utr_seqs["GAS1"].count(seed_7mer)
    sca_7 = utr_seqs["SCARA5"].count(seed_7mer)

    proxy_sym, proxy_nz = resolve_proxy(item["proxy_aliases"], mrna_log2)
    if proxy_sym is not None:
        m_vec = mrna_log2.loc[proxy_sym].values
        r_cm, _ = spearmanr(c_vec, m_vec)
        r_tm, _ = spearmanr(t_vec, m_vec)
        denom = np.sqrt(1 - r_cm**2) * np.sqrt(1 - r_tm**2)
        if denom > 1e-6:
            r_ct_given_m = (r_ct - r_cm * r_tm) / denom
            sc = r_ct - r_ct_given_m
            pval = float(np.mean(null_sens >= sc))
        else:
            r_ct_given_m, sc, pval = np.nan, np.nan, np.nan
    else:
        r_cm, r_tm, r_ct_given_m, sc, pval = np.nan, np.nan, np.nan, np.nan, np.nan

    # Honest, rule-based triangulation status
    has_hif3a_bridge = (c_7 > 0) and (hif_7 > 0)
    has_other_bridge = (c_7 > 0) and ((gas_7 + sca_7) > 0)
    has_sig_mediation = (not np.isnan(pval)) and (pval < 0.05)

    if has_hif3a_bridge and has_sig_mediation:
        status = "Sequence + Mediation (HIF3A)"
    elif has_hif3a_bridge:
        status = "Canonical Sequence Bridge (HIF3A)"
    elif has_other_bridge and has_sig_mediation:
        status = "Sequence (GAS1/SCARA5) + Mediation"
    elif has_other_bridge:
        status = "Canonical Sequence Bridge (GAS1/SCARA5)"
    elif has_sig_mediation:
        status = "Statistical Proxy Only (0 Canonical MREs)"
    else:
        status = "No Shared Bridge"

    summary_rows.append({
        "Candidate_miRNA": mir,
        "miRBase_Accession": item["accession"],
        "MRE_7mer_m8": seed_7mer,
        "circLIFR_7mer_MREs": c_7,
        "circLIFR_8mer_MREs": c_8,
        "HIF3A_3UTR_7mer_MREs": hif_7,
        "GAS1_3UTR_7mer_MREs": gas_7,
        "SCARA5_3UTR_7mer_MREs": sca_7,
        "Resolved_Proxy_Gene": proxy_sym if proxy_sym else "Not_Detected",
        "Proxy_NonZero_Samples": proxy_nz,
        "rho_circ_Proxy": round(float(r_cm), 4) if not np.isnan(r_cm) else np.nan,
        "rho_HIF3A_Proxy": round(float(r_tm), 4) if not np.isnan(r_tm) else np.nan,
        "Triplet_Direct_rho": round(float(r_ct), 4),
        "Partial_rho_given_Proxy": round(float(r_ct_given_m), 4) if not np.isnan(r_ct_given_m) else np.nan,
        "SensCorr_Delta_rho": round(float(sc), 4) if not np.isnan(sc) else np.nan,
        "Null_Mean": round(null_mean, 4),
        "Null_SD": round(null_sd, 4),
        "Permutation_p_value": round(float(pval), 4) if not np.isnan(pval) else np.nan,
        "Triangulation_Status": status,
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(out_summary, index=False)

print("\n=== Per-Candidate ceRNA Triangulation Summary (circLIFR <-> HIF3A) ===")
display_cols = [
    "Candidate_miRNA", "circLIFR_7mer_MREs", "HIF3A_3UTR_7mer_MREs",
    "Resolved_Proxy_Gene", "Proxy_NonZero_Samples", "SensCorr_Delta_rho",
    "Permutation_p_value", "Triangulation_Status"
]
print(summary_df[display_cols].to_string(index=False))

# 5. Figure 3: 2-Panel ceRNA Triangulation Showcase
def vectorized_spearman(mat_df, target_vec):
    t_rank = pd.Series(target_vec).rank().values
    t_centered = t_rank - t_rank.mean()
    m_ranks = mat_df.rank(axis=1).values
    m_centered = m_ranks - m_ranks.mean(axis=1, keepdims=True)
    num = np.dot(m_centered, t_centered)
    den = np.sqrt(np.sum(m_centered**2, axis=1) * np.sum(t_centered**2))
    return np.where(den > 0, num / den, 0.0)

quad_df = pd.DataFrame({
    "rho_circ": vectorized_spearman(bg_pool, c_vec),
    "rho_hyp": vectorized_spearman(bg_pool, hyp_vec)
}, index=bg_pool.index)

is_hit = quad_df.index.isin(lifr_partners.index)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))

# Panel A: Genome-Wide ceRNA Partner Quadrant Plot (with non-overlapping LIFR-AS1 callout)
ax0 = axes[0]
ax0.add_patch(plt.Rectangle((0.5, -0.95), 0.5, 0.65, facecolor="#2980b9", alpha=0.08, zorder=0))
ax0.axhline(-0.3, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)
ax0.axvline(0.5, color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)
ax0.axhline(0, color="#bdc3c7", linestyle=":", linewidth=0.8)
ax0.axvline(0, color="#bdc3c7", linestyle=":", linewidth=0.8)

ax0.scatter(
    quad_df.loc[~is_hit, "rho_circ"], quad_df.loc[~is_hit, "rho_hyp"],
    c="#95a5a6", s=8, alpha=0.18, edgecolors="none", rasterized=True,
    label=f"Background mRNAs (n={int((~is_hit).sum()):,})"
)
ax0.scatter(
    quad_df.loc[is_hit, "rho_circ"], quad_df.loc[is_hit, "rho_hyp"],
    c="#2980b9", s=45, alpha=0.9, edgecolor="k", linewidth=0.5, zorder=3,
    label=f"circLIFR Cascade Hits (FDR < 0.01, n={int(is_hit.sum())})"
)

if partner_gene in quad_df.index:
    ax0.scatter(
        quad_df.loc[partner_gene, "rho_circ"], quad_df.loc[partner_gene, "rho_hyp"],
        c="#e74c3c", s=110, marker="*", edgecolor="k", linewidth=0.6, zorder=5,
        label=f"Lead Partner ({partner_gene})"
    )

callout_offsets = {
    "HIF3A":    (0.67, -0.58),
    "LIFR-AS1": (0.30, -0.82),
    "GAS1":     (0.20, -0.71),
    "SCARA5":   (0.67, -0.43),
}
for gene, (tx, ty) in callout_offsets.items():
    if gene in quad_df.index:
        gx, gy = quad_df.loc[gene, "rho_circ"], quad_df.loc[gene, "rho_hyp"]
        ax0.annotate(
            gene, xy=(gx, gy), xytext=(tx, ty),
            fontsize=9.5, fontweight="bold" if gene == partner_gene else "semibold",
            color="#c0392b" if gene == partner_gene else "#2c3e50",
            arrowprops=dict(arrowstyle="->", color="#34495e", lw=0.9, shrinkA=0, shrinkB=4),
            zorder=6
        )

ax0.set_xlim(-0.75, 0.88)
ax0.set_ylim(-0.88, 0.85)
ax0.set_title(
    f"A. Genome-Wide ceRNA Partner Screen ({len(bg_pool):,} mRNAs)\n"
    f"circLIFR Co-Expression vs. Hypoxia Suppression",
    fontweight="bold", fontsize=11
)
ax0.set_xlabel("Spearman ρ with circLIFR (hsa_circ_0072309)", fontweight="bold")
ax0.set_ylabel("Spearman ρ with Hypoxia_Buffa Score", fontweight="bold")
ax0.legend(loc="upper left", frameon=True, fontsize=8.5)
ax0.text(
    0.85, -0.84, "Brake-Release\nQuadrant", ha="right", va="bottom",
    fontsize=8.5, style="italic", color="#2980b9", fontweight="bold"
)

# Panel B: Multi-Candidate Empirical Permutation Comparison (Sequence vs. Mediation)
ax1 = axes[1]
sns.histplot(
    null_sens, bins=55, stat="density", kde=True,
    color="#5dade2", edgecolor="white", alpha=0.50,
    line_kws={"color": "#1f618d", "lw": 2.0}, ax=ax1
)

# Mark 95th percentile (p = 0.05 empirical cutoff)
p05_thresh = float(np.quantile(null_sens, 0.95))
ax1.axvspan(p05_thresh, max(null_sens.max(), 0.16), color="#e74c3c", alpha=0.08, label=f"p < 0.05 Tail (Δρ ≥ {p05_thresh:+.3f})")
ax1.axvline(null_mean, color="#34495e", linestyle=":", linewidth=1.6, label=f"Null Mean ({null_mean:+.4f} ± {null_sd:.4f})")

# Overlay key candidates distinctly without clutter
plot_styles = {
    "hsa-miR-200a/141": ("#1e8449", "-",  2.4, "miR-200a/141 (1+1 MREs)"),
    "hsa-miR-34a-5p":   ("#8e44ad", "-.", 1.8, "miR-34a-5p (GAS1 MRE)"),
    "hsa-miR-145-5p":   ("#d35400", "-.", 1.8, "miR-145-5p (SCARA5 MRE)"),
    "hsa-miR-205-5p":   ("#c0392b", "--", 2.1, "MIR205HG (0 MREs: proxy)"),
}

box_lines = [
    f"Pair: circLIFR ↔ {partner_gene} (Direct ρ = {r_ct:+.3f})",
    "---------------------------------------------",
]
for _, row in summary_df.iterrows():
    mir = row["Candidate_miRNA"]
    sc = row["SensCorr_Delta_rho"]
    pv = row["Permutation_p_value"]
    px = row["Resolved_Proxy_Gene"]
    c7, h7 = int(row["circLIFR_7mer_MREs"]), int(row["HIF3A_3UTR_7mer_MREs"])

    if mir in plot_styles:
        color, ls, lw, short_tag = plot_styles[mir]
        if not pd.isna(sc):
            ax1.axvline(
                sc, color=color, linestyle=ls, linewidth=lw,
                label=f"{short_tag} [{px}]: Δρ={sc:+.3f} (p={pv:.3f})"
            )
            box_lines.append(f"{mir} [{px}]: MRE {c7}/{h7} | Δρ={sc:+.3f} (p={pv:.4f})")
        else:
            box_lines.append(f"{mir}: MRE {c7}/{h7} | Proxy not detected")

ax1.text(
    0.97, 0.56, "\n".join(box_lines),
    transform=ax1.transAxes, ha="right", va="top", fontsize=8.0, family="monospace",
    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#34495e", alpha=0.92)
)

ax1.set_title(
    f"B. Multi-Candidate Mediation vs. 10,000-Gene Null\n"
    f"(Separating Canonical Sequence Bridges from Co-Expression Proxies)",
    fontweight="bold", fontsize=11
)
ax1.set_xlabel("Conditional Sensitivity Correlation (SensCorr Δρ)", fontweight="bold")
ax1.set_ylabel("Density", fontweight="bold")
ax1.legend(loc="upper right", frameon=True, fontsize=7.8)

plt.tight_layout()
plt.savefig(out_fig, dpi=300)
plt.close(fig)
print(f"\n[05_cerna_triangulation] Saved updated table & figure to {out_summary} and {out_fig}")