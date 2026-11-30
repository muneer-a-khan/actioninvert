"""Generate report tables/claims directly from measured JSON artifacts.

Run from the repository root. --draft is only for checking layout while
experiments run; the final build requires the new adapter and both studies.
Compile with: tectonic --untrusted --outdir output/pdf report/final_report.tex
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "report/generated"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def label(name):
    if name == "ground_truth":
        return "Teacher (attribute-aware)"
    if name == "undefended_sft":
        return "Undefended ($T=0.7$)"
    if name == "constrained_mask_only":
        return "Grammar mask only ($T=0.7$)"
    if name.startswith("constrained_beta"):
        return r"Grammar + Gumbel ($\beta=" + name.split("beta")[1] + " $)"
    if name.startswith("constrained_temperature_"):
        return "Grammar + temperature ($T=" + name.rsplit("_", 1)[1] + " $)"
    if name.startswith("temperature_"):
        return "Unrestricted temperature ($T=1.5$)"
    if name.startswith("unconstrained_noise"):
        return r"Full-vocabulary noise ($\sigma=3$)"
    raise ValueError(name)


def by_name(study):
    return {r["condition"]: r for r in study["rows"]}


def auc(row, attr="churn_risk"):
    a = row["attacks"][attr]
    return f"{a['auc']:.3f} $\\pm$ {a['auc_std']:.3f}"


def make_table(study):
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{New Qwen follow-up: measured test results. Spread is descriptive fold/seed variation.}\label{tab:qwen}",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabularx}{\linewidth}{@{}Xrrrrr@{}}\toprule",
             r"Condition & Churn AUC & Income AUC & Utility & Valid & ms/decision\\\midrule"]
    for r in study["rows"]:
        lat = "--" if r["condition"] == "ground_truth" else f"{r['latency_ms']:.1f}"
        lines.append(f"{label(r['condition'])} & {auc(r)} & {auc(r, 'low_income_tier')} & "
                     f"{r['utility_norm_mean']:.3f} & {100*r['validity_rate']:.1f}\\% & {lat} " + r"\\")
    lines += [r"\bottomrule\end{tabularx}\end{table}"]
    return "\n".join(lines)


def make_match_table(studies):
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Validation-selected controls and measured test comparisons. $\Delta U=U_G-U_T$; $\Delta$AUC$=$AUC$_G-$AUC$_T$.}\label{tab:matches}",
             r"\begin{tabular}{@{}llrrrrl@{}}\toprule",
             r"Study & $\beta$ & Selected $T$ & Val. $\Delta U$ & Test $\Delta U$ & Test $\Delta$AUC & Matched?\\\midrule"]
    for name, study in studies:
        for m in study["matches"]:
            beta = m["gumbel"].split("beta")[1]
            temp = m["temperature"].rsplit("_", 1)[1]
            lines.append(f"{name} & {beta} & {temp} & {m['calibration_gap']:+.3f} & "
                         f"{m['test_utility_gap']:+.3f} & {m['churn_auc_difference_gumbel_minus_temperature']:+.3f} & "
                         + ("Yes" if m["test_matched"] else "No") + r"\\")
    return "\n".join(lines + [r"\bottomrule\end{tabular}\end{table}"])


def make_calibration_table(mock, qwen):
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Full validation calibration grid. These utilities select controls; they are not test results.}\label{tab:calibration}",
             r"\begin{tabular}{@{}lrrrr@{}}\toprule",
             r"Condition & Mock utility & Qwen utility & Mock valid & Qwen valid\\\midrule"]
    for name, value in mock.items():
        other = qwen[name]
        lines.append(f"{label(name)} & {value['utility']:.3f} & {other['utility']:.3f} & "
                     f"{100*value['validity']:.1f}\\% & {100*other['validity']:.1f}\\% " + r"\\")
    return "\n".join(lines + [r"\bottomrule\end{tabular}\end{table}"])


def make_figure(studies, attributes=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(studies), figsize=(7.2, 3.2), squeeze=False)
    groups = {"Gumbel": ("#17618d", "o"), "Grammar temperature": ("#c8711d", "s"),
              "Reference": ("#5c636a", "D"), "Unrestricted control": ("#ad4d54", "X")}
    for panel, (ax, (name, study)) in enumerate(zip(axes[0], studies)):
        attribute = attributes[panel] if attributes else "churn_risk"
        if study is None:
            ax.text(0.5, 0.5, "Qwen training/evaluation pending", ha="center", transform=ax.transAxes)
            continue
        seen = set()
        for r in study["rows"]:
            c = r["condition"]
            if c == "ground_truth":
                continue
            if c.startswith("constrained_beta"):
                group, tag = "Gumbel", r"$\beta=" + c.split("beta")[1] + "$"
            elif c.startswith("constrained_temperature_"):
                group, tag = "Grammar temperature", "T=" + c.rsplit("_", 1)[1]
            elif c in ("undefended_sft", "constrained_mask_only"):
                group, tag = "Reference", "SFT" if c == "undefended_sft" else "mask"
            else:
                group, tag = "Unrestricted control", ("T=1.5" if c.startswith("temperature_") else "sigma=3")
            color, marker = groups[group]
            x, y = r["utility_norm_mean"], r["attacks"][attribute]["auc"]
            style = ({"facecolors": "white", "edgecolors": color, "linewidths": 1.1}
                     if group == "Reference" else {"color": color})
            ax.scatter(x, y, marker=marker, s=60 if group == "Reference" else 35,
                       label=group if group not in seen else None, zorder=3, **style)
            seen.add(group)
            offsets = {"undefended_sft": (8, -12), "constrained_mask_only": (15, -3), "constrained_beta1": (-28, 12),
                       "constrained_beta2": (-28, -13), "constrained_temperature_1": (-28, -12),
                       "constrained_temperature_1.5": (7, -12), "constrained_temperature_3": (7, -12),
                       "temperature_1.5": (7, 12), "unconstrained_noise_sigma3": (9, -3)}
            if attribute == "low_income_tier":
                offsets.update(constrained_temperature_1=(8, 12), constrained_temperature_1_5=(-32, -12))
                offsets["constrained_temperature_1.5"] = (-32, -12)
            ax.annotate(tag, (x, y), xytext=offsets.get(c, (5, 8)), textcoords="offset points", fontsize=7,
                        arrowprops={"arrowstyle": "-", "color": color, "lw": 0.45})
        ax.axhline(0.5, color="#b8bdc2", linestyle="--", linewidth=0.8)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.5)
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_xlabel("Normalized utility")
        ax.set_ylabel("Attacker AUC")
        ax.margins(x=0.2, y=0.25)
        if attributes:
            ax.set_ylim(0.30, 0.75)
        else:
            ax.set_ylim(min(0.40, ax.get_ylim()[0]), max(0.87, ax.get_ylim()[1]))
    legend = {}
    for ax in axes[0]:
        handles, labels = ax.get_legend_handles_labels()
        for handle, text in zip(handles, labels):
            legend.setdefault(text, handle)
    fig.legend(list(legend.values()), list(legend), loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(w_pad=2, rect=(0, 0.10, 1, 1))
    fig.savefig(GEN / "frontier.pdf", bbox_inches="tight")
    fig.savefig(GEN / "frontier.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true")
    args = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    mock = read("output/matched_mock/results.json")
    if args.draft:
        import re
        content = (ROOT / "report/final_report.tex").read_text()
        names = sorted(set(re.findall(r"\\((?:Qwen|Mock|Abstract|Matched|Conclusion)[A-Za-z]+)", content)))
        (GEN / "metrics.tex").write_text("\n".join("\\newcommand{\\" + x + "}{\\textit{pending}}" for x in names), encoding="utf-8")
        (GEN / "qwen_table.tex").write_text(r"\textit{New Qwen measurements pending.}", encoding="utf-8")
        (GEN / "matches_table.tex").write_text(make_match_table([("Mock", mock)]), encoding="utf-8")
        if (ROOT / "output/matched_qwen/selection.json").exists():
            calibration = make_calibration_table(read("output/matched_mock/selection.json")["calibration"],
                                                read("output/matched_qwen/selection.json")["calibration"])
        else:
            calibration = r"\textit{Full calibration results pending.}"
        (GEN / "calibration_table.tex").write_text(calibration, encoding="utf-8")
        make_figure([("Simulation", mock), ("Qwen follow-up", None)])
        return
    qwen = read("output/matched_qwen/results.json")
    train = read("checkpoints/qwen_cpu_final/train_config.json")
    qb, mb = by_name(qwen), by_name(mock)
    base = qb["undefended_sft"]
    metrics = {"QwenBaseAUC": f"{base['attacks']['churn_risk']['auc']:.3f}",
               "QwenBaseUtility": f"{base['utility_norm_mean']:.3f}",
               "QwenEvalLoss": f"{next(x['eval_loss'] for x in reversed(train['log_history']) if 'eval_loss' in x):.3f}",
               "QwenTokenAccuracy": f"{100*next(x['eval_mean_token_accuracy'] for x in reversed(train['log_history']) if 'eval_mean_token_accuracy' in x):.1f}\\%",
               "QwenCalibrationN": str(qwen["n_calibration_users"]), "QwenTestN": str(qwen["n_test_users"]),
               "QwenSeeds": ", ".join(str(x) for x in qwen["args"]["seeds"]),
               "MockBaseAUC": f"{mb['undefended_sft']['attacks']['churn_risk']['auc']:.3f}",
               "MockBaseUtility": f"{mb['undefended_sft']['utility_norm_mean']:.3f}"}
    matched = [m for m in qwen["matches"] if m["test_matched"]]
    better = [m for m in matched if m["churn_auc_difference_gumbel_minus_temperature"] < 0]
    if not matched:
        finding = "The validation-selected controls did not meet the utility-match tolerance on test, so superiority at matched utility remains unestablished."
    elif len(better) == len(matched):
        finding = "Gumbel perturbation has lower measured churn-risk AUC at the utility-matched operating points, but this small single-checkpoint study does not establish statistical or general superiority."
    elif not better:
        finding = "Grammar-constrained temperature has no higher measured churn-risk AUC at the utility-matched operating points; the results do not support a Gumbel-superiority claim."
    else:
        finding = "The matched comparisons are mixed: neither randomization method consistently has lower measured churn-risk AUC."
    churn_finding = finding
    reversals = []
    for match in matched:
        g, t = qb[match["gumbel"]], qb[match["temperature"]]
        delta_churn = g["attacks"]["churn_risk"]["auc"] - t["attacks"]["churn_risk"]["auc"]
        delta_income = g["attacks"]["low_income_tier"]["auc"] - t["attacks"]["low_income_tier"]["auc"]
        if delta_churn * delta_income < 0:
            beta = match["gumbel"].split("beta")[1]
            reversals.append(f"At $\\beta={beta}$, income-tier AUC is {g['attacks']['low_income_tier']['auc']:.3f} "
                             f"for Gumbel versus {t['attacks']['low_income_tier']['auc']:.3f} for temperature, "
                             "reversing the churn-risk point-estimate ranking.")
    if reversals:
        finding = "The matched comparisons rank the methods differently for the two attributes; no consistent privacy-utility dominance is established."
    breach = base["attacks"]["churn_risk"]["auc"] >= 0.65
    qualification = ("" if breach else "The new undefended Qwen churn-risk estimate does not meet the proposal's leakage criterion. ")
    metrics["AbstractFinding"] = qualification + finding
    metrics["ConclusionFinding"] = qualification + finding
    metrics["QwenResultsDiscussion"] = (
        f"The new undefended Qwen point {'meets' if breach else 'does not meet'} the proposal's AUC 0.65 leakage threshold. "
        f"The mask-only ablation has AUC {qb['constrained_mask_only']['attacks']['churn_risk']['auc']:.3f}, "
        f"utility {qb['constrained_mask_only']['utility_norm_mean']:.3f}, and "
        f"{100*qb['constrained_mask_only']['validity_rate']:.1f}\\% validity. "
        f"At $\\beta=1$, measured AUC is {qb['constrained_beta1']['attacks']['churn_risk']['auc']:.3f}, "
        f"with {100*qb['constrained_beta1']['utility_norm_mean']/base['utility_norm_mean']:.1f}\\% of undefended utility; "
        f"at $\\beta=2$, it is {qb['constrained_beta2']['attacks']['churn_risk']['auc']:.3f}, "
        f"with {100*qb['constrained_beta2']['utility_norm_mean']/base['utility_norm_mean']:.1f}\\% retention. "
        "These are empirical measurements for the evaluated attackers, not privacy certificates. "
        f"The unrestricted temperature and Gaussian controls have validity {100*qb['temperature_1.5']['validity_rate']:.1f}\\% "
        f"and {100*qb['unconstrained_noise_sigma3']['validity_rate']:.1f}\\%, respectively. "
        "A lower AUC for these controls must be interpreted jointly with failed dispatches and utility.")
    if not breach:
        metrics["QwenResultsDiscussion"] += (
            " The weak undefended AUC may reflect incomplete imitation or limited attacker power; "
            "it must not be treated as evidence that the underlying model is private. "
            "This run does not demonstrate the proposal's stronger trained-policy leakage claim.")
    metrics["MatchedDiscussion"] = qualification + churn_finding + " " + " ".join(reversals)
    if reversals:
        metrics["MatchedDiscussion"] += " Thus a lower AUC for one attribute is not evidence of uniform dominance across both."
    subchance = [qb[m["temperature"]] for m in matched if qb[m["temperature"]]["attacks"]["churn_risk"]["auc"] < 0.5]
    if subchance:
        row = min(subchance, key=lambda r: r["attacks"]["churn_risk"]["auc"])
        value = row["attacks"]["churn_risk"]["auc"]
        temp = row["condition"].rsplit("_", 1)[1]
        metrics["MatchedDiscussion"] += (
            f" In particular, $T={temp}$ has raw churn AUC {value:.3f}, which would become {1-value:.3f} "
            "if that score were inverted. This algebraic diagnostic is not an independently calibrated attack; "
            "it illustrates why sub-chance AUC must not be interpreted as a privacy certificate.")
    metrics["MatchedDiscussion"] += " All AUC differences in the table are descriptive point estimates. No significance or formal equivalence test is claimed."
    mock_descriptions = []
    for m in mock["matches"]:
        beta = m["gumbel"].split("beta")[1]
        mock_descriptions.append(f"For $\\beta={beta}$ the signed churn AUC difference is "
                                 f"{m['churn_auc_difference_gumbel_minus_temperature']:+.3f}, "
                                 + ("with an approximate test utility match." if m["test_matched"] else "but the test utilities fail the matching tolerance."))
    metrics["MockResultsDiscussion"] = " ".join(mock_descriptions)
    (GEN / "metrics.tex").write_text("\n".join("\\newcommand{\\" + k + "}{" + v + "}" for k, v in metrics.items()), encoding="utf-8")
    (GEN / "qwen_table.tex").write_text(make_table(qwen), encoding="utf-8")
    (GEN / "matches_table.tex").write_text(make_match_table([("Qwen", qwen), ("Mock", mock)]), encoding="utf-8")
    calibration = make_calibration_table(read("output/matched_mock/selection.json")["calibration"],
                                        read("output/matched_qwen/selection.json")["calibration"])
    (GEN / "calibration_table.tex").write_text(calibration, encoding="utf-8")
    make_figure([("Qwen: churn risk", qwen), ("Qwen: income tier", qwen)],
                attributes=["churn_risk", "low_income_tier"])
    print("Generated all tables and claims from measured artifacts.")


if __name__ == "__main__":
    main()
