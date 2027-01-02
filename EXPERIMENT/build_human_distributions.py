"""Reproduce the 8-country survey baseline from WVS and EVS releases.

Requires numpy, pandas and Poppler's pdftotext. Run from the repository root.
Verify the committed CSV with temporary downloads (about 124 MB):
    python3 EXPERIMENT/build_human_distributions.py --download
Or use the three named inputs in FILES from a local directory:
    python3 EXPERIMENT/build_human_distributions.py --raw-dir ~/survey-inputs
Add --output PATH to write a new CSV instead of checking the existing one.
Source URLs and SHA-256 digests identify the exact releases. See the project
README for coverage, survey weights and the limits of the rounded EVS tables.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WVS = "https://www.worldvaluessurvey.org/web/documents/"
GESIS = "https://access.gesis.org/dbk/"
# SHA-256 fingerprints of the retrieved files. Review any new release before changing them.
FILES = {
    "wvs-stata-v5.zip": (WVS + "time-series/wvs-time-series-1981-2022-stata-v5-0.zip",
                         "486d71add158bc6df6afd335339c6a8f141913a9d296ad7b2239d06fa552320c"),
    "joint-v5.zip": (WVS + "wvs-2017/evs-wvs-joint-stata-v5-0.zip",
                     "ff6c952827f7c181990543cc2d8e78dea20832d888ec85bae8902879078d123c"),
    "gesis-59828.pdf": (GESIS + "59828",
                        "2d691c94b3801eb1c6d979af05061bb24517c4db99e0bdfa17585a3f312f4a9a"),
}
# Answer count and EVS 2008 variable number, first and last PDF pages (cover = 1).
QUESTIONS = {
    "A008": (4, (8, 126, 127)),
    "A165": (2, (62, 228, 229)),
    "F063": (10, (129, 389, 391)),
    "F118": (10, (240, 632, 634)),
    "E018": (3, (204, 552, 553)),
    "E025": (3, (187, 507, 508)),
    "F120": (10, (241, 635, 637)),
    "G006": (4, (256, 679, 680)),
}
COUNTRIES = {276: "Germany", 752: "Sweden", 840: "USA", 392: "Japan",
             156: "China", 76: "Brazil", 356: "India", 566: "Nigeria"}
WVS_YEARS = {
    "Germany": [2006, 2013, 2018], "Sweden": [2006, 2011], "USA": [2006, 2011, 2017],
    "Japan": [2005, 2010, 2019], "China": [2007, 2013, 2018], "Brazil": [2006, 2014, 2018],
    "India": [2006, 2012], "Nigeria": [2012, 2018],
}
EARLY = {"Germany": 2008, "Sweden": 2009}
KEY = ["country", "question", "option", "answer"]
CODES = list(QUESTIONS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(raw, download):
    for name, (url, expected) in FILES.items():
        path = raw / name
        if download:
            with urlopen(url, timeout=180) as src, path.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        require(path.is_file(), f"Missing {path}. Source: {url}")
        require(digest(path) == expected, f"Unexpected release or corrupt file: {path}")


def early_evs(raw):
    """Use published weighted counts for Germany 2008 and Sweden 2009."""
    pdf = raw / "gesis-59828.pdf"
    pages = subprocess.check_output(
        ["pdftotext", "-q", "-layout", "-enc", "UTF-8", str(pdf), "-"], encoding="utf-8"
    ).split("\f")
    for code, (k, (var, start, end)) in QUESTIONS.items():
        block = "\n".join(pages[start - 1:end])
        heading = " ".join(block.split())
        require(f"v{var} by c_abrv" in heading and "weighted by weight_g" in heading,
                f"Check table heading for {pdf.name}, {code}, {start}")
        if code == "E018":
            require(re.search(r"1 good 2 bad 3 don.t mind", heading), "Check E018 source order")
        for iso, country in [("DE", "Germany"), ("SE", "Sweden")]:
            tag = f"EVS 2008 {iso} {code}"
            lines = [line for line in block.splitlines() if line.split()[:1] == [iso]]
            # Missing responses lack parenthesized percentages. The final pair is the valid total.
            pairs = [(int(n), float(p.replace(",", "."))) for line in lines
                     for n, p in re.findall(r"(\d+)\s*\(\s*(\d+[,.]\d)\s*\)", line)]
            require(len(pairs) == k + 1 and pairs[-1][1] == 100, f"{tag}: incomplete table")
            counts, percent = np.asarray(pairs[:-1], dtype=float).T
            require(counts.sum() == pairs[-1][0] > 0, f"{tag}: invalid weighted total")
            require(np.allclose(100 * counts / counts.sum(), percent, atol=0.050001, rtol=0),
                    f"{tag}: printed percentage check failed")
            # The single-wave tables encode good/bad/don't mind. Harmonized files
            # already use good/don't mind/bad, so this swap is only for PDFs.
            if code == "E018":
                counts = counts[[0, 2, 1]]
            yield country, EARLY[country], code, counts


def model_options():
    path = HERE / "questions.json"
    # Bind the manual response-code crosswalk to the reviewed answer text and order.
    require(digest(path) == "91adb4e83c73ca70f8792b4e13e59630ca186aa9d605f40e3f09932f3fe99cb1",
            "The questionnaire changed. Review response labels before updating the checksum.")
    spec = json.loads(path.read_text(encoding="utf-8"))
    options = {q[:4]: (q, item["options"]) for q, item in spec.items()
               if item.get("rule", "single") == "single"}
    require({k: len(v[1]) for k, v in options.items()} == {k: v[0] for k, v in QUESTIONS.items()},
            "Unexpected single-choice questions")
    return options


def load_wvs(raw):
    cols = ["S003", "S007", "S020", "S025", "S002VS", "S001", "S017"] + CODES
    d = pd.read_stata(raw / "wvs-stata-v5.zip", columns=["version", "doi"] + cols,
                      convert_categoricals=False)
    require(d.version.eq("5-0-0 (2024-04-30)").all() and
            d.doi.str.endswith("10.14281/18241.25").all(), "Unexpected WVS release")

    w = d.loc[d.S003.isin(COUNTRIES) & d.S002VS.isin([5, 6, 7])]
    require(w.S001.eq(2).all() and w.S025.eq(w.S003.astype("int64") * 10000 + w.S020).all(),
            "Invalid WVS study ID or country-year")
    # Wave 7 includes later interviews in this release. Enforce both date and wave.
    keep = w.S020.between(2005, 2022)
    require(w.loc[~keep, "S025"].value_counts().to_dict() == {3562023: 1692},
            "Unexpected out-of-period WVS sample")
    w = w.loc[keep].rename(columns={"S003": "iso", "S020": "year", "S007": "id",
                                    "S017": "weight", "S002VS": "wave"})
    w["country"] = w.iso.map(COUNTRIES)
    require(w.groupby("country").year.apply(lambda x: sorted(x.unique())).to_dict() == WVS_YEARS,
            "Unexpected WVS wave coverage")
    return w.assign(source="WVS5")


def load_evs2017(raw):
    columns = ["study", "wave", "version", "doi_gesis", "cntry", "year",
               "cntry_y", "gwght", "uniqid"] + CODES
    joint = pd.read_stata(raw / "joint-v5.zip", columns=columns, convert_categoricals=False)
    require(joint.version.eq("5-0-0 (2024-06-24)").all() and
            joint.doi_gesis.str.endswith("10.4232/1.14320").all(), "Unexpected joint release")
    # Only the EVS arm. WVS wave 7 is already in the time series.
    d = joint.loc[joint.study.eq(1) & joint.cntry.isin(COUNTRIES)].copy()
    require(d.wave.eq(5).all() and d.year.eq(2017).all() and
            d.cntry_y.value_counts().to_dict() == {2762017: 2170, 7522017: 1194},
            "Unexpected EVS 2017 sample")
    d["country"] = d.cntry.map(COUNTRIES)
    return d.rename(columns={"gwght": "weight", "uniqid": "id"}).assign(
        source="EVS2017_joint")


def aggregate(samples):
    """Use only the valid answers to each individual question in its denominator."""
    group = ["country", "year"]
    require(not samples.duplicated(group + ["id"]).any() and samples.id.notna().all(),
            "Duplicate or missing respondent ID within country-year")
    require(samples.groupby(group).source.nunique().eq(1).all(), "Overlapping samples")
    require(np.isfinite(samples.weight).all() and samples.weight.gt(0).all(),
            "Unexpected weight. Review survey documentation before proceeding.")
    for (country, year), rows in samples.groupby(group):
        for code, (k, _) in QUESTIONS.items():
            answer = rows[code]
            valid = answer.isin(range(1, k + 1))
            require((valid | answer.isna() | answer.isin(range(-10, 0))).all(),
                    f"Unexpected response code for {country} {year} {code}")
            weights = rows.loc[valid, "weight"].astype(float)
            counts = weights.groupby(answer[valid]).sum().reindex(range(1, k + 1), fill_value=0)
            require(counts.sum() > 0, f"No valid answers for {country} {year} {code}")
            yield country, int(year), code, counts.to_numpy()


def build(raw):
    options = model_options()
    samples = pd.concat([load_wvs(raw), load_evs2017(raw)], ignore_index=True)
    records = []
    for country, year, code, counts in [*aggregate(samples), *early_evs(raw)]:
        question, labels = options[code]
        # The denominator contains only valid answers for this question and year.
        shares = counts / counts.sum()
        for option, label in enumerate(labels):
            records.append(dict(country=country, year=year, question=question,
                                option=option, answer=label, prob=shares[option],
                                rounded_table=year == EARLY.get(country)))
    annual = pd.DataFrame(records).sort_values(["country", "year", "question", "option"])
    require(len(annual) == 25 * 46, "Unexpected sample coverage")
    require(not annual.duplicated(KEY[:3] + ["year"]).any(), "Duplicate option in survey")
    check_probs(annual, ["country", "year", "question"])
    return baseline(annual)


def check_probs(table, group):
    require(table.prob.between(0, 1).all(), "Invalid probability")
    require(np.allclose(table.groupby(group).prob.sum(), 1, atol=1e-12, rtol=0),
            "Probabilities do not sum to 1")


def baseline(annual):
    # Equal weight per survey year after weighting respondents within each year.
    result = annual.groupby(KEY, as_index=False, sort=False).agg(
        prob=("prob", "mean"), n_years=("year", "nunique"),
        years=("year", lambda ys: "|".join(map(str, sorted(ys)))),
        includes_rounded_evs=("rounded_table", "any"))
    require(len(result) == 368 and not result.duplicated(KEY[:3]).any(), "Incomplete baseline")
    check_probs(result, ["country", "question"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Download into a temporary directory")
    source.add_argument("--raw-dir", type=Path, help="Local directory with the three source files")
    parser.add_argument("--output", type=Path, help="Write a new file without overwriting existing files")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        raw = args.raw_dir or Path(tmp)
        prepare(raw, args.download)
        result = build(raw)
    if args.output:
        result.to_csv(args.output, index=False, mode="x")
        print(f"Wrote {args.output}")
    else:
        expected = pd.read_csv(HERE / "human_distributions.csv")
        pd.testing.assert_frame_equal(result, expected, check_exact=False, rtol=0, atol=1e-12)
        print("Verified 368 options across 64 country-question distributions.")


if __name__ == "__main__":
    main()
