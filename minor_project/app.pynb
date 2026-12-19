"""
CODE PLAGIARISM DETECTOR - web frontend (Streamlit)

Run from this folder:
    streamlit run app.py
"""
import ast
import difflib
from itertools import combinations
from pathlib import Path

import pandas as pd
import streamlit as st

from plagiarism_detector import compare_two

BASE = Path(__file__).parent / "sample_submissions"

st.set_page_config(page_title="Code Plagiarism Detector", page_icon="🔍", layout="wide")

st.title("🔍 Code Plagiarism Detector")
st.caption("Finds copied Python solutions in coding contests, even after variables are renamed.")


# ------------------------------------------------------------------ helpers
def show_verdict(text: str) -> None:
    """Colour-coded verdict box."""
    if text.startswith("HIGH"):
        st.error(f"🚨 {text}")
    elif text.startswith("MEDIUM"):
        st.warning(f"⚠️ {text}")
    else:
        st.success(f"✅ {text}")


def diff_page(name_a: str, code_a: str, name_b: str, code_b: str) -> str:
    table = difflib.HtmlDiff(wrapcolumn=70).make_table(
        code_a.splitlines(), code_b.splitlines(), name_a, name_b
    )
    # difflib escapes the code, so uploaded files cannot inject markup
    return (
        "<style>table.diff{font-family:monospace;font-size:13px;width:100%}"
        ".diff_add{background:#d4f8d4}.diff_chg{background:#fff3b0}.diff_sub{background:#f8d4d4}</style>"
        + table
    )


def show_html(page: str) -> None:
    if hasattr(st, "iframe"):  # newer Streamlit
        st.iframe(page, height=450)
    else:  # older Streamlit
        st.components.v1.html(page, height=450, scrolling=True)


# ------------------------------------------------------------------ tabs
tab1, tab2, tab3 = st.tabs(["📂 Compare many files", "✍️ Compare two codes", "📘 How it works"])

# ============================================================ TAB 1
with tab1:
    source = st.radio("Where are the submissions?", ["Upload my .py files", "Use sample files"], horizontal=True)

    subs: dict[str, str] = {}
    if source == "Upload my .py files":
        files = st.file_uploader(
            "Upload all submissions for ONE problem (at least 2 files)",
            type=["py"],
            accept_multiple_files=True,
        )
        for f in files or []:
            subs[f.name] = f.read().decode("utf-8", errors="ignore")
    else:
        problems = sorted(p.name for p in BASE.iterdir() if p.is_dir()) if BASE.exists() else []
        if not problems:
            st.warning("No sample folder found next to app.py.")
        else:
            problem = st.selectbox("Sample problem", problems)
            for f in sorted((BASE / problem).glob("*.py")):
                subs[f.name] = f.read_text(encoding="utf-8", errors="ignore")

    min_score = st.slider("Show pairs with final score of at least (%)", 0, 100, 0, 5)

    if len(subs) < 2:
        st.info("Add at least two .py files (all solutions to the SAME problem) to start.")
    else:
        rows = []
        for (na, ca), (nb, cb) in combinations(subs.items(), 2):
            r = compare_two(ca, cb)
            rows.append(
                {
                    "File A": na,
                    "File B": nb,
                    "Token match %": round(r["token"] * 100, 1),
                    "Structure match %": round(r["ast"] * 100, 1),
                    "Final score %": round(r["final"] * 100, 1),
                    "Verdict": r["verdict"],
                }
            )
        df = pd.DataFrame(rows).sort_values("Final score %", ascending=False).reset_index(drop=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Files", len(subs))
        c2.metric("Pairs compared", len(df))
        c3.metric("HIGH risk pairs", int(df["Verdict"].str.startswith("HIGH").sum()))
        c4.metric("Need review", int(df["Verdict"].str.startswith("MEDIUM").sum()))

        shown = df[df["Final score %"] >= min_score].reset_index(drop=True)
        st.subheader("Ranked pairs (most similar first)")
        st.dataframe(
            shown,
            hide_index=True,
            width="stretch",
            column_config={
                "Final score %": st.column_config.ProgressColumn(
                    "Final score %", min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )
        st.caption("A high score means 'a human should look at this', not proof of cheating.")
        st.download_button(
            "⬇️ Download results as CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="plagiarism_results.csv",
            mime="text/csv",
        )

        if len(shown):
            st.subheader("Side-by-side comparison")
            labels = [f"{r['File A']}  vs  {r['File B']}  ({r['Final score %']}%)" for _, r in shown.iterrows()]
            pick = st.selectbox("Pick a pair to inspect", labels)
            row = shown.iloc[labels.index(pick)]
            show_verdict(row["Verdict"])
            show_html(diff_page(row["File A"], subs[row["File A"]], row["File B"], subs[row["File B"]]))

# ============================================================ TAB 2
with tab2:
    st.write("Paste two Python programs and click **Compare**.")
    default_a = (
        "def two_sum(nums, target):\n"
        "    seen = {}\n"
        "    for i, n in enumerate(nums):\n"
        "        if target - n in seen:\n"
        "            return [seen[target - n], i]\n"
        "        seen[n] = i\n"
    )
    default_b = (
        "def find_pair(arr, goal):\n"
        "    lookup = {}\n"
        "    for idx, val in enumerate(arr):\n"
        "        if goal - val in lookup:\n"
        "            return [lookup[goal - val], idx]\n"
        "        lookup[val] = idx\n"
    )
    left, right = st.columns(2)
    code_a = left.text_area("Code A", default_a, height=280)
    code_b = right.text_area("Code B", default_b, height=280)

    if st.button("Compare", type="primary"):
        bad = []
        for label, code in (("A", code_a), ("B", code_b)):
            try:
                ast.parse(code)
            except SyntaxError:
                bad.append(label)
        if bad:
            st.warning(f"Code {', '.join(bad)} has a syntax error, so its structure score counts as 0.")
        r = compare_two(code_a, code_b)
        m1, m2, m3 = st.columns(3)
        m1.metric("Token match", f"{r['token'] * 100:.1f}%")
        m2.metric("Structure match", f"{r['ast'] * 100:.1f}%")
        m3.metric("Final score", f"{r['final'] * 100:.1f}%")
        show_verdict(r["verdict"])

# ============================================================ TAB 3
with tab3:
    st.markdown(
        """
### What problem does this solve?
In coding contests some people copy a friend's solution and change variable names so it
*looks* different. Checking every pair by eye is impossible, so this tool does it automatically.

### How it works (2 layers)
1. **Token match** - removes comments and spaces, turns every variable name into `ID`,
   then compares groups of 4 tokens. Renaming variables changes nothing.
2. **Structure match** - builds the program's *skeleton* (loops, ifs, functions) with Python's
   `ast` module and compares the skeletons. Reordering functions or adding useless lines barely changes it.

### Final score
`final = 0.4 x token + 0.6 x structure`

| Final score | Verdict |
|---|---|
| 70% or more | HIGH - likely copied |
| 50% to 70% | MEDIUM - needs review |
| below 50% | LOW |

### Limits
- Python files only.
- Very short programs look alike naturally, so always review before accusing anyone.
        """
    )
