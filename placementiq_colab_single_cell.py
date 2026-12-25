# PlacementIQ: paste this whole block into ONE Google Colab cell and run it.
# Optional: upload students.csv (cgpa, skills, internships, projects, aptitude, placed) first.


import os, json
import numpy as np
import pandas as pd

SKILLS = ["Python", "SQL", "Java", "C++", "Web dev",
          "Machine learning", "Data structures", "Cloud", "Communication"]

if os.path.exists("students.csv"):
    df = pd.read_csv("students.csv")
    print("Loaded your students.csv:", df.shape)
else:
    # Sample data so the notebook runs end to end. Use real data for real predictions.
    rng = np.random.default_rng(42)
    n = 1500
    cgpa = np.clip(rng.normal(7.3, 1.0, n), 5, 10).round(2)
    aptitude = np.clip(rng.normal(65, 15, n), 0, 100).round()
    internships = np.clip(rng.poisson(1.0, n), 0, 4)
    projects = np.clip(rng.poisson(2.0, n), 0, 6)
    skill_lists = [list(rng.choice(SKILLS, size=rng.integers(0, 8), replace=False)) for _ in range(n)]
    z = (-6.0 + 0.55 * cgpa + 0.02 * aptitude + 0.6 * internships
         + 0.25 * projects + 0.25 * np.array([len(s) for s in skill_lists]))
    placed = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    df = pd.DataFrame({"cgpa": cgpa, "skills": [";".join(s) for s in skill_lists],
                       "internships": internships, "projects": projects,
                       "aptitude": aptitude, "placed": placed})
    print("Generated sample data:", df.shape)
df.head()

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df["skills"] = df["skills"].fillna("")
skill_cols = pd.DataFrame({s: df["skills"].apply(lambda x: int(s in x.split(";"))) for s in SKILLS})
X = pd.concat([df[["cgpa", "internships", "projects", "aptitude"]], skill_cols], axis=1)
y = df["placed"]
FEATURES = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42)
model.fit(X_train, y_train)
print("Test accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 3))

from google.colab import output
from IPython.display import JSON

def prob(cgpa, apt, internships, projects, skills):
    row = {"cgpa": cgpa, "internships": internships, "projects": projects, "aptitude": apt}
    for s in SKILLS:
        row[s] = int(s in skills)
    return float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0][1])

def predict_placement(cgpa, apt, internships, projects, skills):
    c = dict(cgpa=float(cgpa), apt=float(apt), internships=int(internships),
             projects=int(projects), skills=list(skills))
    base = prob(**c)
    extra = [s for s in SKILLS if s not in c["skills"]][:2]
    scenarios = [
        ("Complete another internship", dict(c, internships=c["internships"] + 1)),
        ("Add one more project", dict(c, projects=c["projects"] + 1)),
        ("Raise aptitude score by 10 points", dict(c, apt=min(100, c["apt"] + 10))),
        ("Improve CGPA by 0.5", dict(c, cgpa=min(10, c["cgpa"] + 0.5))),
    ]
    if extra:
        scenarios.append(("Learn two more skills", dict(c, skills=c["skills"] + extra)))
    recs = [[label, round((prob(**s) - base) * 100, 1)] for label, s in scenarios]
    recs = sorted([r for r in recs if r[1] >= 0.5], key=lambda r: -r[1])[:3]
    return JSON({"p": round(base * 100, 1), "recs": recs})

output.register_callback("predict_placement", predict_placement)
print("Model connected.")

HTML_PAGE = r'''<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=Instrument+Serif&display=swap" rel="stylesheet">
<style>
:root{--bg:#f4f6f9;--panel:#fff;--ink:#0f172a;--mute:#64748b;--line:#e2e8f0;--soft:#f1f5f9;--accent:#1d4ed8;--accent-soft:#e8efff;--good:#15803d;--mid:#b45309;--low:#b91c1c;
box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0b1220;--panel:#111a2e;--ink:#e8edf7;--mute:#94a3b8;--line:#22304d;--soft:#16223a;--accent:#6c9bff;--accent-soft:#1a2a52;--good:#4ade80;--mid:#fbbf24;--low:#f87171}}
:root[data-theme="dark"]{--bg:#0b1220;--panel:#111a2e;--ink:#e8edf7;--mute:#94a3b8;--line:#22304d;--soft:#16223a;--accent:#6c9bff;--accent-soft:#1a2a52;--good:#4ade80;--mid:#fbbf24;--low:#f87171}
html{scroll-padding-top:env(safe-area-inset-top,0px)}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "Instrument Sans",system-ui,sans-serif}
header{background:var(--panel);border-bottom:1px solid var(--line)}
.bar-in{max-width:1080px;margin:0 auto;padding:14px 20px;display:flex;align-items:center;justify-content:space-between;gap:12px}
.brand{font-weight:600;display:flex;align-items:center;gap:10px}
.logo{width:26px;height:26px;border-radius:7px;background:var(--accent);display:grid;place-items:center;color:#fff}
.sub{color:var(--mute);font-size:.88rem}
main{max-width:1080px;margin:0 auto;padding:28px 20px 56px}
h1{font-family:"Instrument Serif",Georgia,serif;font-weight:400;font-size:clamp(2rem,4.5vw,2.8rem);line-height:1.1;margin:0 0 6px}
.lead{color:var(--mute);margin:0 0 26px;max-width:38em}
.layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:20px;align-items:start}
@media(max-width:860px){.layout{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:24px}
.card h2{font-size:1rem;font-weight:600;margin:0 0 18px}
.f{margin-bottom:20px}
.f>label,.f>.l{display:block;font-weight:500;margin-bottom:8px}
.pair{display:grid;grid-template-columns:1fr 92px;gap:14px;align-items:center}
input[type=number]{width:100%;padding:9px 10px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--ink);font:inherit;text-align:right}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:3px;background:var(--line);outline-offset:6px}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:var(--accent);border:3px solid var(--panel);box-shadow:0 0 0 1px var(--accent);cursor:pointer}
input[type=range]::-moz-range-thumb{width:14px;height:14px;border-radius:50%;background:var(--accent);border:3px solid var(--panel);cursor:pointer}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;padding:7px 12px;font:inherit;font-size:.88rem;cursor:pointer}
.chip[aria-pressed=true]{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);font-weight:500}
.chip[aria-pressed=true]::before{content:"\2713\00a0"}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.reset{margin-top:6px;background:none;border:0;color:var(--mute);font:inherit;cursor:pointer;text-decoration:underline;padding:0}
.result{position:sticky;top:calc(16px + env(safe-area-inset-top,0px))}
.top{display:flex;align-items:center;gap:22px;padding-bottom:22px;border-bottom:1px solid var(--line);margin-bottom:20px}
.ring{position:relative;width:132px;height:132px;flex:none}
.ring svg{width:100%;height:100%;transform:rotate(-90deg)}
.ring circle{fill:none;stroke-width:10}
.track{stroke:var(--soft)}
#prog{stroke-linecap:round;stroke-dasharray:326.7;transition:stroke-dashoffset .6s ease,stroke .4s}
.num{position:absolute;inset:0;display:grid;place-items:center;font-family:"Instrument Serif",serif;font-size:2.7rem}
.num small{font-size:1.2rem}
.rating{font-weight:600;font-size:1.15rem}
.badge{display:inline-block;margin-top:6px;padding:3px 10px;border-radius:999px;font-size:.8rem;font-weight:500;background:var(--soft)}
.sec{font-weight:600;margin:0 0 12px;font-size:.95rem}
.row{display:grid;grid-template-columns:100px 1fr 40px;gap:12px;align-items:center;margin:9px 0;font-size:.88rem}
.track2{height:8px;background:var(--soft);border-radius:4px;overflow:hidden}
.track2 i{display:block;height:100%;border-radius:4px;background:var(--accent);transition:width .5s}
.row span:last-child{text-align:right;color:var(--mute)}
.recs{list-style:none;margin:0;padding:0}
.recs li{display:flex;justify-content:space-between;gap:14px;align-items:center;padding:11px 0;border-top:1px solid var(--line);font-size:.92rem}
.recs li:first-child{border-top:0}
.gain{flex:none;font-weight:600;color:var(--good);background:var(--soft);padding:3px 10px;border-radius:999px;font-size:.82rem}
.note{font-size:.78rem;color:var(--mute);margin:18px 0 0}
@media(max-width:480px){.top{flex-direction:column;align-items:flex-start}.two{grid-template-columns:1fr}}
</style>
<header><div class="bar-in">
  <div class="brand"><span class="logo" aria-hidden="true"><svg width="14" height="14" viewBox="0 0 14 14" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"><path d="M2 10l3-4 3 2 4-6"/></svg></span>PlacementIQ</div>
  <div class="sub">Student employability assessment</div>
</div></header>

<main>
<h1>Placement readiness assessment</h1>
<p class="lead">Enter a student's academic and experience profile. The assessment updates instantly and shows which changes would raise the odds the most.</p>

<div class="layout">
<section class="card" aria-label="Student profile">
  <h2>Student profile</h2>

  <div class="f"><label for="cgpa">CGPA</label>
    <div class="pair"><input id="cgpa" type="range" min="0" max="10" step="0.1" value="7.5" aria-label="CGPA slider"><input id="cgpaN" type="number" min="0" max="10" step="0.1" value="7.5" aria-label="CGPA value"></div></div>

  <div class="f"><label for="apt">Aptitude score</label>
    <div class="pair"><input id="apt" type="range" min="0" max="100" step="1" value="65" aria-label="Aptitude slider"><input id="aptN" type="number" min="0" max="100" step="1" value="65" aria-label="Aptitude value"></div></div>

  <div class="two">
    <div class="f"><label for="int">Internships</label><input id="int" type="number" min="0" max="10" step="1" value="1"></div>
    <div class="f"><label for="prj">Projects</label><input id="prj" type="number" min="0" max="20" step="1" value="2"></div>
  </div>

  <div class="f"><span class="l" id="skl">Skills</span><div class="chips" id="chips" role="group" aria-labelledby="skl"></div></div>
  <button class="reset" id="reset" type="button">Reset profile</button>
</section>

<section class="card result" aria-label="Assessment" aria-live="polite">
  <div class="top">
    <div class="ring"><svg viewBox="0 0 120 120"><circle class="track" cx="60" cy="60" r="52"/><circle id="prog" cx="60" cy="60" r="52" stroke-dashoffset="326.7"/></svg><div class="num"><span id="pct">0</span></div></div>
    <div><div class="rating" id="rating"></div><div class="sub" id="desc"></div><span class="badge" id="badge"></span></div>
  </div>
  <p class="sec">Strength by factor</p>
  <div id="rows"></div>
  <p class="sec" style="margin-top:22px">Biggest opportunities</p>
  <ul class="recs" id="recs"></ul>
  <p class="note">Prediction from a random forest trained on the data in this notebook. Use it to guide preparation, not to make decisions about individuals.</p>
</section>
</div>
</main>

<script>
var SK=__SKILLS__;
var D={cgpa:7.5,apt:65,int:1,prj:2,sk:{}},S=JSON.parse(JSON.stringify(D));
var $=function(i){return document.getElementById(i)},clamp=function(v,a,b){return Math.max(a,Math.min(b,v))};
function picked(){return SK.filter(function(k){return S.sk[k]})}
function tier(p){return p>=75?["Strong placement outlook","Well positioned for most recruiters.","var(--good)"]:p>=45?["Moderate placement outlook","Competitive, with clear room to improve.","var(--mid)"]:["Developing placement outlook","Focus on the actions below to raise your odds.","var(--low)"]}

var chips=$("chips");
SK.forEach(function(k){var b=document.createElement("button");b.type="button";b.className="chip";b.textContent=k;b.setAttribute("aria-pressed","false");
  b.onclick=function(){S.sk[k]=!S.sk[k];b.setAttribute("aria-pressed",String(!!S.sk[k]));render()};chips.appendChild(b)});

function bind(a,b,key,min,max,int){
  function set(v){if(isNaN(v))return;v=clamp(v,min,max);if(int)v=Math.round(v);S[key]=v;render()}
  $(a).oninput=function(){$(b).value=this.value;set(+this.value)};
  $(b).oninput=function(){if(this.value==="")return;$(a).value=clamp(+this.value,min,max);set(+this.value)};
}
bind("cgpa","cgpaN","cgpa",0,10,false);bind("apt","aptN","apt",0,100,true);
$("int").oninput=function(){if(this.value==="")return;S.int=clamp(Math.round(+this.value),0,10);render()};
$("prj").oninput=function(){if(this.value==="")return;S.prj=clamp(Math.round(+this.value),0,20);render()};
$("reset").onclick=function(){S=JSON.parse(JSON.stringify(D));
  ["cgpa","cgpaN"].forEach(function(i){$(i).value=D.cgpa});["apt","aptN"].forEach(function(i){$(i).value=D.apt});
  $("int").value=D.int;$("prj").value=D.prj;chips.querySelectorAll(".chip").forEach(function(c){c.setAttribute("aria-pressed","false")});render()};

function draw(res){
  var p=Math.round(res.p),t=tier(res.p),n=picked().length;
  $("pct").innerHTML=p+"<small>%</small>";
  $("prog").style.strokeDashoffset=326.7*(1-p/100);$("prog").style.stroke=t[2];
  $("rating").textContent=t[0];$("desc").textContent=t[1];
  $("badge").textContent=n+" of "+SK.length+" skills selected";
  var f=[["CGPA",S.cgpa/10],["Aptitude",S.apt/100],["Skills",Math.min(n,8)/8],["Internships",Math.min(S.int,3)/3],["Projects",Math.min(S.prj,5)/5]];
  $("rows").innerHTML=f.map(function(x){var v=Math.round(x[1]*100);
    return '<div class="row"><span>'+x[0]+'</span><div class="track2"><i style="width:'+v+'%"></i></div><span>'+v+'%</span></div>'}).join("");
  $("recs").innerHTML=res.recs.length?res.recs.map(function(x){return '<li><span>'+x[0]+'</span><span class="gain">+'+Math.round(x[1])+' pts</span></li>'}).join("")
    :'<li><span>No single change moves the prediction much. Focus on interview preparation.</span></li>';
}
var seq=0;
function render(){
  var id=++seq;
  google.colab.kernel.invokeFunction("predict_placement",[S.cgpa,S.apt,S.int,S.prj,picked()],{}).then(function(r){
    if(id!==seq)return;
    draw(r.data["application/json"]);
  }).catch(function(){$("desc").textContent="Could not reach the model. Re-run the last cell."});
}
render();
</script>'''

from IPython.display import HTML, display
display(HTML(HTML_PAGE.replace('__SKILLS__', json.dumps(SKILLS))))
