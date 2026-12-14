import json, math, struct, webbrowser
from pathlib import Path

ROOT = Path(r"C:\OpenBrain\captures\cities")
OUT = Path(r"C:\OpenBrain\captures\openbrain-viewer.html")
CITIES = ["Bristol", "Bath", "Cardiff", "Exeter", "London"]
HIDDEN, LAYERS = 1152, 26

def load_city(city):
    folder = ROOT / city
    manifest = folder / "manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError("Missing " + str(manifest))
    rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
    chosen = {}
    for item in sorted(rows, key=lambda x: x["file"]):
        try:
            layer = int(item["tensor"].rsplit("-", 1)[1])
        except (KeyError, ValueError, IndexError):
            continue
        if 0 <= layer < LAYERS and layer not in chosen:
            chosen[layer] = item
    if len(chosen) != LAYERS:
        raise ValueError(city + ": expected 26 layers, found " + str(len(chosen)))
    result = []
    for layer in range(LAYERS):
        item = chosen[layer]
        count = math.prod(int(x) for x in item["shape"])
        raw = (folder / item["file"]).read_bytes()
        if len(raw) != count * 4:
            raise ValueError("Bad tensor file: " + item["file"])
        vals = struct.unpack("<" + "f" * count, raw)
        tokens = count // HIDDEN
        if tokens not in (1, 2):
            raise ValueError("Unexpected shape in " + item["file"])
        start = (tokens - 1) * HIDDEN
        result.append(list(vals[start:start + HIDDEN]))
    return result

def main():
    data = {}
    for city in CITIES:
        data[city] = load_city(city)
        print("Loaded " + city + ": 26 layers x 1,152 values")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OpenBrain Activation Viewer</title><style>
body{margin:0;background:#080d16;color:#e7edf7;font:14px Segoe UI,Arial}.wrap{max-width:1200px;margin:auto;padding:25px}h1{margin:0 0 5px}.muted{color:#9aaabe}.panel{background:#111c2a;border:1px solid #29394e;border-radius:12px;padding:17px;margin:14px 0}.controls{display:flex;gap:15px;flex-wrap:wrap}label{display:block;color:#9aaabe;font-size:11px;margin-bottom:5px}select{background:#08111c;color:white;border:1px solid #34475e;border-radius:7px;padding:9px;min-width:160px}canvas{width:100%;height:auto;background:#07101b;border-radius:8px;display:block}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}.stat{background:#0a1420;padding:11px;border-radius:8px}.stat small{display:block;color:#9aaabe}.stat b{font-size:19px}.note{color:#d8bc82;font-size:12px;line-height:1.5}@media(max-width:600px){.wrap{padding:12px}.stats{grid-template-columns:1fr}}
</style></head><body><div class="wrap"><h1>OPENBRAIN · Activation Viewer</h1><p class="muted">Your saved Gemma 3 1B activations · loaded from C:\OpenBrain\captures\cities</p>
<div class="panel controls"><div><label>City</label><select id="city"></select></div><div><label>Transformer layer</label><select id="layer"></select></div></div>
<div class="panel"><h3>All 26 layers · 1,152 values per layer</h3><p class="muted">Each stripe is one layer. Purple is negative; cyan is positive.</p><canvas id="heat" width="1152" height="520"></canvas></div>
<div class="panel"><h3 id="heading">Selected layer</h3><canvas id="vector" width="1152" height="180"></canvas><div class="stats" id="stats"></div><h3>First 32 values</h3><pre id="raw" style="max-height:220px;overflow:auto;color:#bdcde0;font:11px Consolas"></pre></div>
<div class="panel"><h3>Similarity to Bristol at this layer</h3><div id="similarity"></div></div>
<div class="panel note">These are real numeric layer outputs, not labelled concepts or neurons. City names are single-word prompts; tokenisation and spelling affect the comparison. This is exploratory, not proof of a Bristol-specific feature.</div></div>
<script>
var DATA=__DATA__, names=Object.keys(DATA), $=function(x){return document.getElementById(x)};
names.forEach(function(n){$("city").add(new Option(n,n))});for(var i=0;i<26;i++)$("layer").add(new Option("Layer "+i,i));
function getStats(v){var sum=0,abs=0,sq=0,min=Infinity,max=-Infinity;v.forEach(function(x){sum+=x;abs+=Math.abs(x);sq+=x*x;min=Math.min(min,x);max=Math.max(max,x)});return {mean:sum/v.length,meanAbs:abs/v.length,rms:Math.sqrt(sq/v.length),min:min,max:max,norm:Math.sqrt(sq)}}
function col(x,m){var t=Math.min(1,Math.abs(x)/(m||1));return x<0?"rgb("+Math.round(35+100*t)+","+Math.round(25+55*t)+","+Math.round(55+170*t)+")":"rgb("+Math.round(18+30*t)+","+Math.round(38+170*t)+","+Math.round(55+190*t)+")"}
function heat(){var ctx=$("heat").getContext("2d"),data=DATA[$("city").value];ctx.clearRect(0,0,1152,520);data.forEach(function(v,r){var m=0;v.forEach(function(x){m=Math.max(m,Math.abs(x))});v.forEach(function(x,c){ctx.fillStyle=col(x,m);ctx.fillRect(c,r*20,1,20)})})}
function cosine(a,b){var d=0,aa=0,bb=0;for(var i=0;i<a.length;i++){d+=a[i]*b[i];aa+=a[i]*a[i];bb+=b[i]*b[i]}return d/(Math.sqrt(aa*bb)||1)}
function layer(){var city=$("city").value,n=+$("layer").value,v=DATA[city][n],s=getStats(v),ctx=$("vector").getContext("2d");ctx.clearRect(0,0,1152,180);ctx.strokeStyle="#33465d";ctx.beginPath();ctx.moveTo(0,90);ctx.lineTo(1152,90);ctx.stroke();var scale=72/(Math.max(Math.abs(s.min),Math.abs(s.max))||1);v.forEach(function(x,i){ctx.fillStyle=x<0?"#a78bfa":"#55d6e8";var y=Math.max(-78,Math.min(78,x*scale));ctx.fillRect(i,90-y,1,Math.max(1,Math.abs(y)))});
$("heading").textContent=city+" · Layer "+n+" · 1,152 values";
var vals=[["Mean",s.mean],["Mean absolute",s.meanAbs],["RMS",s.rms],["Minimum",s.min],["Maximum",s.max],["L2 norm",s.norm]];
$("stats").innerHTML=vals.map(function(x){return '<div class="stat"><small>'+x[0]+'</small><b>'+x[1].toFixed(4)+'</b></div>'}).join("");
$("raw").textContent=v.slice(0,32).map(function(x,i){return String(i).padStart(4," ")+"  "+x.toFixed(6)}).join("\\n");
$("similarity").innerHTML=names.map(function(c){return '<div style="display:flex;justify-content:space-between;border-bottom:1px solid #29394e;padding:7px 0"><span>'+c+'</span><b>'+cosine(v,DATA[c][n]).toFixed(5)+'</b></div>'}).join("")}
function update(){heat();layer()}$("city").onchange=update;$("layer").onchange=layer;update();
</script></body></html>'''.replace("__DATA__", payload)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print("\nViewer created: " + str(OUT))
    webbrowser.open(OUT.as_uri())

if __name__ == "__main__":
    main()
