"""Public experimental motion records. See README.md for units and licence."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime
from xml.etree import ElementTree as ET
from urllib.request import Request, urlopen
import gzip, csv, zipfile, json, re
import numpy as np
from scipy.signal import resample_poly, welch
from scipy.interpolate import PchipInterpolator

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
HHU = "https://zenodo.org/records/17435614/files/"
NTNU = "https://raw.githubusercontent.com/shiplab/gunnerus/main/operational/wave-shielding-2023/"
FILES = {
    "motion.xlsx": (HHU+"6-DOF%20ship%20motions%20Data.xlsx?download=1",
                    "a28d8257dca51914a739a5d768fcc6a26e125101e660a29342835a4f14b9a95d"),
    "description.pdf": (HHU+"Data%20Description%20Example.pdf?download=1",
                        "200a7077ccdc129095563577a33350f40b21ede3224cf4f5752d7776a99cb08e"),
    "seapath_2hz.csv.gz": (NTNU+"data/seapath_2hz.csv.gz",
                           "ba220848db4ebf375c1a2d802c2dfee6eb12551b73c8b18f82b7e8da684c4df8"),
    "cases.csv": (NTNU+"cases.csv","d4d3d78f41f9233ccbf44c2579aa211dd617b16c9a7f0fe8185d9651a0949a3e"),
    "channels.csv": (NTNU+"channels.csv","014beeabeeb76718055672631e28afc681d46bdd2bf7cdc87be2825dedbd23e6"),
    "README.md": (NTNU+"README.md","bbd625898d6c66dab0c5a9d31dc60d2fb183324798fa3df838e0b243f0cc6b78")
}

def fetch():
    RAW.mkdir(parents=True,exist_ok=True)
    for name,(url,expected) in FILES.items():
        f=RAW/name
        if f.exists():
            body=f.read_bytes()
        else:
            with urlopen(Request(url,headers={"User-Agent":"MarineResearch/1.0"}),timeout=180) as r:
                body=r.read()
        if sha256(body).hexdigest()!=expected:
            raise ValueError(f"source has changed: {name}")
        if not f.exists(): f.write_bytes(body)
    meta=RAW/"zenodo.json"
    if not meta.exists():
        with urlopen("https://zenodo.org/api/records/17435614",timeout=45) as r:
            meta.write_bytes(r.read())
    record=json.loads(meta.read_text(encoding="utf-8"))
    assert record["doi"]=="10.5281/zenodo.17435614"
    assert record["metadata"]["license"]["id"]=="cc-by-4.0"

def gunnerus():
    with gzip.open(RAW/"seapath_2hz.csv.gz","rt",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==15597
    with (RAW/"cases.csv").open(encoding="utf-8") as f:
        cases=list(csv.DictReader(f))
    for case in cases:
        i=case["case"]
        group=[r for r in rows if r["case"]==i]
        times=[datetime.fromisoformat(r["time_utc"].replace("Z","+00:00")) for r in group]
        t=np.array([(s-times[0]).total_seconds() for s in times])
        assert len(t)==int(case["duration_s"])*2
        assert np.all((np.diff(t)>.48)&(np.diff(t)<.52))
        y=np.array([[float(r[c]) for c in ("heave_down_m","roll_deg","pitch_deg")] for r in group])
        # x forward, y port, z upward. Positive pitch about y moves bow DOWN.
        y *= [-1,np.pi/180,-np.pi/180]
        desc = f"DP {case['start_utc']} wave1={case['angle_to_wave1_deg']}deg wave2={case['angle_to_wave2_deg']}deg"
        yield f"G{int(i):02d}","NTNU_Gunnerus",2,desc,t,y,"CC BY-NC 4.0"

def hohai():
    with zipfile.ZipFile(RAW/"motion.xlsx") as z:
        wb=ET.fromstring(z.read("xl/workbook.xml"))
        names=wb.findall(".//{*}sheet")
        assert len(names)==21
        shared=[i.find("{*}t").text for i in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rel={x.get("Id"):x.get("Target") for x in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        for i,sheet in enumerate(names,1):
            key=sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            buf=z.read("xl/"+rel[key])
            fields=re.findall(rb"<v>([^<]+)</v>",buf)
            assert [shared[int(j)] for j in fields[:6]]==["Sway","Surge","Heave","Roll","Pitch","Yaw"]
            count=45000 if i in (9,16) else 45001
            assert len(fields)==6*count and buf.count(b'<row ')==count and buf.count(b'<c ')==count*6
            a=np.asarray(fields[6:],float).reshape(-1,6)
            assert np.isfinite(a).all()
            y=a[:,2:5]*[1,np.pi/180,np.pi/180]
            # No signs specified by authors, preserve them. No scale conversion.
            yield f"H{i:02d}","HHU_basin",50,sheet.get('name'),np.arange(len(y))/50,y,"CC BY 4.0"

def save(folder,case,t,y):
    path=BASE/folder/(case+".csv")
    path.parent.mkdir(exist_ok=True)
    assert y.shape==(len(t),3) and np.isfinite(y).all() and np.all(np.diff(t)>0)
    np.savetxt(path,np.column_stack([t,y]),delimiter=",",fmt=["%.3f","%.11g","%.11g","%.11g"],
               header="t_s,heave_m,roll_rad,pitch_rad",comments="")
    return sha256(path.read_bytes()).hexdigest()

def process():
    fetch()
    out=[]
    for collection in (gunnerus,hohai):
        for case,source,hz,desc,t,y,lic in collection():
            sha=save("records",case,t,y)
            if hz==50:
                replay=resample_poly(y,2,5,axis=0,window=("kaiser",5.),padtype="line")
                grid=np.arange(len(replay))/20
            else:
                grid=np.arange(int(np.floor(t[-1]*20))+1)/20
                replay=PchipInterpolator(t,y,axis=0,extrapolate=False)(grid)
            assert grid[-1] <= t[-1]
            key=save("20Hz",case,grid,replay)
            freq,power=welch(y,fs=hz,nperseg=hz*120,axis=0)
            dominant=freq[1+np.argmax(power[1:],axis=0)]
            stats=[*np.std(y,axis=0),*np.mean(y,axis=0),*dominant]
            out.append([case,source,hz,len(y),desc,lic,len(grid),*stats,sha,key])
            print(case,len(t),len(grid),"dominant Hz",dominant.round(3),flush=True)
    assert len(out)==28 and len(set(row[-2] for row in out))==28
    with (BASE/"index.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow("id source hz n description license n20 std_z_m std_roll_rad std_pitch_rad mean_z_m mean_roll_rad mean_pitch_rad peak_z_Hz peak_roll_Hz peak_pitch_Hz native_sha256 replay_sha256".split())
        w.writerows(out)

if __name__=="__main__":
    process()
