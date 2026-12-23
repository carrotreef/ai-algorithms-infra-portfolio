"""Run from staging root with Python 3.12 and pip. Never installs Linux binaries."""
import subprocess
import concurrent.futures, hashlib, json, sys, time, zipfile, email
from pathlib import Path
from urllib.request import urlopen
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename
from pip._vendor.packaging.tags import cpython_tags, compatible_tags

platforms=[f"manylinux_2_{i}_x86_64" for i in range(28,16,-1)]+["manylinux2014_x86_64","manylinux1_x86_64","linux_x86_64"]
tags=set(cpython_tags((3,10),platforms=platforms))|set(compatible_tags((3,10),platforms=platforms))
dest=Path("wheels310")
dest.mkdir(exist_ok=True)
env=dict(python_version="3.10",python_full_version="3.10.12",sys_platform="linux",platform_system="Linux",platform_machine="x86_64",os_name="posix",extra="")
def fetch(file,tmp):
    size=file["size"]
    offset=tmp.stat().st_size if tmp.exists() else 0
    if offset>=size:
        offset=0
    with tmp.open("ab" if offset else "wb") as f:
        while offset<size:
            end=min(size,offset+8*1024**2)-1
            for mirror in ["mirrors.cloud.tencent.com/pypi","files.pythonhosted.org","mirrors.aliyun.com/pypi"]:
                url=file["url"].replace("files.pythonhosted.org",mirror)
                p=subprocess.run(["curl.exe","-fsSL","--max-time","35","--max-filesize",str(end-offset+1),
                                  "-r",f"{offset}-{end}",url],stdout=subprocess.PIPE)
                if p.returncode==0 and len(p.stdout)==end-offset+1:
                    f.write(p.stdout)
                    offset=end+1
                    break
            else:
                raise IOError(tmp)
def get(req):
    name,ver=req.split("==")
    meta=json.loads(subprocess.check_output(["curl.exe","-fsSL","--max-time","20",f"https://pypi.org/pypi/{name}/{ver}/json"]))
    for file in meta["urls"]:
        n=file["filename"]
        if not n.endswith(".whl") or file["yanked"] or not parse_wheel_filename(n)[3]&tags:
            continue
        if file["requires_python"] and not Requirement("x"+file["requires_python"]).specifier.contains("3.10.12"):
            continue
        path=dest/n
        tmp=dest/(n+".part")
        if not path.exists():
            fetch(file,tmp)
        with (path if path.exists() else tmp).open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        if digest!=file["digests"]["sha256"]:
            raise ValueError(n)
        if not path.exists():
            tmp.rename(path)
        with zipfile.ZipFile(path) as z:
            hdr=email.message_from_bytes(z.read(next(x for x in z.namelist() if x.endswith(".dist-info/METADATA"))))
        print("verified",n,flush=True)
        return dict(req=req,sha256=digest,url=file["url"],mirrors=["Tencent","PyPI","Aliyun"],filename=n,license=hdr.get("License-Expression") or (hdr.get("License") or "see wheel")[:100],deps=hdr.get_all("Requires-Dist",[]))
    raise ValueError(req)
def retry(req):
    for i in range(3):
        try:
            return get(req)
        except Exception as e:
            print(req,str(e)[:120],flush=True)
            time.sleep(2)
    raise RuntimeError(req)
if __name__=="__main__":
    pins=(Path(__file__).parent/"linux310.txt").read_text().splitlines()
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        records=list(pool.map(retry,pins))
    versions={canonicalize_name(x.split("==")[0]):x.split("==")[1] for x in pins}
    for rec in records:
        for dep in map(Requirement,rec["deps"]):
            if dep.marker and not dep.marker.evaluate(env):
                continue
            if versions.get(canonicalize_name(dep.name),"0") not in dep.specifier or canonicalize_name(dep.name) not in versions:
                raise ValueError((rec["req"],dep))
    Path("gpu.lock").write_text("".join(r["req"]+" --hash=sha256:"+r["sha256"]+"\n" for r in records),encoding="ascii")
    Path("wheels.json").write_text(json.dumps(records,indent=2),encoding="utf8")
